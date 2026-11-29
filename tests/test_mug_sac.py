from importlib.metadata import version

import pytest
import torch

from mug_push.task import mug_push_env_cfg


def test_rsl_rl_6_with_sac():
    assert version("rsl-rl-lib") == "6.0.0"
    from rsl_rl.algorithms import SAC  # noqa: F401


def _env(num_envs=4, auto_reset=False, episode_s=0.15):  # 0.15 s = 3 policy steps at 20 Hz
    from mjlab.envs import ManagerBasedRlEnv

    cfg = mug_push_env_cfg()
    cfg.scene.num_envs, cfg.auto_reset, cfg.episode_length_s = num_envs, auto_reset, episode_s
    return ManagerBasedRlEnv(cfg, device="cpu")


@pytest.fixture(scope="module")
def wrapped():
    from mug_push.sac import FinalObsWrapper

    w = FinalObsWrapper(_env())
    yield w
    w.close()


def test_refuses_an_auto_resetting_env():
    from mug_push.sac import FinalObsWrapper

    env = _env(auto_reset=True)
    try:
        with pytest.raises(AssertionError, match="auto_reset=False"):
            FinalObsWrapper(env)
    finally:
        env.close()


def test_time_out_hands_over_the_last_obs_and_resets(wrapped):
    zeros = torch.zeros(wrapped.num_envs, wrapped.num_actions)
    wrapped.unwrapped.reset()
    _, _, dones, extras = wrapped.step(zeros)
    assert not dones.any() and "final_obs" not in extras
    wrapped.step(zeros)
    obs, _, dones, extras = wrapped.step(zeros)  # 3rd step: every env times out
    assert dones.all() and extras["time_outs"].all()
    final = extras["final_obs"]
    assert not torch.equal(final["actor"], obs["actor"])  # terminal state vs post-reset state
    assert (wrapped.unwrapped.episode_length_buf == 0).all()
    assert "Episode_Termination/time_out" in extras["log"]  # the reset's log reaches this step
    wrapped.step(zeros)  # no "must be reset" error: the wrapper reset them


def test_partial_reset_only_touches_the_finished_env(wrapped):
    zeros = torch.zeros(wrapped.num_envs, wrapped.num_actions)
    env = wrapped.unwrapped
    env.reset()
    env.episode_length_buf[0] = env.max_episode_length - 1
    obs, _, dones, extras = wrapped.step(zeros)
    assert dones.tolist() == [True, False, False, False]
    assert not torch.equal(extras["final_obs"]["actor"][0], obs["actor"][0])  # terminal vs reset obs
    assert env.episode_length_buf[0] == 0
    assert (env.episode_length_buf[1:] == 1).all()


@pytest.mark.parametrize("network", ["pposize", "residual"])
def test_sac_trains_two_iterations_and_exports_a_matching_onnx(tmp_path, network):
    import numpy as np
    import onnxruntime as ort
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from tensordict import TensorDict

    from mug_push.sac import mug_push_sac_cfg, run_sac
    from rsl_rl.algorithms import SAC

    env_cfg = mug_push_env_cfg()
    env_cfg.scene.num_envs = 16
    env_cfg.episode_length_s = 0.15  # 3 policy steps: episodes end during the 2 x 8 steps, so final_obs is exercised
    agent = mug_push_sac_cfg(network=network)
    agent["algorithm"].update(num_warmup_transitions=16, batch_size=64, num_updates=2, replay_buffer_capacity=10_000)
    agent.update(max_iterations=2, save_interval=1, run_name="smoke")
    log_dir = tmp_path / "smoke"
    runner = run_sac(env_cfg, agent, log_dir, seed=1, device="cpu")
    assert isinstance(runner.alg, SAC)
    assert (log_dir / "params" / "env.yaml").exists() and (log_dir / "params" / "agent.yaml").exists()

    ea = EventAccumulator(str(log_dir))
    ea.Reload()
    losses = [e.value for t in ea.Tags()["scalars"] if t.startswith("Loss/") for e in ea.Scalars(t)]
    assert losses and np.isfinite(losses).all()

    sess = ort.InferenceSession(str(log_dir / "smoke.onnx"))
    name, n = sess.get_inputs()[0].name, sess.get_inputs()[0].shape[1]
    x = torch.randn(64, n)  # mjlab exports a fixed batch of 1 (no dynamic axes): one row per call
    got = np.concatenate([sess.run(None, {name: x[i : i + 1].numpy()})[0] for i in range(64)])
    policy = runner.alg.get_policy().cpu().eval()
    with torch.no_grad():
        want = policy(TensorDict({"actor": x}, batch_size=[64])).numpy()
    assert np.abs(got - want).max() < 1e-4
    assert np.abs(got).max() <= 1.0 + 1e-6  # squashed: inside the action range


def test_sac_cfg_defaults_unchanged():
    from mug_push.sac import mug_push_sac_cfg

    c = mug_push_sac_cfg()
    for k in ("actor", "critic"):
        assert c[k]["hidden_dims"] == (256, 128, 64) and "network_cfg" not in c[k]
    a = c["algorithm"]
    assert a["num_updates"] == 8 and a["batch_size"] == 4096
    assert a["actor_learning_rate"] == a["critic_learning_rate"] == 3e-4


def test_sac_cfg_networks():
    from mug_push.sac import mug_push_sac_cfg

    c = mug_push_sac_cfg(network="mlp")
    assert c["actor"]["hidden_dims"] == c["critic"]["hidden_dims"] == (256, 256, 256)
    c = mug_push_sac_cfg(network="residual")
    assert c["actor"]["network_cfg"] == c["critic"]["network_cfg"] == {"class_name": "ResidualMLP"}
    with pytest.raises(ValueError):
        mug_push_sac_cfg(network="big")


def test_sac_cfg_overrides():
    from mug_push.sac import mug_push_sac_cfg

    a = mug_push_sac_cfg(num_updates=16, batch_size=2048, lr=1e-3)["algorithm"]
    assert (a["num_updates"], a["batch_size"]) == (16, 2048)
    assert a["actor_learning_rate"] == a["critic_learning_rate"] == 1e-3
