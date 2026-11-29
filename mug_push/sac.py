"""SAC for MugPush-SO101 on RSL-RL 6.0: the env wrapper, the agent config and the training run."""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.os import dump_yaml

from mug_push.task.env_cfg import PPO_GAMMA
from mug_push.task.runner import MugPushRunner, mug_push_ppo_cfg

NETWORKS = {  # actor and critic both
    "pposize": {"hidden_dims": (256, 128, 64)},  # the PPO networks' size: the comparison is the algorithm, not capacity
    "mlp": {"hidden_dims": (256, 256, 256)},  # RSL-RL's MLPModel default
    "residual": {"network_cfg": {"class_name": "ResidualMLP"}},  # FlashSAC's network, RSL-RL defaults
}
SAC_STEPS_PER_ENV = 8


def sac_iterations(ppo_iterations: int) -> int:
    """SAC iterations that collect as many env steps as `ppo_iterations` PPO iterations (24 steps each),
    so --max_iterations and --fail_fast_iters mean the same amount of experience for both."""
    return ppo_iterations * mug_push_ppo_cfg().num_steps_per_env // SAC_STEPS_PER_ENV


class FinalObsWrapper(RslRlVecEnvWrapper):
    """mjlab's RSL-RL wrapper for off-policy training.

    SAC needs each finished episode's real last observation (extras["final_obs"]), which an
    auto-resetting env has already overwritten. So the env runs with auto_reset=False: step()
    returns the terminal observation, this wrapper keeps it as final_obs, resets the finished envs,
    and returns the post-reset observation. reset() replaces extras["log"] with the episode's
    termination and curriculum logs; they're merged into this step's log, as auto-reset does.
    """

    def __init__(self, env, clip_actions: float | None = None):
        assert not env.unwrapped.cfg.auto_reset, "build the env with auto_reset=False"
        super().__init__(env, clip_actions)

    def step(self, actions):
        obs, rew, dones, extras = super().step(actions)
        done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
        if len(done_ids) == 0:
            return obs, rew, dones, extras
        final, step_log = obs.clone(), dict(extras.get("log", {}))
        # auto-reset also runs the recorder pre-reset hook; skipped here, harmless: mug_push has no recorders
        obs_dict, reset_extras = self.unwrapped.reset(env_ids=done_ids)
        log = {**step_log, **reset_extras.get("log", {})}
        return self._to_tensordict(obs_dict), rew, dones, {**extras, "log": log, "final_obs": final}


def mug_push_sac_cfg(network: str = "pposize", num_updates: int = 8, batch_size: int = 4096, lr: float = 3e-4) -> dict:
    """RSL-RL 6.0 SAC on the PPO run's settings (gamma, save interval, logging).

    network, num_updates, batch_size and lr are the job's --sac_* arguments (defaults: the first runs' values).
    Same gamma as PPO: the success reward is sized from it (env_cfg). Squashed actions in (-1, 1)
    cover the task's whole clipped action range. Everything else is RSL-RL's SAC default.
    ponytail: num_steps_per_env, num_updates and batch_size are starting values; Phase 4 tunes the
    allow-listed ones within budget.toml's ranges.
    """
    if network not in NETWORKS:
        raise ValueError(f"unknown SAC network {network!r}: pick one of {sorted(NETWORKS)}")
    cfg = asdict(mug_push_ppo_cfg())
    cfg.update(
        experiment_name="mug_push_so101_sac",
        num_steps_per_env=SAC_STEPS_PER_ENV,
        save_interval=sac_iterations(cfg["save_interval"]),  # same env steps between checkpoints as PPO
    )
    # Lists, not mjlab's tuples: SAC.__init__ does `obs_groups + []` (rsl_rl/algorithms/sac.py:226).
    cfg["obs_groups"] = {"actor": ["actor"], "critic": ["critic"]}
    cfg["actor"] = {
        "class_name": "MLPModel",
        "activation": "elu",
        "obs_normalization": True,  # exported into the ONNX graph
        "distribution_cfg": {"class_name": "SquashedGaussianDistribution"},
        **NETWORKS[network],
    }
    cfg["critic"] = {"class_name": "QMLPModel", "activation": "elu", "obs_normalization": True, **NETWORKS[network]}
    cfg["algorithm"] = {
        "class_name": "SAC",
        "gamma": PPO_GAMMA,
        "num_critics": 2,
        "num_updates": num_updates,
        "batch_size": batch_size,
        "actor_learning_rate": lr,
        "critic_learning_rate": lr,
        # RSL-RL's default is 10M transitions, allocated up front: several GB of the A100. 2M is ~490
        # steps of history per env at the default 4,096 envs. ponytail: raise it if Phase 1 shows SAC forgetting.
        "replay_buffer_capacity": 2_000_000,
    }
    return cfg


def run_sac(env_cfg, agent_cfg: dict, log_dir: Path, seed: int, device: str | None = None) -> MugPushRunner:
    """mjlab's run_train, for SAC: same seeding and runner, but the env runs with auto_reset=False
    behind FinalObsWrapper. No training video. Returns the runner (its env is closed)."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.utils.torch import configure_torch_backends

    if device is None:
        device = "cpu" if os.environ.get("CUDA_VISIBLE_DEVICES", "") == "" else "cuda:0"
    configure_torch_backends()
    env_cfg.auto_reset = False
    env_cfg.seed = agent_cfg["seed"] = seed
    env = FinalObsWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device), clip_actions=agent_cfg.get("clip_actions"))
    try:
        # before the runner: it mutates agent_cfg in place
        dump_yaml(log_dir / "params" / "env.yaml", asdict(env_cfg))
        dump_yaml(log_dir / "params" / "agent.yaml", agent_cfg)
        runner = MugPushRunner(env, agent_cfg, str(log_dir), device)
        runner.add_git_repo_to_log(__file__)
        # the success-rate EMA then spans the same number of env steps as PPO's, so best.pt is picked the same way
        runner.ema_alpha = MugPushRunner.ema_alpha * SAC_STEPS_PER_ENV / mug_push_ppo_cfg().num_steps_per_env
        runner.learn(num_learning_iterations=agent_cfg["max_iterations"], init_at_random_ep_len=True)
    finally:
        env.close()
    return runner
