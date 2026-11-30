import json

import onnx
import pytest
from torch.utils.tensorboard import SummaryWriter

import mug_push.eval as ev
from mug_push.eval import evaluate, evaluate_run, sweep_checkpoints, train_point, training_curve
from mug_push.task import TaskParams, mug_push_env_cfg


def test_play_difficulty_sets_the_start_difficulty_with_the_curriculum_off():
    cfg = mug_push_env_cfg(play=True, play_difficulty=0.5)
    assert cfg.curriculum == {}
    assert mug_push_env_cfg(play=True).curriculum == {}  # default stays 1.0, curriculum off


def test_play_difficulty_reaches_the_env():
    from mjlab.envs import ManagerBasedRlEnv

    cfg = mug_push_env_cfg(play=True, play_difficulty=0.25)
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        assert env.push_state.difficulty == 0.25
    finally:
        env.close()


SHORT = TaskParams(episode_s=1.0, hold_s=0.1)  # 20 steps keeps CPU evals fast; a short hold keeps success possible


@pytest.fixture(scope="module")
def packages(tmp_path_factory):
    """One tiny PPO and one tiny SAC (residual network) package, made by the real training entry point."""
    from mug_push.train import main

    out = {}
    with pytest.MonkeyPatch.context() as mp:
        # Task 6 makes training jobs evaluate themselves (1,024 x 30-s episodes): too slow here, so skip it
        mp.setattr("mug_push.train._write_eval", lambda *a, **k: None, raising=False)
        mp.setenv("CUDA_VISIBLE_DEVICES", "")  # train() sets it for the process; undo it after the fixture
        for algo, extra in (("ppo", []), ("sac", ["--sac_network=residual"])):
            d = tmp_path_factory.mktemp(algo)
            main([f"--model_output_directory={d}", "--dataset_file=x", f"--algo={algo}", "--num_envs=16",
                  "--max_iterations=2", "--video_every_iters=0", *extra])
            out[algo] = d
    return out


def _run(pkg):
    return json.loads((pkg / "config.json").read_text())["run"]


@pytest.mark.parametrize("algo", ["ppo", "sac"])
def test_evaluate_is_repeatable_and_reports_its_difficulty(packages, algo):
    from mug_push.eval import evaluate

    pkg = packages[algo]
    a = evaluate(pkg / "checkpoint.pt", _run(pkg), 0.5, 8, 10000, "cpu", params=SHORT)
    b = evaluate(pkg / "checkpoint.pt", _run(pkg), 0.5, 8, 10000, "cpu", params=SHORT)
    assert a == b
    assert a["difficulty"] == 0.5 and a["episodes"] == 8
    assert set(a) >= {"success", "ends", "mean_return", "mean_length_s"}
    assert sum(a["ends"].values()) >= 8  # every episode ended on at least one term


def test_an_untrained_policy_fails_at_full_difficulty(packages):
    from mug_push.eval import evaluate

    pkg = packages["ppo"]
    assert evaluate(pkg / "checkpoint.pt", _run(pkg), 1.0, 16, 10000, "cpu", params=SHORT)["success"] <= 0.05


def test_sac_config_comes_from_the_run_record(packages):
    from mug_push.eval import agent_cfg_for

    cfg = agent_cfg_for(_run(packages["sac"]), num_envs=8)
    assert cfg["algorithm"]["class_name"] == "SAC"
    assert cfg["actor"]["network_cfg"] == {"class_name": "ResidualMLP"}
    assert cfg["algorithm"]["replay_buffer_capacity"] == 16 * 8
    assert agent_cfg_for(_run(packages["ppo"]), num_envs=8)["algorithm"]["class_name"] == "PPO"
    with pytest.raises(AssertionError, match="unknown algo"):
        agent_cfg_for({"algo": "td3"}, num_envs=8)


def test_parity_passes_on_the_real_export_and_catches_a_perturbed_one(packages, tmp_path):
    pkg = packages["sac"]
    r = evaluate(pkg / "checkpoint.pt", _run(pkg), 1.0, 8, 10000, "cpu", params=SHORT, onnx=pkg / "policy.onnx")
    assert r["onnx_parity"]["pass"] and r["onnx_parity"]["rows"] > 0

    model = onnx.load(pkg / "policy.onnx")
    init = next(i for i in model.graph.initializer  # a float tensor (normalizer or weight), not a shape constant
                if i.data_type == onnx.TensorProto.FLOAT and len(i.dims) >= 1)
    arr = onnx.numpy_helper.to_array(init).copy() + 0.1
    init.CopyFrom(onnx.numpy_helper.from_array(arr, init.name))
    bad = tmp_path / "bad.onnx"
    onnx.save(model, bad)
    r = evaluate(pkg / "checkpoint.pt", _run(pkg), 1.0, 8, 10000, "cpu", params=SHORT, onnx=bad)
    assert not r["onnx_parity"]["pass"]


def test_training_curve_and_window(tmp_path):
    w = SummaryWriter(str(tmp_path))
    for it in range(10):
        w.add_scalar("Episode_Termination/success", float(it), it)
        w.add_scalar("Episode_Termination/time_out", float(10 - it), it)
        w.add_scalar("Curriculum/difficulty", it / 10, it)
    w.close()
    curve = training_curve(tmp_path)
    assert curve[3] == (0.3, 0.3)
    assert train_point(curve, 9, window=2) == (0.85, 0.9)  # mean of iterations 8 and 9
    assert train_point(curve, 9, window=1) == (0.9, 0.9)


def test_sweep_checkpoints_snap_down_and_collapse(tmp_path):
    for n in (0, 50, 100, 150, 199):
        (tmp_path / f"model_{n}.pt").touch()
    assert sweep_checkpoints(tmp_path, 199) == [0, 50, 100, 199]  # 49.75 -> 0, 99.5 -> 50, 149.25 -> 100
    for n in (0, 5):
        (tmp_path / "short").mkdir(exist_ok=True)
        (tmp_path / "short" / f"model_{n}.pt").touch()
    assert sweep_checkpoints(tmp_path / "short", 5) == [0, 5]
    (tmp_path / "resumed").mkdir()
    for n in (1000, 1050, 1100, 1150, 1199):  # a resumed run: fractions count from its first checkpoint
        (tmp_path / "resumed" / f"model_{n}.pt").touch()
    assert sweep_checkpoints(tmp_path / "resumed", 1199) == [1000, 1050, 1100, 1199]


def _log_dir(pkg):
    return next((pkg / "tmp" / "logs").iterdir())


def test_evaluate_run_writes_eval_json(packages):
    pkg = packages["sac"]
    run = {**_run(pkg), "train_start_unix": 0.0}
    report = evaluate_run(pkg, _log_dir(pkg), run, "cpu", episodes_final=8, episodes_sweep=4, params=SHORT)
    assert json.loads((pkg / "eval.json").read_text()) == report
    assert report["final"]["difficulty"] == 1.0 and report["final"]["checkpoint"] == "checkpoint.pt"
    assert report["onnx_parity"]["pass"]
    assert report["meta"]["error"] is None and report["meta"]["skipped"] == []
    pts = report["sweep"]
    assert {p["difficulty"] for p in pts} >= {0.25, 0.5, 0.75, 1.0}
    # a tiny run may log no curriculum difficulty yet (no episode ended), so check the flag's rule, not a count
    assert all(p["at_train_difficulty"] == (p["train_difficulty"] is not None
                                            and p["difficulty"] == round(p["train_difficulty"], 2)) for p in pts)
    p = pts[0]
    assert p["env_steps"] == (p["iteration"] + 1) * run["steps_per_iteration"] * run["num_envs"]
    assert p["train_min"] > 0
    assert report["time_to_80"] is None  # a 6-iteration run doesn't get there
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("compare", Path(__file__).resolve().parents[1] / "scripts" / "compare.py")
    cmp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cmp)
    (r,) = [r for r in cmp.load_runs([pkg]) if r["path"] == str(pkg)]
    assert r["problem"] is None  # compare.py accepts a real eval.json


def test_eval_time_cap_keeps_the_final_and_lists_skipped_points(packages):
    pkg = packages["ppo"]
    report = evaluate_run(pkg, _log_dir(pkg), _run(pkg), "cpu", episodes_final=8, episodes_sweep=4,
                          params=SHORT, cap_s=0)
    assert report["final"] is not None and report["sweep"] == []
    assert report["meta"]["skipped"] and all({"iteration", "difficulty"} <= set(s) for s in report["meta"]["skipped"])


def _fake_eval(ckpt, run, d, episodes, seed, device, params=None, onnx=None):
    return {"difficulty": d, "success": 0.9, **({"onnx_parity": {"pass": True}} if onnx else {})}


def test_sweep_adds_the_training_difficulty_point(tmp_path, monkeypatch):
    for n in (1, 2, 3, 4):
        (tmp_path / f"model_{n}.pt").touch()
    monkeypatch.setattr(ev, "evaluate", _fake_eval)
    monkeypatch.setattr(ev, "training_curve", lambda _: {4: (0.5, 0.6)})
    rep = ev.evaluate_run(tmp_path, tmp_path, {"last_iteration": 4, "steps_per_iteration": 2, "num_envs": 3}, "cpu")
    pts = [p for p in rep["sweep"] if p["iteration"] == 4]
    assert [p["difficulty"] for p in pts] == [0.25, 0.5, 0.6, 0.75, 1.0]
    assert [p["at_train_difficulty"] for p in pts] == [False, False, True, False, False]
    assert all(p["iteration"] == 4 for p in rep["sweep"] if p["difficulty"] == 0.6)
    # first checkpoint is 1, so iteration 1 is the run's 1st: (1 - 1 + 1) * 2 steps * 3 envs = 6
    assert rep["time_to_80"] == {"iteration": 1, "train_min": None, "env_steps": 6}


def _four_checkpoints(tmp_path, monkeypatch, fake, curve=None):
    for n in (1, 2, 3, 4):
        (tmp_path / f"model_{n}.pt").touch()
    monkeypatch.setattr(ev, "evaluate", fake)
    monkeypatch.setattr(ev, "training_curve", lambda _: curve or {4: (0.5, 0.6)})
    return {"last_iteration": 4, "steps_per_iteration": 2, "num_envs": 3}


def test_sweep_runs_full_difficulty_first_and_is_written_sorted(tmp_path, monkeypatch):
    calls = []

    def fake(ckpt, run, d, episodes, seed, device, params=None, onnx=None):
        if not onnx:
            calls.append((int(ckpt.stem.split("_")[1]), d))
        return _fake_eval(ckpt, run, d, episodes, seed, device, params, onnx)

    # checkpoints 2 and 3 train at 0.6, 4 at 0.3: iteration order and difficulty order disagree
    run = _four_checkpoints(tmp_path, monkeypatch, fake, curve={2: (0.5, 0.6), 4: (0.5, 0.3)})
    rep = ev.evaluate_run(tmp_path, tmp_path, run, "cpu")
    assert calls == [(1, 1.0), (2, 1.0), (3, 1.0), (4, 1.0), (2, 0.6), (3, 0.6), (4, 0.3),
                     *[(it, d) for d in (0.25, 0.5, 0.75) for it in (1, 2, 3, 4)]]
    keys = [(p["iteration"], p["difficulty"]) for p in rep["sweep"]]
    assert keys == sorted(keys) and len(keys) == 19
    assert all(isinstance(p["eval_s"], float) for p in rep["sweep"]) and isinstance(rep["meta"]["final_s"], float)
    assert rep["meta"]["time_to_80_measured"] is True


def _clocked(monkeypatch, step, success):
    t = [0.0]
    monkeypatch.setattr(ev.time, "monotonic", lambda: t[0])

    def fake(*a, **k):
        t[0] += step
        return {**_fake_eval(*a, **k), "success": success}
    return fake


@pytest.mark.parametrize("success, allowed, measured, first", [(0.5, 2, False, None), (0.9, 1, True, 1)])
def test_time_to_80_is_not_measured_when_the_cap_skips_a_deciding_point(tmp_path, monkeypatch, success, allowed,
                                                                         measured, first):
    fake = _clocked(monkeypatch, 4.0, success)  # the final eval takes 4 s, so cap_s=10 leaves room for `allowed` more evals
    run = _four_checkpoints(tmp_path, monkeypatch, fake)
    rep = ev.evaluate_run(tmp_path, tmp_path, run, "cpu", cap_s=4.0 * (allowed + 1) - 2)
    assert len(rep["sweep"]) == allowed and rep["meta"]["skipped"]
    assert rep["meta"]["time_to_80_measured"] is measured
    assert (rep["time_to_80"] or {}).get("iteration") == first


def test_no_saved_checkpoint_skips_the_sweep_but_writes_eval_json(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "evaluate", _fake_eval)
    monkeypatch.setattr(ev, "training_curve", lambda _: {})
    rep = ev.evaluate_run(tmp_path, tmp_path, {"last_iteration": None, "steps_per_iteration": 2, "num_envs": 3}, "cpu")
    assert rep["sweep"] == [] and rep["time_to_80"] is None and rep["final"]["success"] == 0.9
    assert rep["onnx_parity"] == {"pass": True} and rep["meta"]["error"] == "no saved checkpoints: sweep skipped"
    assert json.loads((tmp_path / "eval.json").read_text()) == rep


def test_cli_evaluates_every_run_in_a_package(packages, tmp_path, capsys):
    import shutil

    from mug_push.eval import main

    pair = tmp_path / "pair"  # a paired job's package: ppo/ and sac/ under one dir
    for algo in ("ppo", "sac"):
        shutil.copytree(packages[algo], pair / algo, ignore=shutil.ignore_patterns("tmp"))
    main([str(pair), "--episodes=8", "--device=cpu", "--episode_s=1.0"])
    out = json.loads(capsys.readouterr().out)
    assert set(out) == {str(pair / "ppo"), str(pair / "sac")}
    assert all(r["final"]["episodes"] == 8 and r["onnx_parity"]["pass"] for r in out.values())


def test_cli_exits_nonzero_without_a_package(tmp_path, capsys):
    from mug_push.eval import main

    with pytest.raises(SystemExit) as e:
        main([str(tmp_path), "--device=cpu"])
    assert e.value.code == 1 and json.loads(capsys.readouterr().out) == {}


def test_cli_records_a_failed_run_and_skips_tmp(packages, tmp_path, capsys):
    import shutil

    from mug_push.eval import main

    pair = tmp_path / "pair"
    for algo in ("ppo", "sac"):
        shutil.copytree(packages[algo], pair / algo)  # keeps tmp/, which must be skipped
    (pair / "sac" / "checkpoint.pt").unlink()
    with pytest.raises(SystemExit) as e:
        main([str(pair), "--episodes=8", "--device=cpu", "--episode_s=1.0"])
    out = json.loads(capsys.readouterr().out)
    assert e.value.code == 1 and set(out) == {str(pair / "ppo"), str(pair / "sac")}
    assert out[str(pair / "ppo")]["final"]["episodes"] == 8 and "error" in out[str(pair / "sac")]
