import json
from pathlib import Path

import pytest

from mug_push.train import parse_args


def test_viam_args_and_defaults():
    a = parse_args(["--model_output_directory=/o", "--dataset_file=/d", "--max_iterations='10'"])
    assert a.model_output_directory == Path("/o")
    assert a.max_iterations == 10 and a.mode == "train" and a.num_envs == 4096
    assert a.run_name.startswith("mug-push-")


def test_unknown_arg_exits_2():
    with pytest.raises(SystemExit) as e:
        parse_args(["--model_output_directory=/o", "--bogus=1"])
    assert e.value.code == 2


def test_resume_from_parses_and_places_the_packaged_checkpoint(tmp_path):
    from mug_push.train import prepare_resume

    a = parse_args(["--model_output_directory=/o", "--resume_from=viam:org1/mug-push-teacher@9-still600"])
    assert a.resume_from == "viam:org1/mug-push-teacher@9-still600"
    got = []

    def download(ref, dest):  # stands in for the registry download: the package as write_package lays it out
        got.append(ref)
        (dest / "pkg").mkdir(parents=True)
        (dest / "pkg" / "checkpoint.pt").write_bytes(b"ckpt")
        return dest / "pkg"

    run, name = prepare_resume(a.resume_from, tmp_path / "logs", download)
    assert got == [a.resume_from]
    assert (tmp_path / "logs" / run / name).read_bytes() == b"ckpt"  # where mjlab's get_checkpoint_path looks


def test_resume_from_rejects_a_package_without_a_checkpoint(tmp_path):
    from mug_push.train import prepare_resume

    def download(ref, dest):
        (dest / "pkg").mkdir(parents=True)
        return dest / "pkg"

    with pytest.raises(SystemExit, match="checkpoint.pt"):
        prepare_resume("viam:o/m@1", tmp_path / "logs", download)


def test_bad_package_reference_exits():
    from model.viam_package import parse_ref

    assert parse_ref("viam:o/m@1") == ("o", "m", "1")
    for bad in ("o/m@1", "viam:o/m", "viam:/m@1"):
        with pytest.raises(SystemExit):
            parse_ref(bad)


def test_metrics_read_rsl_rl_6_tags(tmp_path):
    from torch.utils.tensorboard import SummaryWriter

    from mug_push.train import build_metrics

    w = SummaryWriter(str(tmp_path))
    for it in range(3):
        w.add_scalar("Training/mean_reward", float(it), it)
        w.add_scalar("Training/mean_episode_length", 50.0, it)
        w.add_scalar("Performance/steps_per_second", 100.0, it)
        w.add_scalar("Episode_Termination/success", 1.0, it)
        w.add_scalar("Episode_Termination/time_out", 3.0, it)
    w.close()
    m = build_metrics(tmp_path)
    assert m["mean_reward"] == [0.0, 1.0, 2.0]
    assert m["mean_episode_length"] == [50.0] * 3
    assert m["steps_per_s"] == [100.0] * 3
    assert m["success_rate"] == [0.25] * 3


def test_algo_and_time_limit_args():
    a = parse_args(["--model_output_directory=/o"])
    assert a.algo == "ppo" and a.time_limit_min == 0
    a = parse_args(["--model_output_directory=/o", "--algo='sac'", "--time_limit_min=90"])
    assert a.algo == "sac" and a.time_limit_min == 90


def test_sac_args_defaults_and_values():
    a = parse_args(["--model_output_directory=/o"])
    assert (a.sac_network, a.sac_num_updates, a.sac_batch_size, a.sac_lr) == ("pposize", 8, 4096, 3e-4)
    a = parse_args(["--model_output_directory=/o", "--sac_network='residual'", "--sac_num_updates=16",
                    "--sac_batch_size=2048", "--sac_lr=1e-3"])
    assert (a.sac_network, a.sac_num_updates, a.sac_batch_size, a.sac_lr) == ("residual", 16, 2048, 1e-3)


@pytest.mark.parametrize("bad", [["--algo=sac", "--resume_from=viam:o/m@1"], ["--algo=pair", "--resume_from=viam:o/m@1"],
                                 ["--algo=sac", "--gpus=2"], ["--time_limit_min=90", "--gpus=2"], ["--algo=dqn"],
                                 ["--algo=pair", "--mode=probe"], ["--sac_network=big"], ["--sac_num_updates=0"],
                                 ["--sac_batch_size=100"], ["--sac_lr=0.1"]])
def test_invalid_combinations_exit_2(bad):
    with pytest.raises(SystemExit) as e:
        parse_args(["--model_output_directory=/o", *bad])
    assert e.value.code == 2


@pytest.mark.parametrize("args, want", [((0, 2, "ppo", 0), 2), ((0, 2, "sac", 0), 1), ((0, 2, "ppo", 90), 1),
                                        ((2, 4, "ppo", 0), 2), ((0, 0, "sac", 0), 0)])
def test_gpus_to_use(args, want):
    from mug_push.train import _gpus_to_use

    assert _gpus_to_use(*args) == want


def test_write_package_records_the_run(tmp_path):
    import json

    from mug_push.task import TaskParams
    from mug_push.train import write_package

    logs, out = tmp_path / "logs", tmp_path / "out"
    logs.mkdir(), out.mkdir()
    (logs / "model_6.pt").write_bytes(b"x")
    (logs / "logs.onnx").write_bytes(b"x")
    run = {"algo": "sac", "steps_per_iteration": 8, "max_iterations": 6, "time_limit_min": 0, "stopped": "max_iterations"}
    write_package(out, logs, TaskParams(), "r", run)
    assert json.loads((out / "config.json").read_text())["run"] == run


def test_pair_ignores_the_gpu_limit():
    a = parse_args(["--model_output_directory=/o", "--algo=pair", "--time_limit_min=60", "--gpus=2"])
    assert a.algo == "pair" and a.gpus == 2


def _train(tmp_path, monkeypatch, argv, raises=None, raises_eval=False, probe=False):
    """train() on CPU with the heavy calls stubbed; returns the run dict given to write_package and what run_sac saw."""
    import mug_push.sac
    import mug_push.train as T
    from mug_push.task.runner import MugPushRunner

    seen = {}

    def fake(*args, **kw):
        seen["fail_fast_iters"] = MugPushRunner.fail_fast_iters
        args[2].mkdir(parents=True)  # log_dir is the third argument of both
        if raises:
            raise raises("limit")

    monkeypatch.setattr(T, "device", lambda: "cpu")
    monkeypatch.setattr(T, "_run", fake)
    monkeypatch.setattr(mug_push.sac, "run_sac", fake)
    monkeypatch.setattr(T, "write_package", lambda out, log_dir, p, name, run: seen.update(run=run))
    import mug_push.eval as E

    def fake_eval(out, log_dir, run, device, **kw):
        seen["eval"] = run
        seen["cap_s"] = kw.get("cap_s")
        if raises_eval:
            raise RuntimeError("eval broke")

    monkeypatch.setattr(E, "evaluate_run", fake_eval)
    a = parse_args(["--model_output_directory=" + str(tmp_path), "--num_envs=16", "--max_iterations=10",
                    "--fail_fast_iters=100", "--seed=7", *argv])
    a.gl = {"backend": None}
    T.train(a, probe=probe)
    return seen


def test_train_records_sac_run(tmp_path, monkeypatch):
    seen = _train(tmp_path, monkeypatch, ["--algo=sac"])
    run = seen["run"]
    assert run["algo"] == "sac" and run["max_iterations"] == 30 and seen["fail_fast_iters"] == 300
    assert run["steps_per_iteration"] == 8 and run["seed"] == 7 and run["num_envs"] == 16
    assert run["sac"]["network"] == "pposize" and run["stopped"] == "max_iterations"
    assert run["last_iteration"] is None and run["train_s"] >= 0


def test_train_records_time_limit_stop(tmp_path, monkeypatch):
    from mug_push.task.runner import TimeLimitReached

    run = _train(tmp_path, monkeypatch, ["--time_limit_min=1"], raises=TimeLimitReached)["run"]
    assert run["stopped"] == "time_limit" and run["time_limit_min"] == 1


def test_train_records_ppo_run(tmp_path, monkeypatch):
    run = _train(tmp_path, monkeypatch, ["--algo=ppo"])["run"]
    assert run["algo"] == "ppo" and "sac" not in run and run["max_iterations"] == 10
    assert run["steps_per_iteration"] == 24


def test_train_evaluates_after_writing_the_package(tmp_path, monkeypatch):
    seen = _train(tmp_path, monkeypatch, ["--algo=sac"])
    assert seen["eval"] is seen["run"] and seen["run"]["train_start_unix"] > 0


def test_an_eval_error_keeps_the_package_and_is_recorded(tmp_path, monkeypatch):
    seen = _train(tmp_path, monkeypatch, [], raises_eval=True)
    assert "run" in seen  # the package was written
    err = json.loads((tmp_path / "eval.json").read_text())["meta"]["error"]
    assert "eval broke" in err


def test_job_limit_flag():
    assert parse_args(["--model_output_directory=/o", "--job_limit_min=130"]).job_limit_min == 130
    with pytest.raises(SystemExit):
        parse_args(["--model_output_directory=/o", "--job_limit_min=-1"])


def test_eval_cap_follows_the_job_deadline(tmp_path, monkeypatch):
    assert parse_args(["--model_output_directory=/o"]).job_limit_min == 130  # no flag: still respects a 130-min job
    assert 0 < _train(tmp_path, monkeypatch, [])["cap_s"] <= 900  # the 130-min deadline is far off at test start
    assert _train(tmp_path, monkeypatch, ["--job_limit_min=1"])["cap_s"] == 0  # 60 s limit < 300 s margin
    assert 0 < _train(tmp_path, monkeypatch, ["--job_limit_min=10"])["cap_s"] <= 300


def test_probe_skips_the_eval(tmp_path, monkeypatch):
    assert "eval" not in _train(tmp_path, monkeypatch, ["--mode=probe"], probe=True)
