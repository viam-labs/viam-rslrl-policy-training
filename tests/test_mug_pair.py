import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mug_push.pair import child_cmd, child_env, run_pair

ARGV = ["--model_output_directory=/o", "--dataset_file=/d", "--algo=pair", "--seed=3", "--run_name=r",
        "--video_every_iters=250", "--time_limit_min=100"]


def test_child_cmd_swaps_algo_output_name_and_video():
    cmd = child_cmd(ARGV, "sac", Path("/o"), "r")
    assert cmd[:3] == [sys.executable, "-m", "mug_push.train"]
    assert "--dataset_file=/d" in cmd and "--seed=3" in cmd and "--time_limit_min=100" in cmd
    assert "--algo=pair" not in cmd and "--video_every_iters=250" not in cmd
    assert cmd[-4:] == ["--algo=sac", "--model_output_directory=/o/sac", "--run_name=r-sac", "--video_every_iters=0"]


def test_child_env_pins_one_gpu_and_ten_cpus(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    env = child_env(1)
    assert env["CUDA_VISIBLE_DEVICES"] == "1" and env["OMP_NUM_THREADS"] == "10"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    assert child_env(1)["CUDA_VISIBLE_DEVICES"] == "3"


class FakeProc:
    def __init__(self, rc):
        self.rc, self.terminated = rc, False

    def poll(self):
        return self.rc

    def terminate(self):
        self.terminated = True
        self.rc = -15


def _run(tmp_path, codes):
    launched = []

    def popen(cmd, env):
        launched.append((cmd, env["CUDA_VISIBLE_DEVICES"]))
        return FakeProc(codes[len(launched) - 1])

    a = SimpleNamespace(model_output_directory=tmp_path, run_name="r")
    rc = run_pair(a, ARGV, popen=popen, poll_s=0, gpus=2)
    return rc, launched, json.loads((tmp_path / "pair.json").read_text())


def test_pair_needs_two_gpus(tmp_path):
    a = SimpleNamespace(model_output_directory=tmp_path, run_name="r")
    with pytest.raises(SystemExit, match="2 GPUs"):
        run_pair(a, ARGV, popen=None, gpus=1)


def test_pair_runs_ppo_on_gpu0_and_sac_on_gpu1(tmp_path):
    rc, launched, result = _run(tmp_path, [0, 0])
    assert rc == 0
    assert [(c[-4], gpu) for c, gpu in launched] == [("--algo=ppo", "0"), ("--algo=sac", "1")]
    assert result["ppo"]["returncode"] == 0 and "wall_s" in result["sac"]
    assert result["sac"]["args"] == launched[1][0][3:] and "--algo=sac" in result["sac"]["args"]


def test_pair_fails_when_either_run_fails(tmp_path):
    rc, _, result = _run(tmp_path, [0, 1])
    assert rc == 1 and result["sac"]["returncode"] == 1


def test_a_failed_run_stops_the_other(tmp_path):
    rc, _, result = _run(tmp_path, [None, 1])  # PPO still running when SAC fails
    assert rc == 1 and result["ppo"]["returncode"] == -15


def test_child_cmd_rejects_space_separated_args():
    with pytest.raises(ValueError, match="--key=value"):
        child_cmd(["--algo", "pair"], "sac", Path("/o"), "r")


class StubbornProc(FakeProc):
    """Ignores terminate(); only kill() ends it."""

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.rc = -9


def test_a_run_that_ignores_terminate_is_killed(tmp_path):
    procs = [StubbornProc(None), FakeProc(1)]
    a = SimpleNamespace(model_output_directory=tmp_path, run_name="r")
    rc = run_pair(a, ARGV, popen=lambda cmd, env: procs.pop(0), poll_s=0, gpus=2, kill_after_s=0)
    assert rc == 1 and json.loads((tmp_path / "pair.json").read_text())["ppo"]["returncode"] == -9
