import asyncio
import math
from types import SimpleNamespace

import numpy as np

from mug_push import hg_dagger, sim_runner
from mug_push.rig import load_rig
from test_mug_dagger import C, Fake, FakeSession

TILTED = [math.cos(math.radians(7.5)), math.sin(math.radians(7.5)), 0, 0]  # 15 degrees off vertical


class World(Fake):
    """The mug's pose, from a function of how many poses have been read: lets a test script the episode."""

    def __init__(self, pose_at):
        self.reads, self.pose_at = 0, pose_at
        super().__init__(self._reply)

    def _reply(self, cmd):
        if cmd.get("command") != "get_prop_pose":
            return {}
        self.reads += 1
        xy, quat = self.pose_at(self.reads)
        return {"pose": {"position": [*xy, 0.0], "orientation_wxyz": list(quat)}}


def _machine(pose_at):
    return SimpleNamespace(arm=Fake(), gripper=Fake(lambda c: {"position": 50.0}), world=World(pose_at),
                           capture=Fake(), controller=Fake(lambda c: {"state": "running"}), label=Fake())


def _run(m, tmp_path, monkeypatch, *extra):
    monkeypatch.setattr(sim_runner, "HOME_WAIT_S", 0.0)
    monkeypatch.setattr(hg_dagger, "STEP_S", 0.0)  # no real-time pacing in tests
    a = hg_dagger.parse_args(["--model", "x.onnx", "--address", "x", "--seeds", "20000", "--out", str(tmp_path),
                              "--run", "hg1", "--stall_s", "0.5", "--min_student_s", "0.5", *extra])
    return asyncio.run(hg_dagger.run(m, FakeSession(), C, a))[0]


def _target(seed=20000):
    rig = load_rig()
    from mug_push.gate import episode_start
    _, _, instruction = episode_start(rig, seed)
    return rig.squares.blue_xy if "blue" in instruction else rig.squares.pink_xy


def _starts(m):
    return [c for c in m.capture.calls if c.get("start_capture")]


def test_a_student_success_is_not_captured(tmp_path, monkeypatch):
    on = _target()
    m = _machine(lambda n: (on, (1, 0, 0, 0)))
    row = _run(m, tmp_path, monkeypatch)
    assert row["outcome"] == "success" and row["driver"] == "student"
    assert not _starts(m)  # HG-DAgger keeps only the expert's segments
    assert {"command": "stop"} in m.controller.calls  # the student is stopped at the end either way


def test_a_stalled_student_hands_over_and_the_teacher_finishes(tmp_path, monkeypatch):
    on, off = _target(), (0.18, 0.0)
    m = _machine(lambda n: (off, (1, 0, 0, 0)) if n < 40 else (on, (1, 0, 0, 0)))  # parked off target until the teacher moves it
    row = _run(m, tmp_path, monkeypatch)
    assert row["takeover_reason"] == "stall" and row["driver"] == "teacher" and row["outcome"] == "success"
    assert {"command": "stop"} in m.controller.calls  # the student is stopped before the teacher drives
    (start,) = _starts(m)
    assert f"episode:hg1-20000" in start["tags"] and "hgdagger:hg1" in start["tags"]
    assert any(c.get("command") == "set_joint_targets_radians" for c in m.arm.calls)  # the teacher drives the arm
    assert any("set" in c for c in m.gripper.calls)  # and the jaw
    assert m.label.moves  # and labels every step it drives
    assert {"stop_capture": True} in m.capture.calls


def test_tilt_triggers_a_takeover_before_the_mug_tips(tmp_path, monkeypatch):
    off = (0.18, 0.0)
    m = _machine(lambda n: (off, TILTED if n > 3 else (1, 0, 0, 0)))
    row = _run(m, tmp_path, monkeypatch, "--max_s", "1")
    assert row["takeover_reason"] == "tilt" and row["driver"] == "teacher"


def test_no_takeover_while_the_student_makes_progress(tmp_path, monkeypatch):
    target = np.array(_target())
    start = target + np.array([-0.15, 0.0])
    # the mug closes 5 mm per read, then reaches the square
    m = _machine(lambda n: (tuple(start + (target - start) * min(1.0, n / 30)), (1, 0, 0, 0)))
    row = _run(m, tmp_path, monkeypatch)
    assert row["outcome"] == "success" and row["driver"] == "student" and row["takeover_reason"] is None
