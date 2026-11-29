import asyncio
import math
from types import SimpleNamespace

import numpy as np
import pytest

from mug_push import dagger, sim_runner
from mug_push.rig import load_rig
from mug_push.teacher import Contract

C = Contract(joint_names=[*"abcde", "gripper"], default=np.zeros(6), action_scale=math.radians(3), dt=0.05,
             terms=[("joint_pos", 6), ("joint_vel", 6), ("mug_pos", 3), ("mug_yaw", 2), ("target_xy", 2), ("last_action", 6)])
TIPPED = [math.cos(math.radians(20)), math.sin(math.radians(20)), 0, 0]  # 40 degrees off vertical


class Fake:
    def __init__(self, reply=None):
        self.reply, self.calls, self.moves = reply or (lambda c: {}), [], []

    async def do_command(self, cmd):
        self.calls.append(cmd)
        return self.reply(cmd)

    async def get_joint_positions(self):
        return SimpleNamespace(values=[0.0] * 5)

    async def move_to_joint_positions(self, positions):
        self.moves.append(list(positions.values))


class FakeSession:
    def get_inputs(self):
        return [SimpleNamespace(name="obs")]

    def run(self, _, feed):
        return [np.full((1, 6), 10.0)]


def _machine(mug_xy, quat=(1, 0, 0, 0), state="running"):
    pose = {"pose": {"position": [*mug_xy, 0.0], "orientation_wxyz": list(quat)}}
    return SimpleNamespace(arm=Fake(), gripper=Fake(lambda c: {"position": 50.0}), world=Fake(lambda c: pose),
                           capture=Fake(), controller=Fake(lambda c: {"state": state, "last_error": "boom"}),
                           label=Fake())


def _run(m, tmp_path, monkeypatch, seeds="20000", post_hold_s="0"):
    monkeypatch.setattr(sim_runner, "HOME_WAIT_S", 0.0)
    a = dagger.parse_args(["--model", "x.onnx", "--address", "x", "--seeds", seeds, "--out", str(tmp_path),
                           "--run", "d1", "--post_hold_s", post_hold_s])
    return asyncio.run(dagger.run(m, FakeSession(), C, a))


def test_episode_end_counts_the_hold_and_faults():
    rig = load_rig()
    on, quat = rig.squares.blue_xy, [1, 0, 0, 0]
    a = tuple(on[:2])
    assert sim_runner.episode_end(rig, on, quat, on, sim_runner.HOLD0, 3) == ((1, a), None)
    assert sim_runner.episode_end(rig, on, quat, on, (2, a), 3) == ((3, a), "success")
    assert sim_runner.episode_end(rig, on, quat, rig.squares.pink_xy, (2, a), 3) == (sim_runner.HOLD0, None)
    assert sim_runner.episode_end(rig, on, TIPPED, rig.squares.pink_xy, sim_runner.HOLD0, 3) == (sim_runner.HOLD0, "tipped")
    slid = (on[0] + 0.005, on[1], *on[2:])  # still on the square, but 5 mm from where the hold began: restart it
    assert sim_runner.episode_end(rig, slid, quat, on, (2, a), 3) == ((1, tuple(slid[:2])), None)


def test_seeds_stay_clear_of_the_gate():
    assert dagger.parse_seeds("20000-20199") == list(range(20000, 20200))
    with pytest.raises(SystemExit):
        dagger.parse_seeds("99990-100010")


def test_success_labels_teacher_arm_never_the_follower(tmp_path, monkeypatch):
    m = _machine(load_rig().squares.blue_xy)  # even seed: blue, on target from the first step
    row, = _run(m, tmp_path, monkeypatch, post_hold_s="0.01")
    assert row["outcome"] == "success" and row["steps"] == 20 and row["t_fault_wall"] is None and row["t_end_wall"]
    home, *steps, held = m.label.moves
    assert len(steps) == 19 and all(s == pytest.approx([3.0] * 5) for s in steps)  # joints at 0 + action_scale
    assert held == pytest.approx([0.0] * 5)
    # the follower only got the reset's home command; the student (controller) drives it
    assert m.arm.moves == [] and [c["command"] for c in m.arm.calls] == ["set_joint_targets_radians"]
    assert not any("set" in c for c in m.gripper.calls[1:])  # after the reset's jaw
    assert m.controller.calls[0] == {"command": "start", "task": "push the mug to the blue square"}
    assert m.controller.calls[-1] == {"command": "stop"}
    start, stop = m.capture.calls
    assert start["tags"] == ["cmd:push the mug to the blue square", "episode:d1-20000", "dagger:d1"]
    assert start["frequency_hz"] == 20 and stop == {"stop_capture": True}
    assert (tmp_path / "episodes.jsonl").read_text().count("\n") == 1


def test_tip_ends_the_episode_and_records_when(tmp_path, monkeypatch):
    m = _machine(load_rig().squares.blue_xy, quat=TIPPED)
    row, = _run(m, tmp_path, monkeypatch)
    assert row["outcome"] == "tipped" and row["steps"] == 1 and row["t_fault_wall"] == row["t_end_wall"]
    assert m.controller.calls[-1] == {"command": "stop"} and m.capture.calls[-1] == {"stop_capture": True}


def test_aborts_after_consecutive_controller_errors(tmp_path, monkeypatch):
    m = _machine(load_rig().squares.blue_xy, state="error")
    rows = _run(m, tmp_path, monkeypatch, seeds="20000-20009")
    assert len(rows) == 5 and all(r["outcome"] == "controller_error" and r["error"] == "boom" for r in rows)
    assert len(m.label.moves) == 5  # home only: no teacher labels without a running student
