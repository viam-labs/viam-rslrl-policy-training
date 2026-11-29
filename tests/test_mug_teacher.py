import asyncio
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mug_push import sim_runner
from mug_push.rig import load_rig
from mug_push.robot import load_so101
from mug_push.teacher import (JAW_CLOSED, JAW_OPEN, Contract, jaw_to_pct, load_contract, mug_on_target, observation,
                              pct_to_jaw, targets)

C = Contract(joint_names=[*"abcde", "gripper"], default=np.zeros(6), action_scale=math.radians(3), dt=0.05,
             terms=[("joint_pos", 6), ("joint_vel", 6), ("mug_pos", 3), ("mug_yaw", 2), ("target_xy", 2), ("last_action", 6)])


def test_jaw_percent_round_trip():
    assert jaw_to_pct(JAW_OPEN) == 100 and jaw_to_pct(JAW_CLOSED) == 0
    for q in np.linspace(JAW_CLOSED, JAW_OPEN, 7):
        assert abs(pct_to_jaw(jaw_to_pct(q)) - q) < 1e-9


def test_jaw_endpoints_match_the_training_ctrlrange():
    lo, hi = load_so101().actuator("gripper").ctrlrange
    assert (lo, hi) == pytest.approx((JAW_CLOSED, JAW_OPEN), abs=1e-5)


def test_observation_order_and_size():
    q, q_prev = np.arange(6) * 0.1, np.zeros(6)
    obs = observation(C, q, q_prev, mug_xyz=(0.2, 0.0, 0.0), mug_quat_wxyz=(1, 0, 0, 0), target_xy=(0.31, 0.09),
                      last_action=np.ones(6))
    assert obs.shape == (25,)
    np.testing.assert_allclose(obs[:6], q)  # minus default (zeros)
    np.testing.assert_allclose(obs[6:12], q / 0.05)
    np.testing.assert_allclose(obs[15:17], [1, 0])  # yaw 0 -> cos, sin
    np.testing.assert_allclose(obs[17:19], [0.31, 0.09])


def test_targets_clip_to_action_scale():
    q = np.zeros(6)
    t = targets(C, q, np.array([10, -10, 0.5, 0, 0, 0]))
    np.testing.assert_allclose(t[:3], [C.action_scale, -C.action_scale, 0.5 * C.action_scale])


def test_jaw_target_stays_in_range():
    q = np.array([0, 0, 0, 0, 0, JAW_OPEN])
    assert targets(C, q, np.ones(6))[-1] == JAW_OPEN
    assert 0 <= jaw_to_pct(targets(C, np.r_[np.zeros(5), JAW_CLOSED], -np.ones(6))[-1]) <= 100


def test_mug_on_target_needs_center_inside_square():
    assert mug_on_target((0.31, 0.09), (0.31, 0.09), size=0.076)
    assert not mug_on_target((0.26, 0.09), (0.31, 0.09), size=0.076)


PROBE_ONNX = Path("/tmp/mug-smoke/policy.onnx")


@pytest.mark.skipif(not PROBE_ONNX.exists(), reason="run mug_push.train --mode=probe into /tmp/mug-smoke first")
def test_load_contract_reads_the_exported_metadata():
    c = load_contract(str(PROBE_ONNX))
    assert len(c.joint_names) == 6 and c.joint_names[-1] == "gripper" and c.default.shape == (6,)
    assert sum(d for _, d in c.terms) == 25 and c.dt == 0.05


# The runner's episode loop against a fake machine.


class Fake:
    def __init__(self, delay=0.0):
        self.calls, self.delay = [], delay

    async def do_command(self, cmd):
        self.calls.append(cmd)
        if cmd.get("command") == "get_prop_pose":
            xy = load_rig().squares.blue_xy  # episode 0 is blue: on target from the first step
            return {"prop": cmd["prop"], "pose": {"position": [*xy, 0.0], "orientation_wxyz": [1, 0, 0, 0]}}
        if "get" in cmd:
            return {"position": 50.0}
        return {}

    async def get_joint_positions(self):
        await asyncio.sleep(self.delay)
        return SimpleNamespace(values=[0.0] * 5)


class FakeSession:
    def get_inputs(self):
        return [SimpleNamespace(name="obs")]

    def run(self, _, feed):
        assert feed["obs"].shape == (1, 25)
        return [np.full((1, 6), 10.0)]  # saturating: pushes the jaw past open


class FakeLabelArm:
    def __init__(self):
        self.labels = []

    async def move_to_joint_positions(self, positions):
        self.labels.append(list(positions.values))


def _run(tmp_path, monkeypatch, arm_delay=0.0, capture=True, extra=()):
    monkeypatch.setattr(sim_runner, "HOME_WAIT_S", 0.0)
    m = SimpleNamespace(arm=Fake(arm_delay), gripper=Fake(), world=Fake(), capture=Fake() if capture else None,
                        label=FakeLabelArm())
    a = sim_runner.parse_args(["--model", "x.onnx", "--address", "x", "--episodes", "1", "--out", str(tmp_path),
                               "--run", "t", *(["--capture"] if capture else []), *extra])
    rows = asyncio.run(sim_runner.run(m, FakeSession(), C, a))
    return m, rows


def test_runner_episode_succeeds_and_logs(tmp_path, monkeypatch):
    m, rows = _run(tmp_path, monkeypatch)
    assert rows[0]["outcome"] == "success" and rows[0]["steps"] == 20 and rows[0]["overruns"] == 0
    assert json.loads((tmp_path / "episodes.jsonl").read_text())["episode"] == "t-0"
    assert len(json.loads((tmp_path / "poses" / "t-0.json").read_text())) == 20
    sets = [c["set"] for c in m.gripper.calls if "set" in c]
    assert sets and all(0 <= s <= 100 for s in sets)
    start, stop = m.capture.calls
    assert start["start_capture"] and start["frequency_hz"] == 20
    assert start["tags"] == ["cmd:push the mug to the blue square", "episode:t-0", "teacher:t"]
    assert stop == {"stop_capture": True}


def test_runner_counts_overruns(tmp_path, monkeypatch):
    _, rows = _run(tmp_path, monkeypatch, arm_delay=0.07, capture=False)
    assert rows[0]["outcome"] == "overrun" and rows[0]["overruns"] == 4


def test_runner_writes_clean_labels_in_degrees(tmp_path, monkeypatch):
    monkeypatch.setattr(sim_runner, "DART_BURST_P", 1.0)  # noise on every step
    m, rows = _run(tmp_path, monkeypatch, extra=["--dart", "1", "--label_arm", "--post_hold_s", "0.01"])
    assert rows[0]["dart"] and rows[0]["outcome"] == "success"
    home, *steps, held = m.label.labels
    assert home == pytest.approx(np.degrees(C.default[:5]).tolist())
    arm = [c["values"] for c in m.arm.calls if c.get("command") == "set_joint_targets_radians"][1:]  # after home
    assert len(steps) == 19 and len(arm) == 20  # 19 teacher steps, then the hold
    for label, cmd in zip(steps, arm):
        assert label == pytest.approx([3.0] * 5)  # joints at 0 + action_scale, before noise
        assert np.radians(label) != pytest.approx(cmd)  # the follower got the noisy target
    assert held == pytest.approx([0.0] * 5) and arm[-1] == pytest.approx([0.0] * 5)  # the held pose


def test_runner_without_label_arm_never_labels(tmp_path, monkeypatch):
    m, _ = _run(tmp_path, monkeypatch)
    assert m.label.labels == []
