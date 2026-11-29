import numpy as np
import pytest

from mug_push import gate
from mug_push.rig import load_rig
from mug_push.sim_runner import sample_start

DATA_SEEDS = set(range(0, 480)) | set(range(1000, 1050))


def test_seed_gives_a_deterministic_start_inside_the_start_region():
    rig = load_rig()
    for seed in (100000, 100001, 100099):
        a, b = gate.episode_start(rig, seed), gate.episode_start(rig, seed)
        assert a == b
        (x, y), yaw, instruction = a
        assert rig.start_x[0] <= x <= rig.start_x[1] and rig.start_y[0] <= y <= rig.start_y[1]
        assert -np.pi <= yaw <= np.pi
        assert instruction == f"push the mug to the {('blue', 'pink')[seed % 2]} square"
    assert gate.episode_start(rig, 100000)[0] != gate.episode_start(rig, 100001)[0]


def test_gate_start_matches_the_runner_sampler():
    rig = load_rig()
    assert gate.episode_start(rig, 100007)[:2] == sample_start(rig, np.random.default_rng(100007))


def test_gate_seeds_are_held_out():
    seeds = gate.parse_seeds("100000-100099")
    assert seeds == list(range(100000, 100100))
    assert not set(seeds) & DATA_SEEDS
    with pytest.raises(SystemExit):
        gate.parse_seeds("400-499")  # overlaps the data seeds


def test_summary_overall_and_per_instruction():
    rows = [{"instruction": "push the mug to the blue square", "outcome": "success"},
            {"instruction": "push the mug to the blue square", "outcome": "timeout"},
            {"instruction": "push the mug to the pink square", "outcome": "success"},
            {"instruction": "push the mug to the pink square", "outcome": "success"}]
    s = gate.summarize(rows)
    assert (s["wins"], s["n"], s["rate"]) == (3, 4, 0.75)
    assert s["per_instruction"]["push the mug to the blue square"] == {"wins": 1, "n": 2, "rate": 0.5}
    assert s["per_instruction"]["push the mug to the pink square"] == {"wins": 2, "n": 2, "rate": 1.0}
    assert gate.summarize([])["rate"] == 0.0


class _Fake:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    async def do_command(self, cmd):
        self.calls.append(cmd)
        return self.reply(cmd) if callable(self.reply) else self.reply


def _machine(mug_xy, state="running"):
    from types import SimpleNamespace
    pose = {"pose": {"position": [*mug_xy, 0.05], "orientation_wxyz": [1, 0, 0, 0]}}
    return SimpleNamespace(arm=_Fake({}), gripper=_Fake({}), world=_Fake(pose),
                           controller=_Fake(lambda c: {"state": state, "last_error": "boom"}))


@pytest.fixture
def fast(monkeypatch):
    from mug_push import sim_runner
    monkeypatch.setattr(sim_runner, "HOME_WAIT_S", 0)
    monkeypatch.setattr(gate, "POLL_S", 0.05)


def test_episode_succeeds_when_the_mug_rests_on_its_square(fast):
    import asyncio
    rig = load_rig()
    m = _machine(rig.squares.blue_xy)
    row = asyncio.run(gate.run_episode(m, rig, 100000))  # even seed: blue
    assert row["outcome"] == "success" and 1.0 <= row["t_success_s"] < 2.0
    assert m.controller.calls[0] == {"command": "start", "task": "push the mug to the blue square"}
    assert m.controller.calls[-1] == {"command": "stop"}


def test_episode_fails_on_a_controller_error(fast):
    import asyncio
    rig = load_rig()
    m = _machine(rig.squares.blue_xy, state="error")
    row = asyncio.run(gate.run_episode(m, rig, 100000))
    assert row["outcome"] == "controller_error" and row["error"] == "boom" and row["t_success_s"] is None
    assert m.controller.calls[-1] == {"command": "stop"}
