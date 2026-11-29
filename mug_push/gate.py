"""G2: score the SmolVLA student (viam-labs:vla policy + controller) on the mujoco-sim mug cell.

    VIAM_API_KEY=... VIAM_API_KEY_ID=... uv run python -m mug_push.gate --seeds 100000-100099 \\
        --out runs/gate.jsonl --address <machine>.viam.cloud [--controller vla-controller]

Per seed: reset, place the mug (the runner's sampler), home, then start the controller with the seed's
instruction and poll every 0.3 s until the mug sits still on its square for 1 s (success), 30 s pass, the mug
tips or leaves the workspace, or the controller reports an error. One JSONL row per seed; the last line is the
summary. Gate seeds start at 100000, clear of the data seeds (0-479, 1000-1049).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .cell import MUG_PROP
from .rig import load_rig
from .sim_runner import ARM, EPISODE_S, GRIPPER, HOLD_S, WORLD, mug_fault, reset_episode, sample_start
from .teacher import mug_on_target

GATE_MIN_SEED = 100000
POLL_S, STILL_M, MAX_CONSECUTIVE_ERRORS = 0.3, 0.001, 5


def seed_range(spec: str) -> list[int]:
    lo, _, hi = spec.partition("-")
    return list(range(int(lo), int(hi or lo) + 1))


def parse_seeds(spec: str) -> list[int]:
    seeds = seed_range(spec)
    if not seeds or seeds[0] < GATE_MIN_SEED:
        raise SystemExit(f"gate seeds must be >= {GATE_MIN_SEED} (lower ones are the training data's)")
    return seeds


def episode_start(rig, seed: int) -> tuple[list[float], float, str]:
    start, yaw = sample_start(rig, np.random.default_rng(seed))
    return start, yaw, f"push the mug to the {('blue', 'pink')[seed % 2]} square"  # the runner's alternation


def summarize(rows: list[dict]) -> dict:
    def score(rs):
        wins = sum(r["outcome"] == "success" for r in rs)
        return {"wins": wins, "n": len(rs), "rate": wins / len(rs) if rs else 0.0}

    by = {}
    for r in rows:
        by.setdefault(r["instruction"], []).append(r)
    return {**score(rows), "per_instruction": {k: score(v) for k, v in sorted(by.items())}}


async def run_episode(m: SimpleNamespace, rig, seed: int) -> dict:
    start, yaw, instruction = episode_start(rig, seed)
    target = rig.squares.blue_xy if "blue" in instruction else rig.squares.pink_xy
    # home as training's init state: rig home, jaw at 0 rad (what the runner's contract default holds)
    await reset_episode(m, start, yaw, [*np.radians(rig.home_deg), 0.0])
    outcome, polls, t_success, error, prev, held_since = "timeout", 0, None, "", None, None
    t0 = time.monotonic()
    try:
        await m.controller.do_command({"command": "start", "task": instruction})
        while (now := time.monotonic()) - t0 < EPISODE_S:
            polls += 1
            pose, status = await asyncio.gather(
                m.world.do_command({"command": "get_prop_pose", "prop": MUG_PROP}),
                m.controller.do_command({"command": "status"}), return_exceptions=True)
            if isinstance(status, BaseException) or status.get("state") == "error":
                outcome, error = "controller_error", str(status if isinstance(status, BaseException) else status.get("last_error"))
                break
            if isinstance(pose, BaseException):
                raise pose
            pos, quat = pose["pose"]["position"], pose["pose"]["orientation_wxyz"]
            still = prev is not None and math.dist(pos, prev) < STILL_M
            held_since = (held_since or now) if still and mug_on_target(pos, target, rig.squares.size) else None
            prev = pos
            if held_since is not None and now - held_since >= HOLD_S:
                outcome, t_success = "success", round(now - t0, 2)
                break
            if fault := mug_fault(rig, pos, quat):
                outcome = fault
                break
            await asyncio.sleep(max(0.0, t0 + polls * POLL_S - time.monotonic()))
    finally:
        try:
            await m.controller.do_command({"command": "stop"})
        except Exception as e:  # keep the row; a dead controller shows as the next seed's error
            error = error or f"stop: {e}"
    row = {"episode": f"gate-{seed}", "seed": seed, "instruction": instruction, "start_xy": start,
           "start_yaw": yaw, "outcome": outcome, "steps": polls, "t_success_s": t_success}
    return row | ({"error": error} if error else {})


async def run(m: SimpleNamespace, a: argparse.Namespace) -> dict:
    rig, rows, streak = load_rig(), [], 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        rows.append(await run_episode(m, rig, seed))
        with open(a.out, "a") as f:
            f.write(json.dumps(rows[-1]) + "\n")
        print(json.dumps(rows[-1]), flush=True)
        streak = streak + 1 if rows[-1]["outcome"] == "controller_error" else 0
        if streak >= MAX_CONSECUTIVE_ERRORS:
            print(f"aborting: {streak} consecutive controller errors", flush=True)
            break
    s = summarize(rows)
    print(json.dumps({"G2": "pass" if s["wins"] >= 0.7 * len(a.seeds) else "fail", **s}), flush=True)
    return s


async def main(argv=None) -> None:
    from viam.components.arm import Arm
    from viam.components.generic import Generic
    from viam.components.gripper import Gripper
    from viam.robot.client import RobotClient
    from viam.services.generic import Generic as GenericService

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--seeds", type=parse_seeds, default="100000-100099", help="lo-hi, inclusive")
    p.add_argument("--out", type=Path, required=True, help="JSONL, appended")
    p.add_argument("--address", required=True)
    p.add_argument("--controller", default="vla-controller")
    a = p.parse_args(argv)
    key, key_id = os.environ.get("VIAM_API_KEY"), os.environ.get("VIAM_API_KEY_ID")
    if not (key and key_id):
        raise SystemExit("set VIAM_API_KEY and VIAM_API_KEY_ID")
    robot = await RobotClient.at_address(a.address, RobotClient.Options.with_api_key(api_key=key, api_key_id=key_id))
    try:
        m = SimpleNamespace(arm=Arm.from_robot(robot, ARM), gripper=Gripper.from_robot(robot, GRIPPER),
                            world=Generic.from_robot(robot, WORLD),
                            controller=GenericService.from_robot(robot, a.controller))
        await run(m, a)
    finally:
        await robot.close()


if __name__ == "__main__":
    asyncio.run(main())
