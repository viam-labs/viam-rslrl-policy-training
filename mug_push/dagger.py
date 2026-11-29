"""DAgger: run the SmolVLA student (vla:controller) on the mug cell while the PPO teacher labels every state it visits.

    VIAM_API_KEY=... VIAM_API_KEY_ID=... uv run python -m mug_push.dagger --model policy.onnx \\
        --address <machine>.viam.cloud --seeds 20000-20199 --out runs/dagger1 --run dagger1 \\
        [--controller vla-controller] [--post_hold_s 1.5]

Per seed: reset as the gate does, start capture (tags cmd:, episode:<run>-<seed>, dagger:<run>), start the
controller, and at 20 Hz read the follower and the mug, run the teacher as the runner does and write its 5 arm
targets (degrees) to teacher-arm; the labeler never commands the follower. The episode ends when the mug has sat on
its square for 1 s (then the label holds the pose at success for --post_hold_s while capture continues), the mug
tips or leaves the workspace, the controller errors, or 30 s pass. Then the controller and capture stop and one JSONL
row goes to <out>/episodes.jsonl, failures included: t_end_wall is when the episode ended (before any post-success
hold), t_fault_wall when the mug tipped or left (frames after it can be trimmed later).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .cell import LABEL_ARM
from .gate import GATE_MIN_SEED, MAX_CONSECUTIVE_ERRORS, episode_start, seed_range
from .rig import load_rig
from .sim_runner import (ARM, CAPTURE, EPISODE_S, GRIPPER, HOLD_S, WORLD, HOLD0, episode_end, read_state, reset_episode,
                         send_label, teacher_step)


def parse_seeds(spec: str) -> list[int]:
    seeds = seed_range(spec)
    if not seeds or seeds[-1] >= GATE_MIN_SEED:
        raise SystemExit(f"DAgger seeds must be < {GATE_MIN_SEED} (the gate's)")
    return seeds


async def run_episode(m: SimpleNamespace, sess, c, rig, a: argparse.Namespace, seed: int) -> dict:
    """m: arm, gripper, world, capture, controller, label (teacher-arm)."""
    start, yaw, instruction = episode_start(rig, seed)
    target = rig.squares.blue_xy if "blue" in instruction else rig.squares.pink_xy
    await reset_episode(m, start, yaw, [*np.radians(rig.home_deg), 0.0], m.label)  # the gate's home, jaw at 0 rad
    await m.capture.do_command({"start_capture": True, "frequency_hz": round(1 / c.dt), "tags": [
        f"cmd:{instruction}", f"episode:{a.run}-{seed}", f"dagger:{a.run}"]})
    hold_steps, max_steps = round(HOLD_S / c.dt), round(EPISODE_S / c.dt)
    q_prev, last = None, np.zeros(len(c.joint_names))
    outcome, error, hold, overruns, step, t_end, t_fault = "timeout", "", HOLD0, 0, 0, None, None
    try:
        await m.controller.do_command({"command": "start", "task": instruction})
        next_t = time.monotonic()
        for step in range(max_steps):
            state, status = await asyncio.gather(read_state(m), m.controller.do_command({"command": "status"}),
                                                 return_exceptions=True)
            if isinstance(status, BaseException) or status.get("state") == "error":
                outcome, error = "controller_error", str(status if isinstance(status, BaseException) else status.get("last_error"))
                break
            if isinstance(state, BaseException):
                raise state
            q, pos, quat = state
            q_prev = q if q_prev is None else q_prev
            hold, end = episode_end(rig, pos, quat, target, hold, hold_steps)
            if end:
                outcome = end
                if end == "success" and a.post_hold_s > 0:  # label the pose at success; capture keeps recording
                    t_end = time.time()
                    await send_label(m.label, q)
                    await asyncio.sleep(a.post_hold_s)
                break
            last, t = teacher_step(sess, c, q, q_prev, pos, quat, target, last)
            await send_label(m.label, t)
            q_prev = q
            next_t += c.dt
            late = time.monotonic() - next_t
            if late > 0:
                overruns, next_t = overruns + 1, time.monotonic()  # resync; labels stay fresh, capture runs on its own
            else:
                await asyncio.sleep(-late)
        t_end = t_end or time.time()
        t_fault = t_end if outcome in ("tipped", "out_of_workspace") else None
    finally:
        try:
            await m.controller.do_command({"command": "stop"})
        except Exception as e:  # keep the row; a dead controller shows as the next seed's error
            error = error or f"stop: {e}"
        await m.capture.do_command({"stop_capture": True})
    row = {"episode": f"{a.run}-{seed}", "seed": seed, "instruction": instruction, "start_xy": start,
           "start_yaw": yaw, "outcome": outcome, "steps": step + 1, "overruns": overruns,
           "t_end_wall": t_end, "t_fault_wall": t_fault}
    return row | ({"error": error} if error else {})


async def run(m: SimpleNamespace, sess, c, a: argparse.Namespace) -> list[dict]:
    rig, rows, streak = load_rig(), [], 0
    a.out.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        rows.append(await run_episode(m, sess, c, rig, a, seed))
        with open(a.out / "episodes.jsonl", "a") as f:
            f.write(json.dumps(rows[-1]) + "\n")
        print(json.dumps(rows[-1]), flush=True)
        streak = streak + 1 if rows[-1]["outcome"] == "controller_error" else 0
        if streak >= MAX_CONSECUTIVE_ERRORS:
            print(f"aborting: {streak} consecutive controller errors", flush=True)
            break
    wins = sum(r["outcome"] == "success" for r in rows)
    print(f"student success {wins}/{len(rows)}", flush=True)
    return rows


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help="the teacher's policy.onnx")
    p.add_argument("--address", required=True)
    p.add_argument("--seeds", type=parse_seeds, required=True, help="lo-hi, inclusive")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run", required=True, help="names episodes and the dagger: tag")
    p.add_argument("--controller", default="vla-controller")
    p.add_argument("--post_hold_s", type=float, default=0.0, help="after success, keep capturing this long")
    return p.parse_args(argv)


async def main(argv=None) -> None:
    import onnxruntime as ort
    from viam.components.arm import Arm
    from viam.components.generic import Generic
    from viam.components.gripper import Gripper
    from viam.components.sensor import Sensor
    from viam.robot.client import RobotClient
    from viam.services.generic import Generic as GenericService

    from .teacher import load_contract

    a = parse_args(argv)
    key, key_id = os.environ.get("VIAM_API_KEY"), os.environ.get("VIAM_API_KEY_ID")
    if not (key and key_id):
        raise SystemExit("set VIAM_API_KEY and VIAM_API_KEY_ID")
    c = load_contract(str(a.model))
    sess = ort.InferenceSession(str(a.model), providers=["CPUExecutionProvider"])
    robot = await RobotClient.at_address(a.address, RobotClient.Options.with_api_key(api_key=key, api_key_id=key_id))
    try:
        m = SimpleNamespace(arm=Arm.from_robot(robot, ARM), gripper=Gripper.from_robot(robot, GRIPPER),
                            world=Generic.from_robot(robot, WORLD), capture=Sensor.from_robot(robot, CAPTURE),
                            controller=GenericService.from_robot(robot, a.controller),
                            label=Arm.from_robot(robot, LABEL_ARM))
        await run(m, sess, c, a)
    finally:
        await robot.close()


if __name__ == "__main__":
    asyncio.run(main())
