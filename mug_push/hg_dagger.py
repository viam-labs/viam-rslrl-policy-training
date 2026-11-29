"""HG-DAgger: the SmolVLA student (vla:controller) drives until it goes wrong, then the PPO teacher takes over and
finishes the episode; only the teacher's segment is captured.

    VIAM_API_KEY=... VIAM_API_KEY_ID=... uv run python -m mug_push.hg_dagger --model policy.onnx \\
        --address <machine>.viam.cloud --seeds 22000-22199 --out runs/hg1 --run hg1 [--post_hold_s 1.5]

Why not plain DAgger (dagger.py): there the teacher labels states it never acts in, so a training chunk (25-50
actions the student plays open-loop) is 25 separate teacher reactions along the student's path, not one executed
plan. Here the teacher's actions run, so every chunk in the data is a real recovery from a state the student reached.

Per seed: reset as the gate does and start the controller. At 20 Hz read the follower and the mug and run the
teacher alongside (keeping its last action and previous joints current). Take over when the student has driven at
least --min_student_s and the mug is off target and has closed less than --stall_m on it over --stall_s (v5's early
stop), when the mug tilts past --tilt_deg (before it tips at 30), or at --takeover_by_s. On takeover: stop the
controller, start capture (tags cmd:, episode:<run>-<seed>, hgdagger:<run>) and drive the arm and jaw with the
teacher, writing its arm targets to teacher-arm, until success (then hold still for --post_hold_s while capture
continues), a fault, or --max_s. One takeover per episode: handing back would trip the controller's start check.
One JSONL row per seed: outcome, driver (who was driving at the end), takeover_reason, takeover_step.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .cell import LABEL_ARM
from .dagger import parse_seeds
from .gate import episode_start
from .rig import load_rig
from .sim_runner import (ARM, CAPTURE, GRIPPER, HOLD_S, WORLD, HOLD0, episode_end, read_state, reset_episode,
                         send_label, teacher_step)
from .teacher import jaw_to_pct, tilt_cos

STEP_S = 0.05  # the teacher's and the capture's 20 Hz; tests set 0 to skip pacing


def takeover_reason(a: argparse.Namespace, step_s: float, steps: int, tilt_c: float, recent: deque,
                    on_target: bool) -> str | None:
    """Why the teacher should take over now, or None. recent: the mug's distance to target over the last --stall_s."""
    if tilt_c < math.cos(math.radians(a.tilt_deg)):
        return "tilt"
    if steps * step_s >= a.takeover_by_s:
        return "time"
    if steps * step_s < a.min_student_s or on_target or len(recent) < recent.maxlen:
        return None
    return "stall" if recent[0] - recent[-1] < a.stall_m else None


async def run_episode(m: SimpleNamespace, sess, c, rig, a: argparse.Namespace, seed: int) -> dict:
    """m: arm, gripper, world, capture, controller, label (teacher-arm)."""
    start, yaw, instruction = episode_start(rig, seed)
    target = rig.squares.blue_xy if "blue" in instruction else rig.squares.pink_xy
    await reset_episode(m, start, yaw, [*np.radians(rig.home_deg), 0.0], m.label)
    hold_steps, max_steps = round(HOLD_S / c.dt), round(a.max_s / c.dt)
    recent = deque(maxlen=max(2, round(a.stall_s / c.dt)))
    q_prev, last = None, np.zeros(len(c.joint_names))
    outcome, driver, reason, takeover_step, hold, step, error = "timeout", "student", None, None, HOLD0, 0, ""
    await m.controller.do_command({"command": "start", "task": instruction})
    try:
        next_t = time.monotonic()
        for step in range(max_steps):
            if driver == "student":
                status = await m.controller.do_command({"command": "status"})
                if status.get("state") == "error":
                    outcome, error = "controller_error", str(status.get("last_error"))
                    break
            q, pos, quat = await read_state(m)
            q_prev = q if q_prev is None else q_prev
            hold, end = episode_end(rig, pos, quat, target, hold, hold_steps)
            if end:
                outcome = end
                if end == "success" and driver == "teacher" and a.post_hold_s > 0:
                    await asyncio.gather(  # stop where it is; capture records the stillness
                        m.arm.do_command({"command": "set_joint_targets_radians", "values": q[:5].tolist()}),
                        send_label(m.label, q))
                    await asyncio.sleep(a.post_hold_s)
                break
            last, t = teacher_step(sess, c, q, q_prev, pos, quat, target, last)  # alongside, so a takeover is warm
            q_prev = q
            if driver == "student":
                recent.append(math.dist(pos[:2], target))
                reason = takeover_reason(a, c.dt, step, tilt_c=tilt_cos(quat), recent=recent, on_target=hold[0] > 0)
                if reason:
                    driver, takeover_step = "teacher", step
                    await m.controller.do_command({"command": "stop"})
                    await m.capture.do_command({"start_capture": True, "frequency_hz": round(1 / c.dt), "tags": [
                        f"cmd:{instruction}", f"episode:{a.run}-{seed}", f"hgdagger:{a.run}"]})
            if driver == "teacher":
                await asyncio.gather(
                    m.arm.do_command({"command": "set_joint_targets_radians", "values": t[:5].tolist()}),
                    m.gripper.do_command({"set": float(np.clip(jaw_to_pct(t[5]), 0, 100))}),
                    send_label(m.label, t))
            next_t += STEP_S
            late = time.monotonic() - next_t
            if late > 0:
                next_t = time.monotonic()
            else:
                await asyncio.sleep(-late)
    finally:
        if driver == "student":
            await m.controller.do_command({"command": "stop"})
        else:
            await m.capture.do_command({"stop_capture": True})
    row = {"episode": f"{a.run}-{seed}", "seed": seed, "instruction": instruction, "start_xy": start, "start_yaw": yaw,
           "outcome": outcome, "driver": driver, "takeover_reason": reason, "takeover_step": takeover_step,
           "steps": step + 1}
    return row | ({"error": error} if error else {})


async def run(m: SimpleNamespace, sess, c, a: argparse.Namespace) -> list[dict]:
    rig, rows = load_rig(), []
    a.out.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        rows.append(await run_episode(m, sess, c, rig, a, seed))
        with open(a.out / "episodes.jsonl", "a") as f:
            f.write(json.dumps(rows[-1]) + "\n")
        print(json.dumps(rows[-1]), flush=True)
    takeovers = [r for r in rows if r["driver"] == "teacher"]
    print(f"student alone {sum(r['outcome'] == 'success' and r['driver'] == 'student' for r in rows)}/{len(rows)}, "
          f"takeovers {len(takeovers)} (teacher finished {sum(r['outcome'] == 'success' for r in takeovers)})",
          flush=True)
    return rows


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help="the teacher's policy.onnx")
    p.add_argument("--address", required=True)
    p.add_argument("--seeds", type=parse_seeds, required=True, help="lo-hi, inclusive")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run", required=True, help="names episodes and the hgdagger: tag")
    p.add_argument("--controller", default="vla-controller")
    p.add_argument("--post_hold_s", type=float, default=1.5, help="after the teacher's success, keep capturing this long")
    p.add_argument("--stall_s", type=float, default=1.5, help="window for the progress check")
    p.add_argument("--stall_m", type=float, default=0.005, help="take over if the mug closed less than this in the window")
    p.add_argument("--min_student_s", type=float, default=2.0, help="no stall takeover before the student has had this long")
    p.add_argument("--tilt_deg", type=float, default=12.0, help="take over past this tilt (the mug tips at 30)")
    p.add_argument("--takeover_by_s", type=float, default=20.0, help="take over at this time at the latest")
    p.add_argument("--max_s", type=float, default=30.0, help="episode length")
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
