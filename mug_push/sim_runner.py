"""Drive the PPO teacher's ONNX closed-loop on the mujoco-sim mug cell at the policy rate (20 Hz).

    VIAM_API_KEY=... VIAM_API_KEY_ID=... uv run python -m mug_push.sim_runner --model policy.onnx \\
        --address <machine>.viam.cloud [--episodes 50] [--seed 0] [--out runs/teacher] [--capture] [--dart 0.3]

Per episode: reset the world, place the mug (start region, any yaw), home the arm, optionally start capture
control, run the teacher until the mug sits on its square for 1 s (or 30 s pass), stop capture. Writes one JSONL
row per episode to <out>/episodes.jsonl and the mug's pose per step to <out>/poses/<run>-<k>.json (wall-clock
time, to align with the captured frames).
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

from .cell import LABEL_ARM, MUG_PROP
from .rig import load_rig
from .teacher import (jaw_to_pct, label_degrees, load_contract, mug_on_target, observation, pct_to_jaw, targets,
                      tilt_cos)

ARM, GRIPPER, WORLD, CAPTURE = "follower-arm", "follower-gripper", "world", "capture-control"
HOME_WAIT_S, HOLD_S, EPISODE_S, MAX_TILT_DEG = 1.5, 1.0, 30.0, 30.0
MAX_CONSECUTIVE_OVERRUNS = 3
DART_BURST_P = 0.05  # chance per step a noise burst starts (bursts last 3-6 steps)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help="the teacher's policy.onnx")
    p.add_argument("--address", required=True)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("runs/teacher"))
    p.add_argument("--run", default=time.strftime("%Y%m%d-%H%M%S"), help="names episodes and capture tags")
    p.add_argument("--capture", action="store_true", help="start/stop capture-control around each episode")
    p.add_argument("--dart", type=float, default=0.0, help="share of episodes with DART noise bursts")
    p.add_argument("--dart_sigma", type=float, default=0.05, help="DART noise std on the arm targets (rad)")
    p.add_argument("--fixed_jaw", action="store_true",
                   help="hold the gripper at its home opening (does the teacher need the jaw?)")
    p.add_argument("--post_hold_s", type=float, default=0.0,
                   help="after success, hold the arm still and keep capturing this long (the student learns to stop)")
    p.add_argument("--label_arm", action="store_true",
                   help=f"write the teacher's clean (pre-DART) arm targets to {LABEL_ARM} each step")
    return p.parse_args(argv)


def sample_start(rig, rng: np.random.Generator) -> tuple[list[float], float]:
    """The mug's start xy (anywhere in the rig's start region) and yaw (any)."""
    start = [float(rng.uniform(*rig.start_x)), float(rng.uniform(*rig.start_y))]
    return start, float(rng.uniform(-math.pi, math.pi))


async def send_label(label, t) -> None:
    """Write the arm targets t (radians, first 5) to the label arm, in degrees."""
    from viam.proto.component.arm import JointPositions

    await label.move_to_joint_positions(JointPositions(values=label_degrees(t)))


async def reset_episode(m: SimpleNamespace, start: list[float], yaw: float, home_q, label=None) -> None:
    """Reset the world, place the mug, send the arm and jaw to home_q (5 joints + jaw, radians), and the label arm
    (if given) to home."""
    await m.world.do_command({"command": "reset"})
    await m.world.do_command({"command": "set_prop_pose", "prop": MUG_PROP, "position": [*start, 0.001],
                              "orientation_wxyz": [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]})
    await asyncio.gather(
        m.arm.do_command({"command": "set_joint_targets_radians", "values": list(map(float, home_q[:5]))}),
        *([send_label(label, home_q)] if label else []))
    await m.gripper.do_command({"set": jaw_to_pct(home_q[5])})
    await asyncio.sleep(HOME_WAIT_S)


def mug_fault(rig, pos, quat_wxyz) -> str | None:
    """"tipped", "out_of_workspace" or None."""
    if tilt_cos(quat_wxyz) < math.cos(math.radians(MAX_TILT_DEG)):
        return "tipped"
    if not (rig.workspace_x[0] <= pos[0] <= rig.workspace_x[1] and rig.workspace_y[0] <= pos[1] <= rig.workspace_y[1]):
        return "out_of_workspace"
    return None


STILL_M = 0.003  # success: the mug drifts less than this over the hold (G2: < 1 mm per 0.3 s poll; v7's task)
HOLD0 = (0, None)  # (consecutive still steps on target, mug xy when they began)


def episode_end(rig, pos, quat_wxyz, target, hold: tuple, hold_steps: int) -> tuple[tuple, str | None]:
    """The updated hold (steps on target without drifting STILL_M from where the hold began) and "success"
    (hold_steps reached), a fault, or None."""
    n, anchor = hold
    xy = tuple(pos[:2])
    if not mug_on_target(pos, target, rig.squares.size):
        hold = HOLD0
    elif n and math.dist(xy, anchor) < STILL_M:
        hold = (n + 1, anchor)
    else:
        hold = (1, xy)
    return hold, "success" if hold[0] >= hold_steps else mug_fault(rig, pos, quat_wxyz)


async def read_state(m: SimpleNamespace):
    """q (5 joints + jaw, radians), the mug's position and orientation (wxyz)."""
    jp, grip, pose = await asyncio.gather(
        m.arm.get_joint_positions(), m.gripper.do_command({"get": True}),
        m.world.do_command({"command": "get_prop_pose", "prop": MUG_PROP}))
    return np.r_[np.radians(jp.values), pct_to_jaw(grip["position"])], pose["pose"]["position"], pose["pose"]["orientation_wxyz"]


def teacher_step(sess, c, q, q_prev, pos, quat, target, last):
    """One inference: the raw action (the next step's last_action) and the joint targets (radians)."""
    obs = observation(c, q, q_prev, pos, quat, target, last)
    last = np.asarray(sess.run(None, {sess.get_inputs()[0].name: obs[None]})[0][0], dtype=float)
    return last, targets(c, q, last)


async def run_episode(m: SimpleNamespace, sess, c, rig, a: argparse.Namespace, k: int) -> dict:
    """m: arm, gripper, world, capture (sensor or None). sess: an onnxruntime-like session."""
    rng = np.random.default_rng(a.seed + k)
    color = ("blue", "pink")[k % 2]
    instruction = f"push the mug to the {color} square"
    target = rig.squares.blue_xy if color == "blue" else rig.squares.pink_xy
    start, yaw = sample_start(rig, rng)
    dart = bool(rng.random() < a.dart)

    label = m.label if a.label_arm else None
    await reset_episode(m, start, yaw, c.default, label)
    if m.capture:
        await m.capture.do_command({"start_capture": True, "frequency_hz": round(1 / c.dt), "tags": [
            f"cmd:{instruction}", f"episode:{a.run}-{k}", f"teacher:{a.run}"]})

    hold_steps, max_steps = round(HOLD_S / c.dt), round(EPISODE_S / c.dt)
    q_prev, last = None, np.zeros(len(c.joint_names))
    poses, hold, overruns, streak, burst, outcome, step = [], HOLD0, 0, 0, 0, "timeout", 0
    next_t = time.monotonic()
    try:
        for step in range(max_steps):
            q, pos, quat = await read_state(m)
            q_prev = q if q_prev is None else q_prev
            poses.append({"t": time.time(), "position": list(pos), "orientation_wxyz": list(quat)})

            hold, end = episode_end(rig, pos, quat, target, hold, hold_steps)
            if end == "success":
                outcome = "success"
                if a.post_hold_s > 0:  # stop where it is; the capture keeps recording the stillness
                    await asyncio.gather(
                        m.arm.do_command({"command": "set_joint_targets_radians", "values": q[:5].tolist()}),
                        *([send_label(label, q)] if label else []))
                    await asyncio.sleep(a.post_hold_s)
                break
            if end:
                outcome = end
                break

            last, t = teacher_step(sess, c, q, q_prev, pos, quat, target, last)
            clean = t.copy()  # the label: DART noise only perturbs the follower
            if dart:
                if burst == 0 and rng.random() < DART_BURST_P:
                    burst = int(rng.integers(3, 7))
                if burst:
                    t[:5] += rng.normal(0, a.dart_sigma, 5)
                    burst -= 1
            await asyncio.gather(
                m.arm.do_command({"command": "set_joint_targets_radians", "values": t[:5].tolist()}),
                *([send_label(label, clean)] if label else []),
                *([] if a.fixed_jaw else [m.gripper.do_command({"set": float(np.clip(jaw_to_pct(t[5]), 0, 100))})]))
            q_prev = q

            next_t += c.dt
            late = time.monotonic() - next_t
            if late > 0:
                overruns, streak, next_t = overruns + 1, streak + 1, time.monotonic()  # resync to now
                if streak > MAX_CONSECUTIVE_OVERRUNS:
                    outcome = "overrun"  # off-tempo data: dropped from the dataset
                    break
            else:
                streak = 0
                await asyncio.sleep(-late)
    finally:
        if m.capture:
            await m.capture.do_command({"stop_capture": True})

    (a.out / "poses").mkdir(parents=True, exist_ok=True)
    (a.out / "poses" / f"{a.run}-{k}.json").write_text(json.dumps(poses))
    row = {"episode": f"{a.run}-{k}", "seed": a.seed + k, "instruction": instruction, "start_xy": start,
           "start_yaw": yaw, "outcome": outcome, "steps": step + 1, "overruns": overruns, "dart": dart}
    with open(a.out / "episodes.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    return row


async def run(m: SimpleNamespace, sess, c, a: argparse.Namespace) -> list[dict]:
    rig, rows = load_rig(), []
    for k in range(a.episodes):
        rows.append(await run_episode(m, sess, c, rig, a, k))
        print(json.dumps(rows[-1]), flush=True)
    wins = sum(r["outcome"] == "success" for r in rows)
    print(f"success {wins}/{len(rows)} ({wins / max(len(rows), 1):.0%}), overruns {sum(r['overruns'] for r in rows)}")
    return rows


async def main(argv=None) -> None:
    import onnxruntime as ort
    from viam.components.arm import Arm
    from viam.components.generic import Generic
    from viam.components.gripper import Gripper
    from viam.components.sensor import Sensor
    from viam.robot.client import RobotClient

    a = parse_args(argv)
    key, key_id = os.environ.get("VIAM_API_KEY"), os.environ.get("VIAM_API_KEY_ID")
    if not (key and key_id):
        raise SystemExit("set VIAM_API_KEY and VIAM_API_KEY_ID")
    c = load_contract(str(a.model))
    sess = ort.InferenceSession(str(a.model), providers=["CPUExecutionProvider"])
    robot = await RobotClient.at_address(a.address, RobotClient.Options.with_api_key(api_key=key, api_key_id=key_id))
    try:
        m = SimpleNamespace(arm=Arm.from_robot(robot, ARM), gripper=Gripper.from_robot(robot, GRIPPER),
                            world=Generic.from_robot(robot, WORLD),
                            capture=Sensor.from_robot(robot, CAPTURE) if a.capture else None,
                            label=Arm.from_robot(robot, LABEL_ARM) if a.label_arm else None)
        await run(m, sess, c, a)
    finally:
        await robot.close()


if __name__ == "__main__":
    asyncio.run(main())
