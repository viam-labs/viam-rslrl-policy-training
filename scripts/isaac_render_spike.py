"""Spike 0: can the Isaac sandbox replay recorded states and render them at 20 Hz?

VIAM_API_KEY_ID=... VIAM_API_KEY=... uv run python scripts/isaac_render_spike.py --address <machine address>

Replays a 10 s synthetic trajectory (arm base joint sine, cup moving on a circle) and reports:
- render: wall-clock frames/s of get_images on both cameras (an upper bound: get_images can
  return a stale frame), and the world's own perf.render_hz from `status`;
- lag: arm joint error (deg) between the commanded target and get_joint_positions, per frame;
- prop: cup position error (mm) between set_prop_pose and get_prop_pose, per frame.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
import time

from viam.components.arm import Arm
from viam.components.camera import Camera
from viam.components.generic import Generic
from viam.robot.client import RobotClient


def state(home: list[float], k: int) -> tuple[list[float], list[float]]:
    """Frame k of the synthetic trajectory: arm joints (deg), cup position (m)."""
    t = k / 20
    target = [h + (10.0 * math.sin(2 * math.pi * 0.25 * t) if j == 0 else 0.0) for j, h in enumerate(home)]
    return target, [0.45 + 0.05 * math.cos(t), 0.05 * math.sin(t), 0.05]


async def combined(arm, world, cams, home, n, with_images) -> None:
    """One gathered set per frame; every 10th frame read back state and say which frame it matches."""
    frame_s, checks = [], []
    t_start = time.perf_counter()
    for k in range(n):
        target, cup = state(home, k)
        # World first: its do_command runs sim.set_prop_pose without to_thread, and arm-then-world
        # measured two ticks (~100 ms) where world-then-arm measured one (~50 ms).
        calls = [world.do_command({"command": "set_prop_pose", "prop": "cup", "position": cup,
                                   "orientation_wxyz": [1, 0, 0, 0]}),
                 arm.do_command({"command": "set_joint_targets_radians", "values": [math.radians(v) for v in target]})]
        if with_images:
            calls += [c.get_images() for c in cams]
        t0 = time.perf_counter()
        await asyncio.gather(*calls)
        frame_s.append(time.perf_counter() - t0)
        if k % 10 == 9:
            joints, pose, *_ = await asyncio.gather(
                arm.get_joint_positions(), world.do_command({"command": "get_prop_pose", "prop": "cup"}),
                *(c.get_images() for c in cams))
            q0 = float(joints.values[0])
            xy = pose["pose"]["position"][:2]
            prev_target, prev_cup = state(home, k - 1)
            checks.append({
                "frame": k,
                "joint0_err_deg_this": abs(q0 - target[0]), "joint0_err_deg_prev": abs(q0 - prev_target[0]),
                "cup_xy_err_mm_this": 1000 * math.dist(xy, cup[:2]),
                "cup_xy_err_mm_prev": 1000 * math.dist(xy, prev_cup[:2]),
            })
    wall_s = time.perf_counter() - t_start
    status = await world.do_command({"command": "status"})
    print(json.dumps({
        "mode": "combined+images" if with_images else "combined",
        "frames": n,
        "wall_s": wall_s,
        "states_per_s": n / sum(frame_s),
        "frame_s_median": statistics.median(frame_s),
        "frame_s_p95": sorted(frame_s)[int(0.95 * n)],
        "joint0_matches_this_frame": sum(c["joint0_err_deg_this"] < c["joint0_err_deg_prev"] for c in checks),
        "cup_matches_this_frame": sum(c["cup_xy_err_mm_this"] < c["cup_xy_err_mm_prev"] for c in checks),
        "checks": checks,
        "perf": status.get("perf"),
    }, indent=2, default=str))


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--address", required=True)
    p.add_argument("--api-key-id", default=os.environ.get("VIAM_API_KEY_ID"))
    p.add_argument("--api-key", default=os.environ.get("VIAM_API_KEY"))
    p.add_argument("--world", default="world")
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--combined", action="store_true",
                   help="gather the arm and prop sets per frame; verify state every 10th frame")
    p.add_argument("--with-images", action="store_true",
                   help="with --combined: also gather both cameras' get_images into every frame")
    a = p.parse_args()
    if not (a.api_key and a.api_key_id):
        p.error("set VIAM_API_KEY / VIAM_API_KEY_ID or pass --api-key / --api-key-id")
    opts = RobotClient.Options.with_api_key(api_key=a.api_key, api_key_id=a.api_key_id)
    robot = await RobotClient.at_address(a.address, opts)
    try:
        arm = Arm.from_robot(robot, "arm")
        world = Generic.from_robot(robot, a.world)
        cams = [Camera.from_robot(robot, n) for n in ("overhead-camera", "wrist-camera")]
        home = [float(v) for v in (await arm.get_joint_positions()).values]  # degrees
        n = int(a.seconds * 20)
        if a.combined:
            return await combined(arm, world, cams, home, n, a.with_images)
        lag, prop, frame_s, render_hz = [], [], [], []
        t_start = time.perf_counter()
        for k in range(n):
            target, cup = state(home, k)
            t0 = time.perf_counter()
            await arm.do_command({"command": "set_joint_targets_radians", "values": [math.radians(v) for v in target]})
            await world.do_command({"command": "set_prop_pose", "prop": "cup", "position": cup,
                                    "orientation_wxyz": [1, 0, 0, 0]})
            await asyncio.gather(*(c.get_images() for c in cams))
            frame_s.append(time.perf_counter() - t0)
            measured = [float(v) for v in (await arm.get_joint_positions()).values]
            lag.append(max(abs(m - c) for m, c in zip(measured, target)))
            got = (await world.do_command({"command": "get_prop_pose", "prop": "cup"}))["pose"]["position"]
            prop.append(1000 * math.dist(got, cup))
            if k % 20 == 19:  # perf is a rolling 2 s window; sample it once a second
                perf = (await world.do_command({"command": "status"})).get("perf") or {}
                if perf.get("render_hz") is not None:
                    render_hz.append(float(perf["render_hz"]))
        wall_s = time.perf_counter() - t_start
        status = await world.do_command({"command": "status"})
        print(json.dumps({
            "frames": n,
            "wall_s": wall_s,
            "frame_s_median": statistics.median(frame_s),
            "frame_s_p95": sorted(frame_s)[int(0.95 * n)],
            "fps": 1 / statistics.median(frame_s),
            "render_hz_median": statistics.median(render_hz) if render_hz else None,
            "render_hz_min": min(render_hz) if render_hz else None,
            "arm_lag_deg_median": statistics.median(lag),
            "arm_lag_deg_max": max(lag),
            "prop_err_mm_median": statistics.median(prop),
            "prop_err_mm_max": max(prop),
            "perf": status.get("perf"),
            "settings": status.get("settings"),
        }, indent=2, default=str))
    finally:
        await robot.close()


if __name__ == "__main__":
    asyncio.run(main())
