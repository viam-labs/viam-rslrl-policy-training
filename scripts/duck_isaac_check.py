# scripts/duck_isaac_check.py
"""MicroDuck in Isaac Sim, step 1 check (spec Part 5): the same script in plain MuJoCo (duck.xml's own
position actuators, no BAM, a floor plane, 5 ms) and on the microduck-isaac machine, then a table.

    uv run python -m scripts.duck_isaac_check mujoco dist/duck-sim <out.json>            (both cases)
    uv run python -m scripts.duck_isaac_check ours pinned <cell.json> <out_dir>          (duck has fixed_base_link)
    uv run python -m scripts.duck_isaac_check ours free <cell.json> <out_dir>            (the normal config)
    uv run python -m scripts.duck_isaac_check report <mujoco.json> <out_dir> <report.md>

The duck can't stand without a policy (it tips in about a second), so:
- pinned (trunk fixed at STAND's pose): spawn, then 3 s sag, then head_pitch to STAND + 0.2 rad with the
  other 13 at STAND, 1 s: masses, gains, units;
- free: spawn, then the trunk's height, tilt and lean over the first 0.5 s: foot contact and mass layout.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path

import numpy as np

from duck_train.robot import DEFAULT_POSE, JOINTS

DT, SETTLE_S, DRIVE_S, FALL_S, HEAD_STEP = 0.005, 3.0, 1.0, 0.5, 0.2
# Isaac's reset auto-plays: the first joint read lands ~0.05 s in, after some sag and the landing
SPAWN_TOL = 0.03
FALL_TIMES = (0.1, 0.2, 0.3)
MAX_T, MAX_GAP = 0.35, 0.08  # samples up to MAX_T must be at most MAX_GAP apart (interpolating 0.08 s of the tip errs ~0.1°)
HEAD = JOINTS.index("head_pitch")
CELL_SCRIPTS = "/Users/nick.hehr/.claude/plugins/cache/viam-mujoco-sim/mujoco-sim/0.1.6/skills/mujoco-sim-cell/scripts"


def tilt_lean(w, x, y, z) -> tuple[float, float]:
    """(tilt in degrees, x component of the body's z axis in the world) from a unit quaternion."""
    zz = 1 - 2 * (x * x + y * y)
    return math.degrees(math.acos(max(-1.0, min(1.0, zz)))), 2 * (x * z + w * y)


def _model(duck_sim: Path, pinned: bool):
    import mujoco

    spec = mujoco.MjSpec.from_file(str(Path(duck_sim) / "duck.xml"))
    # duck.xml has no floor; the same plane as scripts/duck_reference.py (mujoco-sim and Isaac add their own)
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
    key = spec.keys[0]
    qpos = [float(v) for v in key.qpos]
    if key.name != "STAND" or qpos[:7] != [0, 0, 0.12, 1, 0, 0, 0]:
        raise SystemExit("duck.xml's first key must be STAND with the trunk at (0, 0, 0.12), upright")
    if pinned:  # the trunk body stays at its pose in the MJCF, (0, 0, 0.12) upright: STAND's trunk pose
        spec.delete(key)
        spec.delete(next(j for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_FREE))
    m = spec.compile()
    m.opt.timestep = DT
    return m, qpos


def run_mujoco(duck_sim: Path) -> dict:
    import mujoco

    out = {}
    for case in ("pinned", "free"):
        m, key_qpos = _model(duck_sim, case == "pinned")
        d = mujoco.MjData(m)
        d.qpos[:] = key_qpos[7:] if case == "pinned" else key_qpos
        adr = [m.jnt_qposadr[m.joint(n).id] for n in JOINTS]
        stand = [float(v) for v in d.qpos[adr]]
        for n, v in zip(JOINTS, stand):
            d.ctrl[m.actuator(n).id] = v
        mujoco.mj_forward(m, d)
        r = {"stand": stand, "spawn": list(stand)}
        if case == "pinned":
            for _ in range(round(SETTLE_S / DT)):
                mujoco.mj_step(m, d)
            r["q"] = [float(v) for v in d.qpos[adr]]
            r["head_target"] = stand[HEAD] + HEAD_STEP
            d.ctrl[m.actuator("head_pitch").id] = r["head_target"]
            for _ in range(round(DRIVE_S / DT)):
                mujoco.mj_step(m, d)
            r["head_after"], r["move_error"] = float(d.qpos[adr[HEAD]]), None
        else:
            samples = []
            for _ in range(round(FALL_S / DT) + 1):
                samples.append([float(d.time), float(d.qpos[2]), *tilt_lean(*d.qpos[3:7])])
                mujoco.mj_step(m, d)
            r["samples"], r["image"] = samples, None
        out[case] = r
    return out


def _at(samples, t):
    s = np.array(samples)
    return [float(np.interp(t, s[:, 0], s[:, i])) for i in (1, 2, 3)]


def report(ref: dict, pinned: dict, free: dict) -> tuple[list[tuple[str, str, bool]], bool]:
    """Rows of (check, detail, passed) per spec Part 5; ref is run_mujoco's result."""
    stand = ref["pinned"]["stand"]
    spawn = max(abs(a - b) for run in (pinned, free) for a, b in zip(run["spawn"], stand, strict=True))
    sag = [abs(a - b) for a, b in zip(pinned["q"], ref["pinned"]["q"], strict=True)]
    worst = max(range(14), key=lambda i: sag[i])
    head = abs(pinned["head_after"] - ref["pinned"]["head_after"])
    fall_ok, fall = True, []
    samples, ref_samples = sorted(free["samples"]), sorted(ref["free"]["samples"])  # polling can deliver out of order
    first, last = samples[0][0], samples[-1][0]
    gap = max((b[0] - a[0] for a, b in zip(samples, samples[1:]) if a[0] < MAX_T), default=0.0)
    if first > min(FALL_TIMES) or last < max(FALL_TIMES):
        fall_ok, fall = False, [f"samples cover {first:.2f}-{last:.2f} s, not {min(FALL_TIMES)}-{max(FALL_TIMES)} s"]
    elif gap > MAX_GAP + 1e-9:
        fall_ok, fall = False, [f"largest gap {gap:.2f} s before {MAX_T} s (≤ {MAX_GAP})"]
    else:
        for t in FALL_TIMES:
            (z, tilt, lean), (rz, rtilt, rlean) = _at(samples, t), _at(ref_samples, t)
            ok = abs(z - rz) <= 0.003 and abs(tilt - rtilt) <= 2.0 and (t < max(FALL_TIMES) or abs(lean - rlean) <= 0.035)
            fall_ok &= ok
            fall.append(f"{t:.1f} s: z {z:.4f}/{rz:.4f}, tilt {tilt:.1f}/{rtilt:.1f}°, lean {lean:+.3f}/{rlean:+.3f}")
    rows = [
        ("spawn", f"max |q - STAND| {spawn:.4f} rad, pinned and free (≤ {SPAWN_TOL})", spawn <= SPAWN_TOL),
        ("sag", f"worst {JOINTS[worst]}: {sag[worst]:.4f} rad from MuJoCo after 3 s (≤ 0.01)", max(sag) <= 0.01),
        ("drive", f"head_pitch {pinned['head_after']:.4f} vs MuJoCo {ref['pinned']['head_after']:.4f} rad (≤ 0.02 apart)"
                  + (f"; move raised: {pinned['move_error']}" if pinned["move_error"] else ""), head <= 0.02),
        ("fall", "ours/MuJoCo " + "; ".join(fall) + " (≤ 3 mm, ≤ 2°, lean ≤ 0.035 at 0.3 s)", fall_ok),
        ("look", str(free["image"]), bool(free["image"])),
    ]
    return rows, all(r[2] for r in rows)


async def run_ours(case: str, cell_json: str, out_dir: Path) -> dict:
    import sys

    sys.path.insert(0, CELL_SCRIPTS)
    import cell
    from viam.components.arm import Arm, JointPositions
    from viam.components.camera import Camera
    from viam.components.generic import Generic
    from viam.components.movement_sensor import MovementSensor

    async with cell.connect(cell_json) as robot:
        world, duck = Generic.from_robot(robot, "sim-world"), Arm.from_robot(robot, "duck")
        trunk, cam = MovementSensor.from_robot(robot, "trunk"), Camera.from_robot(robot, "overview")

        async def joints_rad():
            return [math.radians(v) for v in (await duck.get_joint_positions()).values]

        async def sim_time():
            return float((await world.do_command({"command": "status"}))["sim_time"])

        async def wait_sim(seconds):
            t0 = await sim_time()
            while await sim_time() - t0 < seconds:
                await asyncio.sleep(0.05)

        async def trunk_sample():
            r = await trunk.get_readings()  # orientation (o_x, o_y, o_z) is the trunk's z axis in the world
            o = r["orientation"]
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(o["o_z"])))))
            return [float(r["sim_time_s"]), float(r["sim_position_m"]["z"]), tilt, float(o["o_x"])]

        await world.do_command({"command": "reset"})
        await world.do_command({"command": "pause"})  # reset leaves the timeline playing
        spawn = await joints_rad()
        result = {"stand": list(DEFAULT_POSE), "spawn": spawn}
        if case == "pinned":
            await world.do_command({"command": "play"})
            await wait_sim(SETTLE_S)
            result["q"] = await joints_rad()
            target = list(DEFAULT_POSE)
            target[HEAD] += HEAD_STEP  # STAND targets for the other 13, not their sagged positions
            result["head_target"], result["move_error"] = target[HEAD], None
            try:
                await duck.move_to_joint_positions(JointPositions(values=[math.degrees(v) for v in target]))
            except Exception as e:  # a leg outside path_tolerance_delta_deg: record it, still measure
                result["move_error"] = str(e)
            await wait_sim(DRIVE_S)
            result["head_after"] = (await joints_rad())[HEAD]
        else:
            # t is sim time since the reset, which zeroes it: the timeline played for a round trip before
            # the pause, so the paused sample is kept as samples[0] and shows how far it got
            samples = [await trunk_sample()]
            await world.do_command({"command": "play"})
            while samples[-1][0] < FALL_S:
                samples.append(await trunk_sample())
            result["samples"] = samples
            images, _ = await cam.get_images()
            image = out_dir / "overview.jpg"
            image.write_bytes(images[0].data)
            result["image"] = str(image)
        await world.do_command({"command": "pause"})
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("mujoco")
    p.add_argument("duck_sim", type=Path)
    p.add_argument("out", type=Path)
    p = sub.add_parser("ours")
    p.add_argument("case", choices=("pinned", "free"))
    p.add_argument("cell_json")
    p.add_argument("out_dir", type=Path)
    p = sub.add_parser("report")
    p.add_argument("ref", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("out", type=Path)
    a = ap.parse_args()
    if a.mode == "mujoco":
        a.out.write_text(json.dumps(run_mujoco(a.duck_sim), indent=1))
    elif a.mode == "ours":
        a.out_dir.mkdir(parents=True, exist_ok=True)
        result = asyncio.run(run_ours(a.case, a.cell_json, a.out_dir))
        (a.out_dir / f"{a.case}.json").write_text(json.dumps(result, indent=1))
    else:
        load = lambda f: json.loads(f.read_text())  # noqa: E731
        rows, passed = report(load(a.ref), load(a.out_dir / "pinned.json"), load(a.out_dir / "free.json"))
        lines = ["| Check | Result | Pass |", "|---|---|---|",
                 *[f"| {c} | {d} | {'pass' if ok else 'FAIL'} |" for c, d, ok in rows]]
        a.out.write_text(f"**{'PASS' if passed else 'FAIL'}**\n\n" + "\n".join(lines) + "\n")
        print(a.out.read_text())


if __name__ == "__main__":
    main()
