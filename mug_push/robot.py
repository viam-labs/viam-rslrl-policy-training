"""The SO-101 follower as an MjSpec, in the real follower's joint convention.

Upstream MJCF: assets/so101/so101_new_calib.xml (STS3215 servos: kp 998, kv 2.7, ±3.35 N·m). The joint map
(assets/so101/joint_map.json) gives q_real = sign * q_mjcf + offset per arm joint. A sign of -1 flips the
joint axis and its range; the offset becomes the joint's `ref`, so qpos reads the real follower's value
(radians). Every body is gravity-compensated, as viam-labs:mujoco-sim does.
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets" / "so101"
SO101_XML = ASSETS / "so101_new_calib.xml"
JOINT_MAP_JSON = ASSETS / "joint_map.json"
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
GRIPPER = "gripper"
TIP_SITE = "gripperframe"  # the fixed jaw's tip


def load_so101(joint_map: Path | None = JOINT_MAP_JSON) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(SO101_XML))
    # Rig positions are measured from under the shoulder-pan axis; put that axis at x = y = 0.
    spec.body("base").pos = [-0.0388353, 0, 0]
    for body in spec.bodies[1:]:  # skip world
        body.gravcomp = 1.0
    if joint_map is not None:
        _apply_joint_map(spec, json.loads(Path(joint_map).read_text())["joints"])
    return spec


def _apply_joint_map(spec: mujoco.MjSpec, joints: dict) -> None:
    acts = {a.target: a for a in spec.actuators}
    for name in ARM_JOINTS:
        sign, off = int(joints[name]["sign"]), float(np.deg2rad(joints[name]["offset_deg"]))
        j = spec.joint(name)
        if sign == -1:
            j.axis = [-v for v in j.axis]
        lo, hi = (j.range[0], j.range[1]) if sign == 1 else (-j.range[1], -j.range[0])
        j.range = [lo + off, hi + off]
        j.ref = off
        act = acts[name]
        clo, chi = (act.ctrlrange[0], act.ctrlrange[1]) if sign == 1 else (-act.ctrlrange[1], -act.ctrlrange[0])
        act.ctrlrange = [clo + off, chi + off]
