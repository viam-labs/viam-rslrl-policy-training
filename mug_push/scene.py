"""Plain-MuJoCo mug-push scene: SO-101 at the origin, table = ground plane (z = 0), squares, a free mug.

For CPU tests and scripts. The mjlab task builds the robot and mug as separate entities from the same
builders (mug_push.robot, mug_push.mug).
"""

from __future__ import annotations

import mujoco
import numpy as np

from .mug import MUG_BODY, add_mug
from .rig import Rig, load_rig
from .robot import ARM_JOINTS, load_so101

SQUARE_RGBA = {"blue": [0.1, 0.3, 0.9, 1.0], "pink": [0.95, 0.45, 0.7, 1.0]}


def build_scene(rig: Rig | None = None) -> mujoco.MjSpec:
    rig = rig or load_rig()
    spec = load_so101()
    spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.01],
                            rgba=[0.55, 0.4, 0.3, 1])
    half = rig.squares.size / 2
    for color, xy in (("blue", rig.squares.blue_xy), ("pink", rig.squares.pink_xy)):
        spec.worldbody.add_geom(name=f"square_{color}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                size=[half, half, 0.0005], pos=[xy[0], xy[1], 0.0005],
                                rgba=SQUARE_RGBA[color], contype=0, conaffinity=0)
    start = (sum(rig.start_x) / 2, sum(rig.start_y) / 2, 0.0005)
    add_mug(spec, spec.worldbody, rig.mug, pos=start, free=True)
    spec.worldbody.add_light(pos=[0.2, 0.0, 1.0], dir=[0, 0, -1])
    return spec


def set_home(m: mujoco.MjModel, d: mujoco.MjData, rig: Rig | None = None) -> None:
    rig = rig or load_rig()
    for name, v in zip(ARM_JOINTS, np.deg2rad(rig.home_deg)):
        d.qpos[m.joint(name).qposadr[0]] = v
        d.ctrl[m.actuator(name).id] = v
    mujoco.mj_forward(m, d)
