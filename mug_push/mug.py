"""A mug from primitives (MuJoCo Warp collides these much faster than meshes).

Frame: origin at the bottom center, z up, handle on +y. Wall = N_WALL boxes on a circle, base = a cylinder,
handle = a C of three capsules. Mass is the measured mass, spread by volume. Every geom has priority 1, so
the mug's friction is the one used against the table and the fingers (dr.geom_friction on the mug sets both).
"""

from __future__ import annotations

import math

import mujoco

from .rig import Mug

MUG_BODY = "mug"
N_WALL = 16


def add_mug(spec: mujoco.MjSpec, parent: mujoco.MjsBody, mug: Mug, pos=(0.0, 0.0, 0.0), free: bool = False,
            friction: float = 0.5, rgba=(0.9, 0.9, 0.9, 1)) -> mujoco.MjsBody:
    body = parent.add_body(name=MUG_BODY, pos=list(pos))
    if free:
        body.add_freejoint(name="mug_free")
    r_out, h, t = mug.outer_diameter / 2, mug.height, mug.wall
    r_mid = r_out - t / 2
    seg = 2 * r_mid * math.tan(math.pi / N_WALL) + 1e-3  # slight overlap closes the gaps
    geoms = []
    for i in range(N_WALL):
        a = 2 * math.pi * i / N_WALL
        geoms.append(body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX, size=[t / 2, seg / 2, (h - mug.base) / 2],
            pos=[r_mid * math.cos(a), r_mid * math.sin(a), mug.base + (h - mug.base) / 2],
            quat=[math.cos(a / 2), 0, 0, math.sin(a / 2)]))
    geoms.append(body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r_out, mug.base / 2],
                               pos=[0, 0, mug.base / 2]))
    # Handle: two horizontal capsules from the wall and a vertical one joining them.
    hr, hw, hh = mug.handle_thickness / 2, mug.handle_width, mug.handle_height
    zc, y_out = mug.base + (h - mug.base) / 2, r_out + hw - hr
    for z in (zc - hh / 2 + hr, zc + hh / 2 - hr):
        geoms.append(body.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[hr, 0, 0],
                                   fromto=[0, r_out - t, z, 0, y_out, z]))
    geoms.append(body.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[hr, 0, 0],
                               fromto=[0, y_out, zc - hh / 2 + hr, 0, y_out, zc + hh / 2 - hr]))
    for i, g in enumerate(geoms):
        g.name = f"mug_geom_{i}"
        g.priority = 1
        g.friction = [friction, 0.005, 0.0001]
        g.rgba = list(rgba)
    vols = [_volume(g) for g in geoms]
    for g, v in zip(geoms, vols):
        g.mass = mug.mass * v / sum(vols)
    return body


def _volume(g: mujoco.MjsGeom) -> float:
    s = g.size
    if g.type == mujoco.mjtGeom.mjGEOM_BOX:
        return 8 * s[0] * s[1] * s[2]
    if g.type == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return math.pi * s[0] ** 2 * 2 * s[1]
    length = math.dist(g.fromto[:3], g.fromto[3:])  # capsule
    return math.pi * s[0] ** 2 * length + 4 / 3 * math.pi * s[0] ** 3
