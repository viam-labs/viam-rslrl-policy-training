import mujoco
import numpy as np

from mug_push.mug import MUG_BODY, add_mug
from mug_push.rig import load_rig


def _world_with_mug(free=True):
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.01])
    add_mug(spec, spec.worldbody, load_rig().mug, pos=(0, 0, 0.001), free=free)
    return spec.compile()


def test_mass_matches_rig():
    m = _world_with_mug()
    np.testing.assert_allclose(m.body(MUG_BODY).mass, load_rig().mug.mass, rtol=1e-6)


def test_rests_upright_on_the_table():
    m = _world_with_mug()
    d = mujoco.MjData(m)
    for _ in range(int(1.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    z_axis = d.body(MUG_BODY).xmat.reshape(3, 3)[:, 2]
    assert z_axis[2] > np.cos(np.deg2rad(1.0))
    assert abs(d.body(MUG_BODY).xpos[2]) < 0.002


def test_inside_is_open_for_a_finger():
    """A 15 mm probe fits inside the rim: the hook grasp needs the opening."""
    rig = load_rig().mug
    inner = rig.outer_diameter / 2 - rig.wall
    assert inner > 0.015 + 0.01


def test_all_geoms_have_priority():
    m = _world_with_mug()
    bid = m.body(MUG_BODY).id
    geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == bid]
    assert len(geoms) > 3 and all(m.geom_priority[g] == 1 for g in geoms)
