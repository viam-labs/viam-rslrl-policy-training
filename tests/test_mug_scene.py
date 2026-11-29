import mujoco
import numpy as np

from mug_push.mug import MUG_BODY
from mug_push.rig import load_rig
from mug_push.robot import ARM_JOINTS, TIP_SITE
from mug_push.scene import build_scene, set_home


def test_scene_compiles_with_squares_that_dont_collide():
    m = build_scene().compile()
    for name in ("square_blue", "square_pink"):
        g = m.geom(name)
        assert g.contype == 0 and g.conaffinity == 0


def test_mug_starts_in_region_and_settles():
    rig = load_rig()
    m = build_scene().compile()
    d = mujoco.MjData(m)
    set_home(m, d)
    for _ in range(int(1.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    x, y, z = d.body(MUG_BODY).xpos
    assert rig.start_x[0] <= x <= rig.start_x[1] and rig.start_y[0] <= y <= rig.start_y[1]
    assert abs(z) < 0.002


def test_home_tip_is_above_the_table():
    m = build_scene().compile()
    d = mujoco.MjData(m)
    set_home(m, d)
    assert d.site(TIP_SITE).xpos[2] > 0.02
    got = [np.rad2deg(d.qpos[m.joint(n).qposadr[0]]) for n in ARM_JOINTS]
    np.testing.assert_allclose(got, load_rig().home_deg, atol=1e-9)
