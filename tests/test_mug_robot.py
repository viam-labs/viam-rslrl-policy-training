import json

import mujoco
import numpy as np

from mug_push.rig import load_rig
from mug_push.robot import ARM_JOINTS, GRIPPER, JOINT_MAP_JSON, load_so101


def _fk(m, q):
    d = mujoco.MjData(m)
    for name, v in zip(ARM_JOINTS, q):
        d.qpos[m.joint(name).qposadr[0]] = v
    mujoco.mj_kinematics(m, d)
    return d.site("gripperframe").xpos.copy(), d.site("gripperframe").xmat.copy()


def test_names_and_actuators():
    m = load_so101().compile()
    assert tuple(m.actuator(i).name for i in range(m.nu)) == (*ARM_JOINTS, GRIPPER)


def test_joint_map_reproduces_upstream_fk(tmp_path):
    jm = {"measured": True, "joints": {
        "shoulder_pan": {"sign": -1, "offset_deg": 5.0},
        "shoulder_lift": {"sign": 1, "offset_deg": -90.0},
        "elbow_flex": {"sign": -1, "offset_deg": 90.0},
        "wrist_flex": {"sign": 1, "offset_deg": 0.0},
        "wrist_roll": {"sign": 1, "offset_deg": 3.0},
    }}
    f = tmp_path / "jm.json"
    f.write_text(json.dumps(jm))
    up = load_so101(joint_map=None).compile()
    mapped = load_so101(joint_map=f).compile()
    rng = np.random.default_rng(0)
    for _ in range(10):
        q = rng.uniform(-1.0, 1.0, 5)
        q_real = [j["sign"] * v + np.deg2rad(j["offset_deg"]) for j, v in zip(jm["joints"].values(), q)]
        for a, b in zip(_fk(up, q), _fk(mapped, q_real)):
            np.testing.assert_allclose(a, b, atol=1e-9)


def test_joint_map_maps_limits_and_ctrlrange(tmp_path):
    f = tmp_path / "jm.json"
    raw = json.loads(JOINT_MAP_JSON.read_text())
    raw["joints"]["shoulder_pan"] = {"sign": -1, "offset_deg": 10.0}
    f.write_text(json.dumps(raw))
    up, mapped = load_so101(joint_map=None).compile(), load_so101(joint_map=f).compile()
    lo, hi = up.joint("shoulder_pan").range
    off = np.deg2rad(10.0)
    np.testing.assert_allclose(mapped.joint("shoulder_pan").range, [-hi + off, -lo + off])
    np.testing.assert_allclose(mapped.actuator("shoulder_pan").ctrlrange, [-hi + off, -lo + off], atol=1e-5)


def test_arm_holds_home_under_gravity():
    m = load_so101().compile()
    d = mujoco.MjData(m)
    q = np.deg2rad(load_rig().home_deg)
    for name, v in zip(ARM_JOINTS, q):
        d.qpos[m.joint(name).qposadr[0]] = v
        d.ctrl[m.actuator(name).id] = v
    for _ in range(int(2.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    got = [d.qpos[m.joint(n).qposadr[0]] for n in ARM_JOINTS]
    np.testing.assert_allclose(got, q, atol=np.deg2rad(1.0))


def test_shoulder_pan_axis_is_the_origin():
    m = load_so101().compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    x, y, _ = d.joint("shoulder_pan").xanchor
    assert abs(x) < 1e-6 and abs(y) < 1e-6
