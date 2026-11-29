"""A plain-MuJoCo (C) replica of the cell runner: training arm + mug + floor, impratio 10, 180 deg/s ctrl slew,
the runner's observation/ONNX path and success rule, on the G1b starts from a jsonl. Usage: c_cell.py onnx jsonl [noslew]"""
import json, math, sys
import mujoco, numpy as np, onnxruntime as ort
from mug_push.mug import add_mug
from mug_push.rig import load_rig
from mug_push.robot import load_so101, ARM_JOINTS, GRIPPER
from mug_push.sim_runner import HOLD0, episode_end, HOLD_S, EPISODE_S
from mug_push.teacher import load_contract, observation, targets
onnx_path, jsonl = sys.argv[1], sys.argv[2]; slew = "noslew" not in sys.argv
C = load_contract(onnx_path); sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
rig = load_rig()
spec = load_so101()
spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
add_mug(spec, spec.worldbody, rig.mug, free=True)
m = spec.compile(); m.opt.timestep = 0.002; m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC; m.opt.impratio = 10
m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
d = mujoco.MjData(m)
joints = C.joint_names
qadr = [m.joint(n).qposadr[0] for n in joints]; act = [m.actuator(n).id for n in joints]
mq = m.joint("mug_free").qposadr[0]; mb = m.body("mug").id
STEP = math.radians(180) * m.opt.timestep
rows = [json.loads(l) for l in open(jsonl) if '"episode"' in l]
res = []
for r in rows:
    mujoco.mj_resetData(m, d)
    d.qpos[qadr] = C.default; d.ctrl[act] = C.default
    yaw = r["start_yaw"]
    d.qpos[mq:mq + 7] = [*r["start_xy"], 0.001, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    for _ in range(int(1.5 / m.opt.timestep)): mujoco.mj_step(m, d)  # HOME_WAIT_S
    target = rig.squares.blue_xy if "blue" in r["instruction"] else rig.squares.pink_xy
    q_prev, last, hold, out = None, np.zeros(len(joints)), HOLD0, "timeout"
    goal = d.ctrl[act].copy()
    for step in range(round(EPISODE_S / C.dt)):
        q = d.qpos[qadr].copy(); q_prev = q if q_prev is None else q_prev
        pos = d.xpos[mb].copy(); quat = d.xquat[mb].copy()
        hold, end = episode_end(rig, pos, quat, target, hold, round(HOLD_S / C.dt))
        if end:
            out = end; break
        o = observation(C, q, q_prev, pos, quat, target, last)
        last = sess.run(None, {sess.get_inputs()[0].name: o[None]})[0][0].astype(float)
        goal = targets(C, q, last); q_prev = q
        if "fixedjaw" in sys.argv: goal[-1] = 0.0  # the runner's --fixed_jaw: the jaw stays at home
        if "closedjaw" in sys.argv: goal[-1] = -0.17453  # jaw held closed
        for _ in range(round(C.dt / m.opt.timestep)):
            d.ctrl[act] = d.ctrl[act] + np.clip(goal - d.ctrl[act], -STEP, STEP) if slew else goal
            mujoco.mj_step(m, d)
    res.append(out)
print("C replica:", res.count("success"), "/", len(res), {k: res.count(k) for k in set(res)})
