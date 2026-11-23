# scripts/duck_usd_physx.py
"""The PhysX pass and the manifest for duck-isaac (spec Parts 2 and 3). Runs inside the
mujoco-usd-converter container, from scripts/export_duck_usd.py; never on the Mac.

    python duck_usd_physx.py <converted.usdc> <physx_inputs.json> <out duck.usdc> <out manifest.json>

The container's pxr (usd-exchange) has UsdPhysics but not NVIDIA's PhysxSchema, so PhysX settings
are authored by their schema and attribute names; Isaac Sim reads them as PhysxSchema.
Every value comes from physx_inputs.json (MuJoCo's compiled duck.xml). The manifest is read back
from the saved file, not from this pass's variables.
"""

import json
import math
import sys
from importlib.metadata import version

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

RAD2DEG = 180 / math.pi  # radians -> degrees
POS_ITERS, VEL_ITERS = 32, 4
F, B, I, T = Sdf.ValueTypeNames.Float, Sdf.ValueTypeNames.Bool, Sdf.ValueTypeNames.Int, Sdf.ValueTypeNames.Token


def joints_by_name(stage):
    return {p.GetName(): p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}


def articulation_root(stage):
    roots = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(roots) != 1:
        sys.exit(f"expected one articulation root, found {[str(p.GetPath()) for p in roots]}")
    return roots[0]


def rigid_bodies(stage):
    return [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]


def trunk_base(stage):
    t = [p for p in rigid_bodies(stage) if p.GetName() == "trunk_base"]
    if len(t) != 1:
        sys.exit(f"expected one rigid body named trunk_base, found {len(t)}")
    return t[0]


def flatten(stage, trunk):
    """PhysX rejects rigid bodies nested under rigid bodies: hoist every body to be a sibling of trunk_base,
    keeping its world pose, and repoint the joints. Returns {old path: new path}."""
    geom = trunk.GetParent()
    bodies = [p for p in rigid_bodies(stage) if p != trunk]
    bodies.sort(key=lambda p: -p.GetPath().pathElementCount)  # deepest first
    moved = {}
    for p in bodies:
        old, new = p.GetPath(), geom.GetPath().AppendChild(p.GetName())
        if stage.GetPrimAtPath(new).IsValid():
            sys.exit(f"cannot flatten {old}: {new} already exists")
        rel, _ = UsdGeom.XformCache().ComputeRelativeTransform(p, geom)
        tr = Gf.Transform(rel)
        if not Gf.IsClose(tr.GetScale(), Gf.Vec3d(1, 1, 1), 1e-6):
            sys.exit(f"{old}: world transform has non-unit scale {tr.GetScale()}; can't flatten to translate+orient")
        edit = Sdf.BatchNamespaceEdit()
        edit.Add(old, new)
        if not stage.GetRootLayer().Apply(edit):
            sys.exit(f"namespace edit {old} -> {new} failed")
        q = stage.GetPrimAtPath(new)
        x = UsdGeom.Xformable(q)
        x.ClearXformOpOrder()
        x.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(tr.GetTranslation()))
        x.AddOrientOp(UsdGeom.XformOp.PrecisionFloat).Set(Gf.Quatf(tr.GetRotation().GetQuat()))
        x.AddScaleOp(UsdGeom.XformOp.PrecisionFloat).Set(Gf.Vec3f(1, 1, 1))
        moved[str(old)] = str(new)
    # every relationship (joint bodies, mjc:target, ...) follows the moves; `moved` is deepest-first, so a
    # nested body's prefix is replaced before its ancestor's
    for prim in stage.Traverse():
        for r in prim.GetRelationships():
            ts = r.GetTargets()
            for o, n in moved.items():
                ts = [t.ReplacePrefix(Sdf.Path(o), Sdf.Path(n)) for t in ts]
            r.SetTargets(ts)
    return moved


def translate_op(prim):
    ops = [op for op in UsdGeom.Xformable(prim).GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeTranslate]
    if len(ops) != 1:
        sys.exit(f"{prim.GetPath()}: expected one translate op")
    return ops[0]


def author(stage, inp):
    joints = joints_by_name(stage)
    want = [j["name"] for j in inp["joints"]]
    if sorted(joints) != sorted(want):
        sys.exit(f"stage joints {sorted(joints)} != policy joints {sorted(want)}")
    for j in inp["joints"]:
        prim = joints[j["name"]]
        drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(j["kp"] / RAD2DEG)  # per degree
        drive.CreateDampingAttr((j["kv"] + j["damping"]) / RAD2DEG)  # passive damping folded in (target velocity 0)
        drive.CreateMaxForceAttr(j["max_force"])
        drive.CreateTargetPositionAttr(j["stand_rad"] * RAD2DEG)
        prim.AddAppliedSchema("PhysxJointAPI")
        prim.CreateAttribute("physxJoint:armature", F).Set(j["armature"])
        prim.CreateAttribute("physxJoint:jointFriction", F).Set(0.0)  # spec Gaps: no faithful frictionloss mapping
        prim.AddAppliedSchema("PhysicsJointStateAPI:angular")
        prim.CreateAttribute("state:angular:physics:position", F).Set(j["stand_rad"] * RAD2DEG)
        prim.CreateAttribute("state:angular:physics:velocity", F).Set(0.0)
    root = stage.GetDefaultPrim()
    trunk = trunk_base(stage)
    translate_op(trunk).Set(Gf.Vec3d(0, 0, 0))  # Viam's position supplies the 0.12 m; before flatten so poses are trunk-at-origin
    flatten(stage, trunk)
    trunk.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    trunk.RemoveAppliedSchema("NewtonArticulationRootAPI")
    UsdPhysics.ArticulationRootAPI.Apply(root)
    root.AddAppliedSchema("PhysxArticulationAPI")
    root.CreateAttribute("physxArticulation:enabledSelfCollisions", B).Set(False)
    root.CreateAttribute("physxArticulation:solverPositionIterationCount", I).Set(POS_ITERS)
    root.CreateAttribute("physxArticulation:solverVelocityIterationCount", I).Set(VEL_ITERS)
    materials = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.MaterialAPI)]
    if not materials:
        sys.exit("no physics material on the stage")
    for mat in materials:
        mat.AddAppliedSchema("PhysxMaterialAPI")
        mat.CreateAttribute("physxMaterial:frictionCombineMode", T).Set("max")  # MuJoCo's rule
    imu = stage.GetPrimAtPath(trunk.GetPath().AppendChild("imu"))
    if not imu.IsValid():
        sys.exit(f"no imu prim under {trunk.GetPath()}")
    if imu.HasAPI(UsdPhysics.CollisionAPI):
        imu.RemoveAPI(UsdPhysics.CollisionAPI)


def manifest(stage, inp):
    joints = joints_by_name(stage)
    out = []
    for j in inp["joints"]:
        p = joints[j["name"]]
        rj, d = UsdPhysics.RevoluteJoint(p), UsdPhysics.DriveAPI(p, "angular")
        out.append({
            "name": j["name"], "path": str(p.GetPath()), "axis": rj.GetAxisAttr().Get(),
            "limits_rad": [rj.GetLowerLimitAttr().Get() / RAD2DEG, rj.GetUpperLimitAttr().Get() / RAD2DEG],
            "drive_type": d.GetTypeAttr().Get(), "stiffness": d.GetStiffnessAttr().Get(),
            "damping": d.GetDampingAttr().Get(), "max_force": d.GetMaxForceAttr().Get(),
            "armature": p.GetAttribute("physxJoint:armature").Get(),
            "joint_friction": p.GetAttribute("physxJoint:jointFriction").Get(),
            "stand_rad": d.GetTargetPositionAttr().Get() / RAD2DEG,
            "state_rad": p.GetAttribute("state:angular:physics:position").Get() / RAD2DEG,
        })
    bodies = {}
    nested = []
    for p in rigid_bodies(stage):
        a = p.GetParent()
        while a and not a.IsPseudoRoot():
            if a.HasAPI(UsdPhysics.RigidBodyAPI):
                nested.append(str(p.GetPath()))
                break
            a = a.GetParent()
        m = UsdPhysics.MassAPI(p)
        bodies[p.GetDisplayName() or p.GetName()] = {  # converter renames clashes (neck_pitch_1)
            "mass": m.GetMassAttr().Get(), "com": [float(v) for v in m.GetCenterOfMassAttr().Get()],
            "diagonal_inertia": [float(v) for v in m.GetDiagonalInertiaAttr().Get()]}
    root, trunk = articulation_root(stage), trunk_base(stage)
    imu = stage.GetPrimAtPath(trunk.GetPath().AppendChild("imu"))
    rel, _ = UsdGeom.XformCache().ComputeRelativeTransform(imu, trunk)
    q = rel.ExtractRotationQuat()
    mat = next(p for p in stage.Traverse() if p.HasAPI(UsdPhysics.MaterialAPI))
    dangling, mismatch, xc = [], 0.0, UsdGeom.XformCache()
    for p in stage.Traverse():
        for r in p.GetRelationships():
            dangling += [f"{p.GetPath()}.{r.GetName()} -> {t}" for t in r.GetTargets() if not stage.GetPrimAtPath(t).IsValid()]
        if p.IsA(UsdPhysics.Joint):
            jt, pts = UsdPhysics.Joint(p), []
            for brel, attr in ((jt.GetBody0Rel(), jt.GetLocalPos0Attr()), (jt.GetBody1Rel(), jt.GetLocalPos1Attr())):
                body = stage.GetPrimAtPath(brel.GetTargets()[0]) if brel.GetTargets() else None
                if body and body.IsValid():
                    pts.append(xc.GetLocalToWorldTransform(body).Transform(Gf.Vec3d(attr.Get())))
            if len(pts) == 2:
                mismatch = max(mismatch, (pts[0] - pts[1]).GetLength())
    return {
        "converter": version("mujoco-usd-converter"), "source_commit": inp["source_commit"],
        "joints": out, "bodies": bodies,
        "articulation_root": str(root.GetPath()), "nested_bodies": nested,
        "dangling_targets": dangling, "joint_anchor_mismatch_m": mismatch,
        "trunk_translate": [float(v) for v in translate_op(trunk).Get()],
        "imu": {"pos": [float(v) for v in rel.ExtractTranslation()], "quat": [q.GetReal(), *[float(v) for v in q.GetImaginary()]]},
        "articulation": {
            "self_collisions": root.GetAttribute("physxArticulation:enabledSelfCollisions").Get(),
            "position_iterations": root.GetAttribute("physxArticulation:solverPositionIterationCount").Get(),
            "velocity_iterations": root.GetAttribute("physxArticulation:solverVelocityIterationCount").Get(),
        },
        "friction_combine_mode": mat.GetAttribute("physxMaterial:frictionCombineMode").Get(),
    }


def main(src, inputs, dst, manifest_path):
    inp = json.loads(open(inputs).read())
    stage = Usd.Stage.Open(src)
    author(stage, inp)
    stage.Export(dst)
    saved = Usd.Stage.Open(dst)
    with open(manifest_path, "w") as f:
        json.dump(manifest(saved, inp), f, indent=1)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
