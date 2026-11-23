# MicroDuck Isaac Sim asset (step 1) Implementation Plan

> **Superseded in places by the run (2026-11-23):** the spec and `2026-11-23-microduck-isaac-asset-results.md` are authoritative for the spawn tolerance (0.03 rad), the fall check (lean size ≤ 0.035 at 0.3 s, sorted samples, gaps ≤ 0.08 s), the flattened body hierarchy, and the package version (0.1.1). This plan is kept as the record of how the work was laid out.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Export the MicroDuck MJCF to a PhysX-ready USD package, spawn it at STAND on a Viam machine
through `viam-isaac-sim`, and check it against the same model in MuJoCo, with the trunk pinned and
free.

**Architecture:**
- `scripts/export_duck_usd.py` runs on the Mac:
  - It compiles `dist/duck-sim/duck.xml` with MuJoCo into `physx_inputs.json`.
  - It runs NVIDIA's `mujoco-usd-converter` and a pxr pass (`scripts/duck_usd_physx.py`) in one
    Linux Docker container.
  - It checks the manifest the pass reads back from the finished USD, then packages
    `dist/duck-isaac.tar.gz`.
- `scripts/duck_isaac_check.py` runs the same script in plain MuJoCo and on the Viam machine, and
  reports the comparison. The script has two cases: pinned (sag and a head drive) and free (the first
  0.5 s of the unpowered tip).

**Tech Stack:**
- `mujoco-usd-converter` 0.10.0 (its `usd-exchange` OpenUSD), in Docker (`ghcr.io/astral-sh/uv:python3.12-bookworm-slim`);
- MuJoCo 4.0.1 (the repo env), viam-sdk, pytest;
- `viam-labs:isaac-sim` on the cloud sim box.

**Spec:** `docs/superpowers/specs/2026-11-23-microduck-isaac-asset-design.md`. Read it first.

**Branch:** `microduck-isaac-asset` (already created, and the spec is committed on it).

---

## Facts the tasks rely on (verified 2026-11-23)

- **The converter has no macOS wheels.** `usd-exchange` ships for Linux and Windows only.
  - In the container: `uvx --prerelease=allow --from mujoco-usd-converter==0.10.0 mujoco_usd_converter in/duck.xml <dir> --no-layer-structure --no-physics-scene`
    writes `<dir>/microduck.usdc`. The stage's default prim is `/microduck`.
  - It warns that keys, sensors and cameras aren't supported. That's expected.
  - **Never add `usd-core`** to that environment. It breaks `usd-exchange`'s bundled OpenUSD
    (ImportError).
- **The container's `pxr` has `Usd`, `UsdGeom`, `UsdPhysics` and `Sdf`, but no `PhysxSchema`.**
  - PhysX settings are authored by name: `prim.AddAppliedSchema("PhysxJointAPI")` plus
    `prim.CreateAttribute("physxJoint:armature", ...)`.
  - Isaac Sim reads those names as its PhysxSchema. The names used:
    - `PhysxJointAPI`: `physxJoint:armature`, `physxJoint:jointFriction` (float);
    - `PhysicsJointStateAPI:angular`: `state:angular:physics:position`,
      `state:angular:physics:velocity` (float, degrees);
    - `PhysxArticulationAPI`: `physxArticulation:enabledSelfCollisions` (bool),
      `physxArticulation:solverPositionIterationCount`,
      `physxArticulation:solverVelocityIterationCount` (int);
    - `PhysxMaterialAPI`: `physxMaterial:frictionCombineMode` (token).
- **Converted stage layout** (the converter's raw output; the pass then flattens it — see the spec's
  "Body hierarchy" section: every body becomes a direct child of `/microduck/Geometry`, and the
  articulation root moves to `/microduck`, because PhysX rejects nested rigid bodies):
  - joints are `PhysicsRevoluteJoint` prims named exactly like the policy joints, for example
    `/microduck/Geometry/trunk_base/yaw2roll/hip_l/upper_leg_left/leg/left_knee`;
  - the articulation root and trunk body is `/microduck/Geometry/trunk_base`, with
    `xformOp:translate = (0, 0, 0.12)`;
  - the IMU is the Sphere `/microduck/Geometry/trunk_base/imu`, with no applied schemas;
  - 15 rigid bodies, 11 colliders and one `PhysicsMaterialAPI` material;
  - joint prims are named exactly like the policy joints, but **body prims aren't always**: the body
    `neck_pitch` becomes `neck_pitch_1`, because it clashes with the joint `neck_pitch`. The MJCF name
    is kept as the prim's `displayName`, so key bodies by `p.GetDisplayName() or p.GetName()`.
- **The compiled MuJoCo model** (`mujoco.MjModel.from_xml_path("dist/duck-sim/duck.xml")`):
  - 16 bodies (world plus 15). Actuators are named like their joints. `gainprm[0]` is kp (0.55),
    and `biasprm` is `[0, -kp, -kv]` with kv 0. `forcerange` is ±0.96 with forcelimited on.
  - Joint damping 0.053, armature 0.0018.
  - The `imu` site is on `trunk_base` at (−0.021, 6.6e−5, −0.0147) with an identity quaternion.
  - The `STAND` key has 21 qpos (trunk pose, then 14 joints) and 14 ctrl.
  - `opt.timestep` is 0.002; the check sets 0.005.
  - **`duck.xml` has no floor.** Without one, the duck free-falls. The check adds a plane with
    `spec.worldbody.add_geom(type=mjGEOM_PLANE, size=[0, 0, 0.05])` on an `MjSpec` (the same plane
    `scripts/duck_reference.py` adds); `MjSpec.from_file` resolves the include and meshdir.
  - **The duck can't stand without a policy.** Measured at a 5 ms step with the floor:
    - free: the trunk drops from 0.120 to about 0.1155 m by 0.05 s (landing), then tips: tilt 1.2°
      at 0.1 s, 3.5° at 0.2 s, 6.4° at 0.3 s;
    - pinned (free joint and key deleted from the spec, trunk at its body pose (0, 0, 0.12)): the
      legs hang clear, the largest sag after 3 s is 0.048 rad (the hip rolls and head pitch), and a
      +0.2 rad `head_pitch` target ends 0.088 rad past it (gravity pulls the head forward).
- **`viam-isaac-sim`:**
  - The `arm` model's `GetJointPositions` and `MoveToJointPositions` use degrees.
    `MoveToJointPositions` waits until all joints are within `path_tolerance_delta_deg`, or it
    raises after `move_timeout_sec`.
  - The world's DoCommands are `status` (which includes `sim_time` and `playing`), `play`,
    `pause` and `reset`.
  - `movement_sensor.get_readings()` returns native values, including `sim_time_s`,
    `sim_position_m` {x, y, z} and `orientation` {o_x, o_y, o_z, theta}. (o_x, o_y, o_z) is the
    body's z axis in the world, so tilt = acos(o_z) and the forward lean is o_x.
  - `fixed_base_link: "Geometry/trunk_base"` on the arm fixes `/World/duck/Geometry/trunk_base` to the
    world at the spawn pose.
  - `World.reset()` leaves the timeline playing (pause after reset, not before) and zeroes sim time.
  - **Spawn attributes such as `fixed_base_link` apply only when the module restarts.** A config
    change logs "spawn config changed but the prim is already in the stage; restart the module to
    apply", and keeps the old prim. A pin that took effect logs `arm duck: pinned ... physx fixed_base=...`.
- **Connecting to a machine:** machine scripts connect through the mujoco-sim-cell skill's `cell.py`
  (`cell.connect(cell_json)`), as `scripts/duck_smoke.py` does.
  - `cell.json` and `viam.json` hold secrets. **Never print or commit them.**

## File map

| File | Status | Responsibility |
|---|---|---|
| `scripts/export_duck_usd.py` | create | Mac side: `physx_inputs()`, `check_manifest()`, Docker orchestration, packaging |
| `scripts/duck_usd_physx.py` | create | Container side: the PhysX pass and the manifest read-back (pxr only, no repo imports) |
| `scripts/duck_isaac_check.py` | create | `mujoco`, `ours pinned` / `ours free` and `report` subcommands (spec Part 5) |
| `tests/test_duck_isaac.py` | create | Inputs, manifest check, committed-manifest check, report |
| `tests/data/duck_isaac_manifest.json` | create (generated) | The manifest from the first export, for the offline check |
| `docs/superpowers/specs/duck-isaac-machine.json` | create | The `microduck-isaac` machine config |
| `docs/superpowers/specs/2026-11-23-microduck-isaac-asset-results.md` | create | Results |
| `README.md` | modify | One status row |

---

### Task 1: `physx_inputs()`, the MJCF values compiled by MuJoCo

**Files:**
- Create: `scripts/export_duck_usd.py`
- Test: `tests/test_duck_isaac.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_duck_isaac.py
import json
import math
from pathlib import Path

import pytest

from duck_train.robot import DEFAULT_POSE, JOINTS

DUCK_SIM = Path("dist/duck-sim")
needs_duck = pytest.mark.skipif(not (DUCK_SIM / "duck.xml").exists(), reason="run scripts/export_duck_scene.py first")


@needs_duck
def test_physx_inputs_are_the_mjcf_values():
    from scripts.export_duck_usd import physx_inputs

    inp = physx_inputs(DUCK_SIM)
    assert [j["name"] for j in inp["joints"]] == JOINTS
    for j in inp["joints"]:
        assert (j["kp"], j["kv"], j["max_force"]) == pytest.approx((0.55, 0.0, 0.96))
        assert (j["damping"], j["armature"]) == pytest.approx((0.053, 0.0018))
        assert j["limits_rad"][0] < j["stand_rad"] < j["limits_rad"][1]
    assert [j["stand_rad"] for j in inp["joints"]] == pytest.approx(DEFAULT_POSE, abs=1e-4)
    assert len(inp["bodies"]) == 15 and inp["bodies"]["trunk_base"] == pytest.approx(0.199224)
    assert inp["imu"]["body"] == "trunk_base" and inp["imu"]["pos"] == pytest.approx([-0.021, 6.64098e-05, -0.0146984])
    assert inp["trunk_pose"] == pytest.approx([0, 0, 0.12, 1, 0, 0, 0])
```

- [ ] **Step 2: Run the test and check it fails**

Run: `uv run pytest tests/test_duck_isaac.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.export_duck_usd'`.

- [ ] **Step 3: Write `physx_inputs`**

```python
# scripts/export_duck_usd.py
"""Export the MicroDuck to a PhysX-ready USD for viam-labs:isaac-sim (spec:
docs/superpowers/specs/2026-11-23-microduck-isaac-asset-design.md).

    uv run python -m scripts.export_duck_usd <duck-sim dir> [out_dir]   (default dist/duck-isaac)

Needs Docker: NVIDIA's mujoco-usd-converter has no macOS wheels, so the conversion and the PhysX pass
(scripts/duck_usd_physx.py) run in a Linux container. MuJoCo compiles the MJCF here first, into
physx_inputs.json, so the pass needs only pxr. Writes out_dir/{duck.usdc, duck-isaac.json,
LICENSE-MODELS.md} and out_dir.tar.gz, a private `archive` package: the meshes are CC BY-NC-SA 4.0.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from duck_train.robot import JOINTS
from scripts.export_duck_scene import MICRODUCK_RL_COMMIT


def physx_inputs(duck_sim: Path) -> dict:
    """What the PhysX pass authors, from MuJoCo's compiled model of duck.xml (SI units, radians)."""
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(Path(duck_sim) / "duck.xml"))
    key = m.key("STAND")
    joints = []
    for name in JOINTS:
        j, a = m.joint(name), m.actuator(name)
        if a.trnid[0] != j.id or not m.actuator_forcelimited[a.id]:
            raise SystemExit(f"actuator {name}: must drive joint {name} with a forcerange")
        dof = j.dofadr[0]
        joints.append({
            "name": name,
            "kp": float(a.gainprm[0]),
            "kv": float(-a.biasprm[2]),
            "damping": float(m.dof_damping[dof]),
            "armature": float(m.dof_armature[dof]),
            "max_force": float(a.forcerange[1]),
            "limits_rad": [float(v) for v in j.range],
            "stand_rad": float(key.qpos[j.qposadr[0]]),
        })
    site = m.site("imu")
    return {
        "source_commit": MICRODUCK_RL_COMMIT,
        "joints": joints,
        "bodies": {m.body(i).name: float(m.body_mass[i]) for i in range(1, m.nbody)},
        "imu": {"body": m.body(m.site_bodyid[site.id]).name, "pos": site.pos.tolist(), "quat": site.quat.tolist()},
        "trunk_pose": key.qpos[:7].tolist(),
    }
```

- [ ] **Step 4: Run the test and check it passes**

Run: `uv run pytest tests/test_duck_isaac.py -v`
Expected: PASS. It is SKIPPED only if `dist/duck-sim` is missing; in that case run
`scripts/export_duck_scene.py` first (see its docstring).

- [ ] **Step 5: Commit**

```bash
git add scripts/export_duck_usd.py tests/test_duck_isaac.py
git commit -m "feat: duck-isaac export, the MJCF values PhysX needs"
```

---

### Task 2: `check_manifest()`, the offline gate

**Files:**
- Modify: `scripts/export_duck_usd.py` (append)
- Test: `tests/test_duck_isaac.py` (append)

The manifest format (written by Task 3's pass, read back from the saved USD):

```json
{"converter": "0.10.0", "source_commit": "...",
 "joints": [{"name": "left_hip_yaw", "path": "/microduck/...", "axis": "Z", "limits_rad": [lo, hi],
             "drive_type": "force", "stiffness": 0.0096, "damping": 0.000925, "max_force": 0.96,
             "armature": 0.0018, "joint_friction": 0.0, "stand_rad": 0.0, "state_rad": 0.0}],
 "bodies": {"trunk_base": {"mass": 0.199, "com": [x, y, z], "diagonal_inertia": [a, b, c]}},
 "trunk_translate": [0, 0, 0], "imu": {"pos": [x, y, z], "quat": [w, x, y, z]},
 "articulation": {"self_collisions": false, "position_iterations": 32, "velocity_iterations": 4},
 "friction_combine_mode": "max"}
```

- [ ] **Step 1: Write the failing tests**

```python
# append to tests/test_duck_isaac.py
def fake_inputs():
    return {"source_commit": "x", "joints": [
        {"name": n, "kp": 0.55, "kv": 0.0, "damping": 0.053, "armature": 0.0018, "max_force": 0.96,
         "limits_rad": [-1.5, 1.5], "stand_rad": 0.1 * i} for i, n in enumerate(JOINTS)],
        "bodies": {"trunk_base": 0.2, "leg": 0.05}, "imu": {"body": "trunk_base", "pos": [0, 0, 0], "quat": [1, 0, 0, 0]},
        "trunk_pose": [0, 0, 0.12, 1, 0, 0, 0]}


def manifest_for(inp):
    """The manifest a correct pass writes, with float32 rounding like the real USD."""
    import numpy as np

    f32 = lambda v: float(np.float32(v))  # noqa: E731
    deg = math.pi / 180
    return {
        "joints": [{"name": j["name"], "path": "/x", "axis": "Z",
                    "limits_rad": [f32(v / deg) * deg for v in j["limits_rad"]], "drive_type": "force",
                    "stiffness": f32(j["kp"] * deg), "damping": f32((j["kv"] + j["damping"]) * deg),
                    "max_force": f32(j["max_force"]), "armature": f32(j["armature"]), "joint_friction": 0.0,
                    "stand_rad": f32(j["stand_rad"] / deg) * deg, "state_rad": f32(j["stand_rad"] / deg) * deg}
                   for j in inp["joints"]],
        "bodies": {b: {"mass": f32(m), "com": [0, 0, 0], "diagonal_inertia": [1, 1, 1]} for b, m in inp["bodies"].items()},
        "trunk_translate": [0.0, 0.0, 0.0], "imu": {"pos": [0, 0, 0], "quat": [1, 0, 0, 0]},
        "articulation": {"self_collisions": False, "position_iterations": 32, "velocity_iterations": 4},
        "friction_combine_mode": "max"}


def test_check_manifest_passes_a_correct_float32_manifest():
    from scripts.export_duck_usd import check_manifest

    assert check_manifest(manifest_for(fake_inputs()), fake_inputs()) == []


@pytest.mark.parametrize("break_it, expect", [
    (lambda m: m["joints"][3].update(stiffness=0.55), "left_knee.stiffness"),   # per radian, not per degree
    (lambda m: m["joints"][0].update(stand_rad=0.01), "left_hip_yaw.stand_rad"),
    (lambda m: m["joints"].reverse(), "joints"),
    (lambda m: m["bodies"]["leg"].update(mass=0.06), "leg.mass"),
    (lambda m: m.update(trunk_translate=[0, 0, 0.12]), "trunk_translate"),
    (lambda m: m["articulation"].update(self_collisions=True), "articulation"),
    (lambda m: m.update(friction_combine_mode="average"), "friction_combine_mode"),
])
def test_check_manifest_names_what_is_wrong(break_it, expect):
    from scripts.export_duck_usd import check_manifest

    man = manifest_for(fake_inputs())
    break_it(man)
    errs = check_manifest(man, fake_inputs())
    assert errs and any(e.startswith(expect) for e in errs), errs
```

- [ ] **Step 2: Run the tests and check they fail**

Run: `uv run pytest tests/test_duck_isaac.py -v`
Expected: the new tests FAIL with `ImportError: cannot import name 'check_manifest'`.

- [ ] **Step 3: Write `check_manifest`**

```python
# append to scripts/export_duck_usd.py
DEG = math.pi / 180  # USD angular drives and joint state are per degree
REL = 1e-6  # USD stores these as float32 (about 6e-8 relative); exact equality would fail
ARTICULATION = {"self_collisions": False, "position_iterations": 32, "velocity_iterations": 4}


def check_manifest(man: dict, inp: dict) -> list[str]:
    """Differences between the manifest read back from duck.usdc and the MJCF's values (spec Part 3)."""
    names, want = [j["name"] for j in man["joints"]], [j["name"] for j in inp["joints"]]
    if names != want:
        return [f"joints {names} != policy order {want}"]
    errs = []
    for mj, ij in zip(man["joints"], inp["joints"]):
        n = ij["name"]
        for key, exp in (("stiffness", ij["kp"] * DEG), ("damping", (ij["kv"] + ij["damping"]) * DEG),
                         ("max_force", ij["max_force"]), ("armature", ij["armature"])):
            if not math.isclose(mj[key], exp, rel_tol=REL, abs_tol=1e-12):
                errs.append(f"{n}.{key} {mj[key]} != {exp}")
        for key, got, exp in (("stand_rad", [mj["stand_rad"]], [ij["stand_rad"]]),
                              ("state_rad", [mj["state_rad"]], [ij["stand_rad"]]),
                              ("limits_rad", mj["limits_rad"], ij["limits_rad"])):
            if any(abs(g - e) > 1e-6 for g, e in zip(got, exp)):
                errs.append(f"{n}.{key} {got} != {exp}")
        if mj["drive_type"] != "force" or mj["joint_friction"] != 0.0:
            errs.append(f"{n}.drive drive_type {mj['drive_type']!r}, joint_friction {mj['joint_friction']}")
    if set(man["bodies"]) != set(inp["bodies"]):
        errs.append(f"bodies {sorted(man['bodies'])} != {sorted(inp['bodies'])}")
    else:
        for b, mass in inp["bodies"].items():
            if abs(man["bodies"][b]["mass"] - mass) > 1e-6:
                errs.append(f"{b}.mass {man['bodies'][b]['mass']} != {mass}")
        total = sum(v["mass"] for v in man["bodies"].values())
        if abs(total - sum(inp["bodies"].values())) > 1e-6:
            errs.append(f"total mass {total} != {sum(inp['bodies'].values())}")
    if any(abs(v) > 1e-9 for v in man["trunk_translate"]):
        errs.append(f"trunk_translate {man['trunk_translate']} must be zero: Viam's position places the trunk")
    if man["articulation"] != ARTICULATION:
        errs.append(f"articulation {man['articulation']} != {ARTICULATION}")
    if man["friction_combine_mode"] != "max":
        errs.append(f"friction_combine_mode {man['friction_combine_mode']!r} != 'max'")
    return errs
```

- [ ] **Step 4: Run the tests and check they pass**

Run: `uv run pytest tests/test_duck_isaac.py -v`
Expected: every test PASSES.

- [ ] **Step 5: Commit**

```bash
git add scripts/export_duck_usd.py tests/test_duck_isaac.py
git commit -m "feat: duck-isaac manifest check (float32-aware)"
```

---

### Task 3: the container-side PhysX pass and manifest

**Files:**
- Create: `scripts/duck_usd_physx.py`

This runs only inside the converter's container (it needs that `pxr`), so it has no Mac unit test.
Task 4 verifies it end to end: the manifest is read back from the saved file and gated by
`check_manifest`. Keep it free of repo imports.

- [ ] **Step 1: Write the pass**

```python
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

DEG = 180 / math.pi  # radians -> degrees
POS_ITERS, VEL_ITERS = 32, 4
F, B, I, T = Sdf.ValueTypeNames.Float, Sdf.ValueTypeNames.Bool, Sdf.ValueTypeNames.Int, Sdf.ValueTypeNames.Token


def joints_by_name(stage):
    return {p.GetName(): p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}


def articulation_root(stage):
    roots = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(roots) != 1:
        sys.exit(f"expected one articulation root, found {[str(p.GetPath()) for p in roots]}")
    return roots[0]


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
        drive.CreateStiffnessAttr(j["kp"] / DEG)  # per degree
        drive.CreateDampingAttr((j["kv"] + j["damping"]) / DEG)  # passive damping folded in (target velocity 0)
        drive.CreateMaxForceAttr(j["max_force"])
        drive.CreateTargetPositionAttr(j["stand_rad"] * DEG)
        prim.AddAppliedSchema("PhysxJointAPI")
        prim.CreateAttribute("physxJoint:armature", F).Set(j["armature"])
        prim.CreateAttribute("physxJoint:jointFriction", F).Set(0.0)  # spec Gaps: no faithful frictionloss mapping
        prim.AddAppliedSchema("PhysicsJointStateAPI:angular")
        prim.CreateAttribute("state:angular:physics:position", F).Set(j["stand_rad"] * DEG)
        prim.CreateAttribute("state:angular:physics:velocity", F).Set(0.0)
    root = articulation_root(stage)
    root.AddAppliedSchema("PhysxArticulationAPI")
    root.CreateAttribute("physxArticulation:enabledSelfCollisions", B).Set(False)
    root.CreateAttribute("physxArticulation:solverPositionIterationCount", I).Set(POS_ITERS)
    root.CreateAttribute("physxArticulation:solverVelocityIterationCount", I).Set(VEL_ITERS)
    translate_op(root).Set(Gf.Vec3d(0, 0, 0))  # Viam's position supplies the 0.12 m
    materials = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.MaterialAPI)]
    if not materials:
        sys.exit("no physics material on the stage")
    for mat in materials:
        mat.AddAppliedSchema("PhysxMaterialAPI")
        mat.CreateAttribute("physxMaterial:frictionCombineMode", T).Set("max")  # MuJoCo's rule
    imu = stage.GetPrimAtPath(root.GetPath().AppendChild("imu"))
    if not imu.IsValid():
        sys.exit(f"no imu prim under {root.GetPath()}")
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
            "limits_rad": [rj.GetLowerLimitAttr().Get() / DEG, rj.GetUpperLimitAttr().Get() / DEG],
            "drive_type": d.GetTypeAttr().Get(), "stiffness": d.GetStiffnessAttr().Get(),
            "damping": d.GetDampingAttr().Get(), "max_force": d.GetMaxForceAttr().Get(),
            "armature": p.GetAttribute("physxJoint:armature").Get(),
            "joint_friction": p.GetAttribute("physxJoint:jointFriction").Get(),
            "stand_rad": d.GetTargetPositionAttr().Get() / DEG,
            "state_rad": p.GetAttribute("state:angular:physics:position").Get() / DEG,
        })
    bodies = {}
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            m = UsdPhysics.MassAPI(p)
            # keyed by the MJCF name: the converter renames clashes (body neck_pitch -> prim neck_pitch_1)
            bodies[p.GetDisplayName() or p.GetName()] = {"mass": m.GetMassAttr().Get(), "com": [float(v) for v in m.GetCenterOfMassAttr().Get()],
                                   "diagonal_inertia": [float(v) for v in m.GetDiagonalInertiaAttr().Get()]}
    root = articulation_root(stage)
    imu = stage.GetPrimAtPath(root.GetPath().AppendChild("imu"))
    rel, _ = UsdGeom.XformCache().ComputeRelativeTransform(imu, root)
    q = rel.ExtractRotationQuat()
    mat = next(p for p in stage.Traverse() if p.HasAPI(UsdPhysics.MaterialAPI))
    return {
        "converter": version("mujoco-usd-converter"), "source_commit": inp["source_commit"],
        "joints": out, "bodies": bodies,
        "trunk_translate": [float(v) for v in translate_op(root).Get()],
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
```

- [ ] **Step 2: Commit** (it's run and verified in Task 4)

```bash
git add scripts/duck_usd_physx.py
git commit -m "feat: duck-isaac PhysX pass and manifest (runs in the converter container)"
```

---

### Task 4: the export, run end to end, and the committed manifest

**Files:**
- Modify: `scripts/export_duck_usd.py` (append `main`)
- Create: `tests/data/duck_isaac_manifest.json` (generated)
- Test: `tests/test_duck_isaac.py` (append)

- [ ] **Step 1: Write `main`**

```python
# append to scripts/export_duck_usd.py
IMAGE = "ghcr.io/astral-sh/uv:python3.12-bookworm-slim"
CONVERTER = "mujoco-usd-converter==0.10.0"  # prerelease deps (tinyobjloader rc); never add usd-core beside it


def main(duck_sim: Path, out: Path) -> None:
    duck_sim, out = duck_sim.resolve(), out.resolve()
    inputs = physx_inputs(duck_sim)
    work = out.with_name(out.name + "-work")
    for d in (out, work):
        if d.exists():
            shutil.rmtree(d)
    work.mkdir(parents=True)
    (work / "physx_inputs.json").write_text(json.dumps(inputs, indent=1))
    physx = Path(__file__).with_name("duck_usd_physx.py").resolve()
    sh = (f"uvx -q --prerelease=allow --from {CONVERTER} mujoco_usd_converter /in/duck.xml /work/converted"
          " --no-layer-structure --no-physics-scene"
          f" && uv run -q --no-project --prerelease=allow --with {CONVERTER} python /physx.py"
          " /work/converted/microduck.usdc /work/physx_inputs.json /work/duck.usdc /work/duck-isaac.json")
    subprocess.run(["docker", "run", "--rm", "-v", f"{duck_sim}:/in:ro", "-v", f"{physx}:/physx.py:ro",
                    "-v", f"{work}:/work", "-v", "duck-usd-uv-cache:/root/.cache/uv", IMAGE, "sh", "-c", sh], check=True)
    man = json.loads((work / "duck-isaac.json").read_text())
    errs = check_manifest(man, inputs)
    if errs:
        raise SystemExit("manifest check failed (nothing packaged):\n  " + "\n  ".join(errs))
    out.mkdir(parents=True)
    for name in ("duck.usdc", "duck-isaac.json"):
        shutil.copy(work / name, out / name)
    shutil.copy(duck_sim / "LICENSE-MODELS.md", out / "LICENSE-MODELS.md")
    shutil.rmtree(work)
    archive = out.with_suffix(".tar.gz")
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted(out.rglob("*")):
            tar.add(path, arcname=path.relative_to(out))
    print(f"wrote {out} and {archive}; converter {man['converter']}, {len(man['joints'])} joints, "
          f"{sum(b['mass'] for b in man['bodies'].values()):.4f} kg")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else Path("dist/duck-isaac"))
```

- [ ] **Step 2: Run the export**

Run: `uv run python -m scripts.export_duck_usd dist/duck-sim`
Expected:
- three converter warnings (keys, sensors, cameras not supported);
- then `wrote .../dist/duck-isaac and .../dist/duck-isaac.tar.gz; converter 0.10.0, 14 joints, <total> kg`.

`<total>` must equal the sum of MuJoCo's body masses. Check it with:
`uv run python -c "import mujoco;m=mujoco.MjModel.from_xml_path('dist/duck-sim/duck.xml');print(m.body_mass.sum())"`.

If the manifest check fails, fix `duck_usd_physx.py`; don't loosen `check_manifest`. A missing
attribute (`None` in the manifest) means an attribute name is wrong; compare it with the
"Facts" list.

- [ ] **Step 3: Inspect the result**

Run: `tar -tzf dist/duck-isaac.tar.gz`
Expected: `duck.usdc`, `duck-isaac.json`, `LICENSE-MODELS.md`.

Also check `dist/duck-isaac/duck-isaac.json`:
- `imu.pos` ≈ (−0.021, 6.6e−5, −0.0147), with `quat` the identity;
- every joint's `axis` is set.

- [ ] **Step 4: Commit the manifest and write the failing test**

Run: `cp dist/duck-isaac/duck-isaac.json tests/data/duck_isaac_manifest.json`

```python
# append to tests/test_duck_isaac.py
MANIFEST = Path("tests/data/duck_isaac_manifest.json")


@needs_duck
def test_committed_manifest_matches_mujoco():
    from scripts.export_duck_usd import check_manifest, physx_inputs

    man = json.loads(MANIFEST.read_text())
    assert man["converter"] == "0.10.0"
    assert check_manifest(man, physx_inputs(DUCK_SIM)) == []
    assert man["imu"]["pos"] == pytest.approx(physx_inputs(DUCK_SIM)["imu"]["pos"], abs=1e-6)
```

- [ ] **Step 5: Run the tests**

Run: `uv run pytest tests/test_duck_isaac.py -v`
Expected: every test PASSES.

To prove the test is live, temporarily set one joint's `stiffness` in the committed manifest to 0.55
and check that the test fails. Then restore the file.

- [ ] **Step 6: Commit**

```bash
git add scripts/export_duck_usd.py tests/test_duck_isaac.py tests/data/duck_isaac_manifest.json
git commit -m "feat: duck-isaac export (converter + PhysX pass in Docker), committed manifest check"
```

---

### Task 5: the check script's `mujoco` and `report` modes

**Files:**
- Create: `scripts/duck_isaac_check.py`
- Test: `tests/test_duck_isaac.py` (append)

The result shapes (JSON), the same for MuJoCo and for ours:
- pinned: `{"stand": [14], "spawn": [14], "q": [14], "head_target": f, "head_after": f, "move_error": str|null}`
- free: `{"stand": [14], "spawn": [14], "samples": [[t, z, tilt_deg, lean], ...], "image": str|null}`

`t` is in sim seconds from play. `lean` is the x component of the trunk's z axis in the world (its
sign is the tip direction). The MuJoCo file is `{"pinned": ..., "free": ...}`.

- [ ] **Step 1: Write the failing tests**

```python
# append to tests/test_duck_isaac.py
STAND = [0.1] * 14


def pinned_result(**over):
    r = {"stand": STAND, "spawn": STAND, "q": [0.09] * 14, "head_target": 0.3, "head_after": 0.21, "move_error": None}
    r.update(over)
    return r


def free_result(**over):
    samples = [[t, 0.120 - 0.045 * t, 20 * t, -0.3 * t] for t in (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35)]
    r = {"stand": STAND, "spawn": STAND, "samples": samples, "image": "overview.jpg"}
    r.update(over)
    return r


def ref():
    return {"pinned": pinned_result(), "free": free_result(image=None)}


def test_report_passes_matching_runs():
    from scripts.duck_isaac_check import report

    rows, passed = report(ref(), pinned_result(), free_result())
    assert passed and [r[0] for r in rows] == ["spawn", "sag", "drive", "fall", "look"]


@pytest.mark.parametrize("pinned, free, failing", [
    ({"spawn": [0.11] + STAND[1:]}, {}, "spawn"),
    ({}, {"spawn": [0.11] + STAND[1:]}, "spawn"),
    ({"q": [0.075] + [0.09] * 13}, {}, "sag"),
    ({"head_after": 0.24}, {}, "drive"),
    ({}, {"samples": [[t, z - 0.004, a, l] for t, z, a, l in free_result()["samples"]]}, "fall"),
    ({}, {"samples": [[t, z, a + 3, l] for t, z, a, l in free_result()["samples"]]}, "fall"),
    ({}, {"samples": [[t, z, a, -l] for t, z, a, l in free_result()["samples"]]}, "fall"),
    ({}, {"samples": free_result()["samples"][:3]}, "fall"),  # doesn't reach 0.3 s
    ({}, {"samples": free_result()["samples"][3:]}, "fall"),  # starts after 0.1 s
    ({}, {"image": None}, "look"),
])
def test_report_fails_the_right_row(pinned, free, failing):
    from scripts.duck_isaac_check import report

    rows, passed = report(ref(), pinned_result(**pinned), free_result(**free))
    assert not passed and [r[0] for r in rows if not r[2]] == [failing]


@needs_duck
def test_mujoco_reference_matches_the_measured_behaviour():
    import numpy as np

    from scripts.duck_isaac_check import run_mujoco

    r = run_mujoco(DUCK_SIM)
    p, f = r["pinned"], r["free"]
    assert p["spawn"] == pytest.approx(DEFAULT_POSE, abs=1e-4) and f["spawn"] == pytest.approx(DEFAULT_POSE, abs=1e-4)
    sag = np.abs(np.array(p["q"]) - p["stand"])
    assert 0.03 < sag.max() < 0.07  # 0.048 measured (hip rolls, head pitch)
    assert 0.05 < p["head_after"] - p["head_target"] < 0.13  # 0.088 past it: gravity pulls the head forward
    t, z, tilt, lean = np.array(f["samples"]).T
    assert 0.112 < np.interp(0.1, t, z) < 0.118 and 0.5 < np.interp(0.1, t, tilt) < 2.5
    assert 4 < np.interp(0.3, t, tilt) < 9 and t[-1] >= 0.5
    assert np.interp(0.3, t, lean) != 0
```

- [ ] **Step 2: Run the tests and check they fail**

Run: `uv run pytest tests/test_duck_isaac.py -v`
Expected: the new tests FAIL with `ModuleNotFoundError: No module named 'scripts.duck_isaac_check'`.

- [ ] **Step 3: Write the script (the `ours` function is filled in by Task 8)**

```python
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
FALL_TIMES = (0.1, 0.2, 0.3)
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
    spawn = max(abs(a - b) for run in (pinned, free) for a, b in zip(run["spawn"], stand))
    sag = [abs(a - b) for a, b in zip(pinned["q"], ref["pinned"]["q"])]
    worst = max(range(14), key=lambda i: sag[i])
    head = abs(pinned["head_after"] - ref["pinned"]["head_after"])
    fall_ok, fall = True, []
    first, last = free["samples"][0][0], free["samples"][-1][0]
    if first > min(FALL_TIMES) or last < max(FALL_TIMES):
        fall_ok, fall = False, [f"samples cover {first:.2f}-{last:.2f} s, not {min(FALL_TIMES)}-{max(FALL_TIMES)} s"]
    else:
        for t in FALL_TIMES:
            (z, tilt, lean), (rz, rtilt, rlean) = _at(free["samples"], t), _at(ref["free"]["samples"], t)
            ok = abs(z - rz) <= 0.003 and abs(tilt - rtilt) <= 2.0 and (t < max(FALL_TIMES) or np.sign(lean) == np.sign(rlean))
            fall_ok &= ok
            fall.append(f"{t:.1f} s: z {z:.4f}/{rz:.4f}, tilt {tilt:.1f}/{rtilt:.1f}°, lean {lean:+.3f}/{rlean:+.3f}")
    rows = [
        ("spawn", f"max |q - STAND| {spawn:.4f} rad, pinned and free (≤ 0.005)", spawn <= 0.005),
        ("sag", f"worst {JOINTS[worst]}: {sag[worst]:.4f} rad from MuJoCo after 3 s (≤ 0.01)", max(sag) <= 0.01),
        ("drive", f"head_pitch {pinned['head_after']:.4f} vs MuJoCo {ref['pinned']['head_after']:.4f} rad (≤ 0.02 apart)"
                  + (f"; move raised: {pinned['move_error']}" if pinned["move_error"] else ""), head <= 0.02),
        ("fall", "ours/MuJoCo " + "; ".join(fall) + " (≤ 3 mm, ≤ 2°, same lean)", fall_ok),
        ("look", str(free["image"]), bool(free["image"])),
    ]
    return rows, all(r[2] for r in rows)


async def run_ours(case: str, cell_json: str, out_dir: Path) -> dict:
    raise NotImplementedError("Task 8")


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
```

- [ ] **Step 4: Run the tests and check they pass**

Run: `uv run pytest tests/test_duck_isaac.py -v`
Expected: every test PASSES.

If `test_mujoco_reference_matches_the_measured_behaviour` fails, compare the numbers with the
"Facts" list before changing anything. A different MuJoCo build or a changed `duck.xml` is the
likely cause; report it rather than widening the ranges.

- [ ] **Step 5: Record the MuJoCo reference**

Run: `uv run python -m scripts.duck_isaac_check mujoco dist/duck-sim dist/duck-isaac-mujoco.json`

Then print the key numbers: `python3 -c "import json;r=json.load(open('dist/duck-isaac-mujoco.json'));p=r['pinned'];print('head', p['head_target'], p['head_after']);print('max sag', max(abs(a-b) for a,b in zip(p['q'],p['stand'])))"`

Expected: a max sag of about 0.048, and the head about 0.088 past its target. Paste both into
the commit message.

The machine's `path_tolerance_delta_deg` is 6°: MuJoCo's worst joint after the head move is
`head_pitch`, 0.088 rad (5.04°) past its target. If ours is past 6°, the move raises after 5 s. That
is recorded, the reading still happens, and it isn't a failure by itself: the drive row compares
positions.

- [ ] **Step 6: Commit**

```bash
git add scripts/duck_isaac_check.py tests/test_duck_isaac.py
git commit -m "feat: duck-isaac check, MuJoCo reference (pinned and free) and report"
```

---

### Task 6: upload the `duck-isaac` package — CHECKPOINT: confirm with the user first

- [ ] **Step 1: Ask the user** to confirm uploading `dist/duck-isaac.tar.gz` as the private
  `archive` package `duck-isaac` version 0.1.0 to DevRelDemos (org
  `16518049-9dd3-479f-9644-c5d112aa42d8`). Wait for a yes.
- [ ] **Step 2: Upload**

```bash
viam packages upload --org-id=16518049-9dd3-479f-9644-c5d112aa42d8 --name=duck-isaac --version=0.1.0 \
  --type=archive --path=dist/duck-isaac.tar.gz
```

Expected: success. Never re-upload a version. A changed asset is 0.1.1.

---

### Task 7: the `microduck-isaac` machine — CHECKPOINT: confirm with the user first

**Files:**
- Create: `docs/superpowers/specs/duck-isaac-machine.json`

- [ ] **Step 1: Ask the user** to confirm:
  - creating the machine `microduck-isaac` in DevRelDemos;
  - how its viam-server runs on the existing cloud sim box (which host and which access).
  Wait for answers. Don't create anything before them.
- [ ] **Step 2: Pin the module.** Look up the latest `viam-labs:isaac-sim` version with the Viam MCP
  `get_registry_item_information`, and use that exact version below.
- [ ] **Step 3: Write the config** (`<ISAAC_SIM_VERSION>` is the version from Step 2):

```json
{
  "modules": [
    {"type": "registry", "name": "viam-labs_isaac-sim", "module_id": "viam-labs:isaac-sim", "version": "<ISAAC_SIM_VERSION>"}
  ],
  "packages": [
    {"name": "duck-isaac", "package": "16518049-9dd3-479f-9644-c5d112aa42d8/duck-isaac", "type": "archive", "version": "0.1.0"}
  ],
  "components": [
    {"name": "sim-world", "api": "rdk:component:generic", "model": "viam-labs:isaac-sim:world",
     "attributes": {"physics_dt": 0.005, "rendering_dt": 0.02, "real_time": true, "headless": true, "livestream": true}},
    {"name": "duck", "api": "rdk:component:arm", "model": "viam-labs:isaac-sim:arm",
     "attributes": {"world": "sim-world", "usd_path": "${packages.archive.duck-isaac}/duck.usdc", "position": [0, 0, 0.12],
                    "joint_names": ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
                                    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
                                    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"],
                    "path_tolerance_delta_deg": 6, "move_timeout_sec": 5}},
    {"name": "trunk", "api": "rdk:component:movement_sensor", "model": "viam-labs:isaac-sim:movement_sensor",
     "depends_on": ["duck"],
     "attributes": {"world": "sim-world", "prim_path": "/World/duck/Geometry/trunk_base"}},
    {"name": "overview", "api": "rdk:component:camera", "model": "viam-labs:isaac-sim:camera",
     "attributes": {"world": "sim-world", "position": [0.45, 0.35, 0.3], "target": [0, 0, 0.1], "width": 1280, "height": 720}}
  ]
}
```

`depends_on` is a field on the resource, beside `attributes`, not inside it. Keep it there.

- [ ] **Step 4: Create and bring up the machine.**
  - Create it with the Viam MCP `create_machine`, and note its id.
  - Make credentials with the mujoco-sim-cell skill's `cell.py creds --machine-id <id> --dir <scratchpad>/microduck-isaac`.
    Tell the user the key's name and id, so they can revoke it. Never print the key itself.
  - Start viam-server on the sim box the way the user said in Step 1.
  - Write the config with `set_machine_config`, using the part revision from `read_machine_config`.
  - Then run `cell.py wait --cell <cell.json> --timeout 600`. Isaac Sim's first boot is slow.
  - `real_time: true` holds sim time to wall time, so the free run can sample the fall.
- [ ] **Step 5: First look.** Call `read_machine_logs` for errors, then `GetImages` on `overview`.
  You should see the duck on the ground plane: standing at STAND just after a reset, then tipping
  over within about a second. That's expected without a policy. It shouldn't be floating.
  - Read the `duck` arm's joint positions once to confirm all 14 come back.
  - If the duck spawns about 12 cm up, `trunk_translate` wasn't zeroed. That's a Task 3 bug.
  - If the module rejects the unknown `Mjc*` or `Newton*` schemas, stop and report it. The spec's
    Risks section covers stripping them, and that's a new task.
- [ ] **Step 6: Commit**

```bash
git add docs/superpowers/specs/duck-isaac-machine.json
git commit -m "docs: microduck-isaac machine config"
```

---

### Task 8: the `ours` mode, the two runs and the report

**Files:**
- Modify: `scripts/duck_isaac_check.py` (replace the `run_ours` stub)

- [ ] **Step 1: Write `run_ours`**

```python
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
```

- [ ] **Step 2: Run the unit tests** (nothing should change)

Run: `uv run pytest tests/test_duck_isaac.py -v`
Expected: every test PASSES.

- [ ] **Step 3: The pinned run.**
  - Add `"fixed_base_link": "Geometry/trunk_base"` to `duck`'s attributes on the live machine, with
    `update_machine_config_item`.
  - **Restart the module.** A config change alone keeps the old, unpinned prim. Restart the
    `viam-labs_isaac-sim` module (or viam-server on the box, the way Task 7 set it up), then
    `cell.py wait --timeout 600` while Isaac reboots.
  - Confirm the pin took effect:
    - `read_machine_logs` shows `arm duck: pinned ... physx fixed_base=...`. Note whether it's True or
      False in the results. False means PhysX holds the trunk by a joint constraint, so a little give
      could add to the sag.
    - An `overview` image shows the duck hanging at the trunk, its feet just off the ground, still
      upright after a few seconds.
  - Run: `uv run python -m scripts.duck_isaac_check ours pinned <scratchpad>/microduck-isaac/cell.json dist/duck-isaac-run`

- [ ] **Step 4: The free run.**
  - Remove `fixed_base_link` again, so the live config equals `duck-isaac-machine.json`. Restart the
    module the same way, then `cell.py wait --timeout 600`.
  - Check that the pin is gone (the duck tips over within about a second of a reset). Check that sim
    time restarts near 0 after a reset: `{"command": "reset"}`, then `status` shows `sim_time` under
    about 0.3 s.
  - Run: `uv run python -m scripts.duck_isaac_check ours free <scratchpad>/microduck-isaac/cell.json dist/duck-isaac-run`
  - Check the sample count: `python3 -c "import json;print(len(json.load(open('dist/duck-isaac-run/free.json'))['samples']))"`.
    It should be at least 10 samples in 0.5 s. If it's fewer, the machine is too slow to sample at
    real time; report that before reading the fall row. Note `samples[0]` (the paused sample): its t
    and z show how far the duck fell between the reset and the pause.
  - If the report says `samples cover X-X` (a single sim time), the paused sample came from before the
    first physics step after the reset, and still carries the previous run's time. Run `ours free`
    again; it's a timing race, not a model problem.

- [ ] **Step 5: Report**

Run: `uv run python -m scripts.duck_isaac_check report dist/duck-isaac-mujoco.json dist/duck-isaac-run dist/duck-isaac-report.md`

Expected: a table with five rows. Read `dist/duck-isaac-run/overview.jpg`.

**On a FAIL,** use the spec's "How to read a failure" list:
- spawn → joint order or STAND targets;
- sag → masses or gains;
- drive alone → damping or armature;
- fall with a good sag → contact, or the trunk's spawn height.

Change one thing, re-export with a bumped package version (Task 6), and run again. Stop after three
attempts at the same failure and report what blocked it. **Don't loosen a tolerance** without the
user's agreement.

- [ ] **Step 6: Commit**

```bash
git add scripts/duck_isaac_check.py
git commit -m "feat: duck-isaac check on the Viam machine (pinned and free)"
```

---

### Task 9: results and README

**Files:**
- Create: `docs/superpowers/specs/2026-11-23-microduck-isaac-asset-results.md`
- Create: `docs/superpowers/specs/2026-11-23-microduck-isaac-spawn.jpg` (copied from `dist/duck-isaac-run/overview.jpg`)
- Modify: `README.md` (the Status table)

- [ ] **Step 1: Write the results.** Include:
  - the verdict and the report table (pasted);
  - the IDs: package version, module version, machine name (no keys);
  - the MuJoCo reference numbers, pinned and free;
  - the frame;
  - any `move_error`;
  - what the gaps (joint friction, soft contact, self-collision) showed or didn't show;
  - what's next: `io` and reset, then BAM, then the policies.
- [ ] **Step 2: Add a README Status row:**

```markdown
| MicroDuck in Isaac Sim, asset | <PASS or FAIL>: pinned sag/drive and free fall vs MuJoCo | `specs/2026-11-23-microduck-isaac-asset-results.md` |
```

- [ ] **Step 3: Run the whole suite**

Run: `uv run pytest -q`
Expected: everything passes (the earlier 207, plus the new tests); 1 skipped.

- [ ] **Step 4: Commit**

```bash
git add docs/superpowers/specs/2026-11-23-microduck-isaac-asset-results.md docs/superpowers/specs/2026-11-23-microduck-isaac-spawn.jpg README.md
git commit -m "docs: MicroDuck Isaac Sim asset results"
```

- [ ] **Step 5: Stop the machine's viam-server** unless the user wants it running. Ask whether to
  keep the machine.
