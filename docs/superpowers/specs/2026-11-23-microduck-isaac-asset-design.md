# MicroDuck in Isaac Sim, step 1: the robot asset (design, 2026-11-23)

## Goal

Port the MicroDuck robot asset to Isaac Sim and spawn it on a Viam machine through `viam-isaac-sim`.
It spawns at STAND under plain PhysX position drives, and two checks against the same MJCF in MuJoCo
show its masses, gains and contact match: one with the trunk pinned, one free-standing.

The duck can't stand without a policy: under plain position control it tips forward within about a
second, in MuJoCo too (see `scripts/duck_stand_check.py`). So "standing" isn't a pass condition.

This is the first step of an Isaac Sim port. Later steps, each with its own design: an `io`
DoCommand and a reset for `duck_policy`, BAM actuators, and running the walk and dance policies
(the cross-engine transfer test).

Out of scope here:
- `io`, reset DoCommands and `duck_policy`;
- BAM, and joint friction (see Gaps);
- walking, and foot-to-foot or other self-collision;
- any change to `viam-isaac-sim`.

## Source

`dist/duck-sim/` as `scripts/export_duck_scene.py` writes it, from microduck_rl at
`MICRODUCK_RL_COMMIT` (`0daab16`):
- `duck.xml` includes `robot_groundcontact.xml` and adds the STAND key (trunk at z 0.12, 14 joint
  values);
- `robot_groundcontact.xml` is the onshape-to-robot model: 15 bodies under a free joint, 14 hinge
  joints with `<position>` actuators of class `chosen_actuator` (kp 0.55, kv 0, forcerange
  ±0.96 N·m, joint damping 0.053, frictionloss 0.0048, armature 0.0018), 11 mesh collision geoms
  (the soles included), an `imu` site, and no equality constraints.

The meshes are CC BY-NC-SA 4.0. The USD and its package stay private to the org.

## Part 1: the export pipeline

```
dist/duck-sim/  (export_duck_scene.py, unchanged)
   ▼
scripts/export_duck_usd.py <duck-sim dir> [out_dir]      (default dist/duck-isaac; runs on the Mac)
   0. inputs:    compile duck.xml with mujoco, write physx_inputs.json (Part 2)
   1. convert:   mujoco_usd_converter duck.xml <tmp> --no-layer-structure --no-physics-scene
   2. physx:     a pxr pass edits the converted stage (Part 2) and saves duck.usdc
   3. manifest:  reads the finished stage back into duck-isaac.json (Part 3)
   4. package:   out_dir/{duck.usdc, duck-isaac.json, LICENSE-MODELS.md} → out_dir.tar.gz
   ▼
viam packages upload (private: duck-isaac)
```

What the converter (`mujoco-usd-converter` 0.10.0, newton-physics) does, from a trial conversion of
`duck.xml`:
- **It has no macOS wheels.** Its dependency `usd-exchange` ships for Linux and Windows only. It
  needs `--prerelease=allow` (tinyobjloader 2.0.0rc13), and it must not share an environment with
  `usd-core`: `usd-exchange` bundles its own OpenUSD.
- **Carried over as UsdPhysics** (read by PhysX): 15 rigid bodies with mass, centre of mass and
  inertia; 14 revolute joints with limits; the articulation root on `trunk_base`; 11 convex-hull
  mesh colliders; one physics material (static and dynamic friction 1.0).
- **Only in MjcPhysics and Newton schemas** (ignored by PhysX): the 14 actuators, and joint armature,
  damping and friction.
- **Dropped,** with a warning: the STAND key, the sensors and the camera. The `imu` site survives as
  a Sphere prim.

Steps 1 to 3 run in one `docker run` of `ghcr.io/astral-sh/uv:python3.12-bookworm-slim` (linux
arm64 on the Mac, amd64 elsewhere), with `uvx --prerelease=allow --from mujoco-usd-converter==0.10.0`.
The PhysX pass and the manifest use the converter environment's OpenUSD (`pxr`). The script that runs
in the container is a separate file, `scripts/duck_usd_physx.py`, mounted read-only. The duck-sim
directory is mounted read-only too; only the output directory is writable. Nothing is added to the
repo's `uv.lock`.

One flat `.usdc` (`--no-layer-structure`), not the converter's layered component: one file is
simpler to ship in a package and to load by `usd_path`. No physics scene (`--no-physics-scene`): the
Viam `world` owns gravity and the timestep.

## Part 2: the PhysX pass (`scripts/duck_usd_physx.py`)

Every value comes from the MJCF, compiled by MuJoCo on the Mac: `export_duck_usd.py` loads `duck.xml`
with the repo's `mujoco` and writes `physx_inputs.json` (per joint: kp, kv, damping, armature,
forcerange, limits, STAND value; the STAND trunk pose; the `imu` site's pose on `trunk_base`). The
container pass reads that file, so it needs only `pxr`. Nothing is retyped by hand.

### Drives (the 14 actuated joints)

- `UsdPhysics.DriveAPI(joint, "angular")`, type `force`.
- `stiffness = kp · π/180`. USD angular drive gains are per degree, so 0.55 N·m/rad becomes
  0.0096 N·m/deg. PhysX reads the authored gains directly; `viam-isaac-sim` doesn't re-apply them
  for an arm.
- `damping = (kv + joint damping) · π/180`. MuJoCo's passive joint damping becomes drive damping,
  which is equivalent while the drive's target velocity is 0.
- `maxForce = 0.96` (the actuator's forcerange).
- `PhysxSchema.PhysxJointAPI`: `armature = 0.0018`, `jointFriction = 0`.

### STAND

- `PhysxSchema.JointStateAPI(joint, "angular")` position and the drive's `targetPosition`, both in
  degrees, set to STAND's 14 joint values from `duck.xml`'s key; joint-state velocity 0. This mirrors
  `viam-isaac-sim`'s own `_author_initial_joint_state`.
- The duck spawns at STAND, and a world reset returns it there: `viam-isaac-sim` derives the
  post-reset joint state from the drive targets.
- **The trunk's height comes from the Viam `position` attribute, not the USD.** The converter keeps
  the MJCF's body offset (`trunk_base` translate (0, 0, 0.12)), and `viam-isaac-sim` places the
  asset's root Xform at `position`, so the two would add up to 0.24 m. The pass sets `trunk_base`'s
  translate to (0, 0, 0) and keeps its orientation.

### Contact

- Keep the converter's 11 convex-hull colliders. Visual meshes don't collide.
- Keep the material's friction (1.0, the MJCF default), and add
  `PhysxSchema.PhysxMaterialAPI.frictionCombineMode = "max"`, which is MuJoCo's rule for two geoms
  (the larger friction wins). The default ground plane's friction then doesn't lower the soles'.
- MuJoCo's soft contact (`solref`, `solimp`) isn't ported. PhysX uses its default rigid contact and
  contact offsets.

### Body hierarchy (found on the machine, 2026-11-23)

The converter keeps MuJoCo's nested body tree (`trunk_base/yaw2roll/hip_l/...`). Newton accepts that,
but PhysX doesn't: a rigid body nested under another one is rejected ("missing xformstack reset when
child of another enabled rigid body"). Every joint below the first level then has no bodies, and the
arm can't find its joints. So the pass flattens the links:
- first, zero `trunk_base`'s translate (below), so world poses are computed with the trunk at the
  origin;
- then move every rigid body except `trunk_base` to be a direct child of `Geometry`, deepest first,
  with its local transform set to its old pose relative to `Geometry` (translate, orient, scale 1).
  Its colliders, visuals and the joint prims under it move with it;
- repoint every joint's `body0` and `body1` to the moved paths. Joint frames are in body frames, and
  those don't change.

The articulation root moves from `trunk_base` to the asset's default prim (`/microduck`, which
becomes `/World/duck`), the common ancestor of all the links. `trunk_base` keeps its path
(`Geometry/trunk_base`), so `fixed_base_link` and the `trunk` sensor's prim path are unchanged. The
manifest records the articulation root's path and any rigid body with a rigid-body ancestor, and the
gate requires that list to be empty.

### Articulation

- `PhysxSchema.PhysxArticulationAPI` on the articulation root (the default prim; see above): `enabledSelfCollisions = false`, 32 position and
  4 velocity solver iterations.
- Self-collision is off because the MJCF itself notes the jaw mesh overlaps the bottom head shell by
  about 2 cm, and convex hulls only grow.

### IMU

- The `imu` Sphere prim is kept as a frame. Any collision API on it is removed.
- The pass records its pose relative to `trunk_base` in the manifest.

### Fail fast

The export stops, naming what's wrong, if:
- (on the Mac, in `physx_inputs`) an actuator doesn't drive its own joint or has no forcerange, or
  `duck.xml` has no STAND key (MuJoCo itself rejects a key whose length doesn't match the model);
- (in the pass) the stage doesn't have exactly the 14 policy joints (by name), there isn't one
  articulation root, `trunk_base` or its translate op or the `imu` prim is missing, there is no
  physics material, a flattened body's target path is taken, or a body has non-unit scale.

## Part 3: the manifest and offline checks

`duck-isaac.json` is read back from the saved `duck.usdc`, not from the pass's own variables:
- converter version and source commit;
- per body, keyed by its MJCF name: mass, centre of mass, diagonal inertia. The converter renames
  prims that clash (the body `neck_pitch` becomes `neck_pitch_1`, beside the joint `neck_pitch`) and
  keeps the MJCF name as the prim's `displayName`;
- per joint, in policy order: prim path, axis, limits (rad), drive stiffness and damping (as
  authored, per degree), max force, armature, STAND target (rad);
- the IMU pose relative to `trunk_base`;
- `trunk_base`'s translate (must be zero);
- articulation settings, the friction combine mode, and each joint's joint-state position
  (`state_rad`);
- the articulation root's path, any rigid body nested under another (`nested_bodies`), any
  relationship target that doesn't resolve (`dangling_targets`), and the largest distance between a
  joint's two anchors in the world (`joint_anchor_mismatch_m`). The gate requires the root on
  `/microduck`, both lists empty, and the mismatch under 1e-6 m.

`tests/test_duck_isaac.py` compares a committed copy of the manifest (`tests/data/duck_isaac_manifest.json`)
with MuJoCo's `MjModel` of `duck.xml`, on the Mac with no Docker and no pxr:
- the same 14 joint names in policy order, and limits within 1e-6 rad;
- each body's mass within 1e-6 kg, and total mass within 1e-6 kg;
- stiffness equal to kp·π/180, and damping equal to (kv + damping)·π/180;
- max force 0.96 and armature 0.0018 on every joint;
- STAND targets equal to the key within 1e-6 rad;
- `trunk_base`'s translate (0, 0, 0).

USD stores these as float32, so gains, forces and armature are compared to 1e-6 relative, not
exactly.

The test skips if `dist/duck-sim` isn't there (as the other duck tests do).

## Part 4: the Viam machine

A new machine, `microduck-isaac`, in DevRelDemos on the existing cloud sim box. It's created only
after the user confirms. Its config is committed as `docs/superpowers/specs/duck-isaac-machine.json`.

| Resource | Model | Attributes |
|---|---|---|
| `sim-world` | `viam-labs:isaac-sim:world` | `physics_dt` 0.005 (the 5 ms step BAM and the policies use), `rendering_dt` 0.02, `real_time: true` (so the free fall can be sampled), `headless`, `livestream`; default ground plane |
| `duck` | `viam-labs:isaac-sim:arm` | `world`, `usd_path: ${packages.archive.duck-isaac}/duck.usdc`, `position: [0, 0, 0.12]`, `joint_names`: the 14 joints in policy order, `path_tolerance_delta_deg: 6`, `move_timeout_sec: 5` |
| `trunk` | `viam-labs:isaac-sim:movement_sensor` | `world`, `prim_path: /World/duck/Geometry/trunk_base` (the body; the converter also names a mesh `trunk_base` under it), `depends_on: ["duck"]` |
| `overview` | `viam-labs:isaac-sim:camera` | `world`, about 0.5 m from the duck, aimed at the trunk, 1280×720 |

- **Pinned variant:** the pinned check adds `fixed_base_link: "Geometry/trunk_base"` to `duck`. That
  fixes the trunk to the world at its spawn pose (0.12 m), and nothing else changes. The check runs
  pinned first, then the free config. `viam-isaac-sim` applies a changed spawn attribute only when the
  module restarts, so each switch is a config write plus a module restart.
- `trunk` depends on `duck` because it attaches to a prim the arm creates; it would fail if it
  started first. `depends_on` is a field on the resource, beside `attributes`, not inside them.
- `path_tolerance_delta_deg: 6` because `MoveToJointPositions` waits until all 14 joints are within
  tolerance, and at kp 0.55 gravity holds joints well past the default 0.5° (MuJoCo, pinned: up to 2.8° of sag, and 5.04° on the head after the +0.2 rad move). A move would
  otherwise time out. The check measures precision itself (Part 5).
- `joint_names` in policy order makes `GetJointPositions` match `duck_policy`'s order, however PhysX
  orders the articulation's joints.
- The duck is an `arm` only for spawning and joint control. Viam's motion planning isn't used, so no
  kinematics file is needed.
- The `duck-isaac` package is a private `archive` package, like duck-sim. Versions are bumped, never
  re-uploaded.

## Part 5: the on-machine check (`scripts/duck_isaac_check.py`)

```
uv run python -m scripts.duck_isaac_check mujoco <duck-sim dir> <out.json>          (both cases)
uv run python -m scripts.duck_isaac_check ours pinned <cell.json> <out_dir>
uv run python -m scripts.duck_isaac_check ours free <cell.json> <out_dir>
uv run python -m scripts.duck_isaac_check report <mujoco.json> <out_dir> <report.md>
```

The MuJoCo reference is `duck.xml` with the same floor plane `scripts/duck_reference.py` adds, its own
`<position>` actuators (no BAM), a 5 ms step, starting from STAND (ctrl at STAND).

**Pinned** (MuJoCo: the free joint removed, trunk fixed at the STAND pose; Isaac: `fixed_base_link`):
1. world reset, then pause; read the joints (spawn); play;
2. 3 s of sim time; read the joints (sag);
3. `head_pitch` to STAND + 0.2 rad, the other 13 at STAND (targets, not measured positions); 1 s;
   read `head_pitch` (drive).

This tests masses, centres of mass, gains and units, with no contact involved. In MuJoCo, the legs
hang 4.5 mm clear of the floor. The largest sag is 0.048 rad (the hip rolls and head pitch), and
`head_pitch` ends 0.088 rad past a +0.2 target, because gravity pulls the head forward against kp 0.55.

**Free** (the normal config):
1. world reset, then pause; read the joints (spawn); play;
2. sample the `trunk` sensor's readings (`sim_time_s`, `sim_position_m.z`, `orientation`) as fast as
   possible until 0.5 s of sim time. The clock is sim time since the reset (Isaac's reset zeroes it),
   not since the pause: the timeline keeps playing for a round trip after a reset, so the paused
   sample is kept as the first one, and the fall row fails if it comes after 0.1 s;
3. interpolate trunk height and tilt at 0.1, 0.2 and 0.3 s;
4. save an `overview` frame.

This tests foot contact and mass distribution. In MuJoCo, the trunk drops from 0.120 to about
0.1155 m by 0.05 s (landing), then tips forward: 1.2° at 0.1 s, 3.5° at 0.2 s, 6.4° at 0.3 s.

| Check | Pass |
|---|---|
| **Spawn** (both runs) | every joint within 0.03 rad of STAND. Isaac's reset always resumes the timeline, so the first read lands about 0.05 s of sim in, after about a third of the gravity sag (pinned) or the landing (free); measured 0.016 and 0.030 rad on the first run. The STAND targets themselves are gated exactly offline (Part 3). Agreed with the user, 2026-11-23 |
| **Sag** (pinned) | every joint within 0.01 rad of MuJoCo's position after 3 s |
| **Drive** (pinned) | `head_pitch` within 0.02 rad of MuJoCo's after the move |
| **Fall** (free) | at 0.1, 0.2 and 0.3 s: trunk height within 3 mm and tilt within 2° of MuJoCo's; and at 0.3 s it leans the same way by the same amount (the x component of the trunk's z axis within 0.035 of MuJoCo's, about 2°), which also catches a sideways fall. Lean is checked only at 0.3 s, because it's still small earlier (0.02 at 0.1 s). The samples must cover 0.1–0.3 s with no gap over 0.08 s (the Isaac sandbox runs at about half real time, and samples land 0.04–0.06 s of sim apart; interpolating over 0.08 s of the tip errs by about 0.1° of tilt) |
| **Look** (free) | an `overview` frame, saved with the results |

How to read a failure:
- spawn → the joint order or the STAND targets;
- sag → masses or gains;
- drive alone → drive damping or armature;
- fall with a good sag → contact (friction, offsets, soft versus rigid) or the trunk's spawn height.

A move that raises (`TimeoutError`, a joint outside 6°) is recorded, and the reading still happens.
`move_timeout_sec` is wall time, which `real_time` keeps close to sim time.

## Gaps (known and accepted for this step)

- **Joint friction is 0.** MuJoCo's `frictionloss` is a torque (0.0048 N·m). PhysX `jointFriction`
  is a unitless coefficient on the joint's constraint force, so there's no faithful mapping. BAM's
  load-dependent friction is the later step that models it.
- **Soft contact isn't ported.** PhysX's rigid contact will land and settle the soles differently
  by a fraction of a millimetre; the fall check's 3 mm and 2° allow for that, and a larger difference
  shows up there.
- **No self-collision,** so the feet can pass through each other. Standing doesn't test this;
  walking will.
- **Sensors aren't ported.** The `trunk` movement sensor reads the trunk body. The IMU's pose
  relative to the trunk is in the manifest, for the `io` step.

## Risks

- **The converter is young** (0.10.0). If its UsdPhysics output is wrong, the manifest test catches
  it before any upload.
- **Low gains under PhysX.** kp 0.55 N·m/rad is a weak drive. If PhysX's articulation solver behaves
  differently from MuJoCo's at this stiffness, it shows up in the pinned sag and drive, measured
  against MuJoCo directly.
- **The sim box's Isaac Sim version** must load the converter's schemas. Unknown applied schemas
  (`Mjc*`, `Newton*`) should be ignored. If they aren't, the pass strips them.
