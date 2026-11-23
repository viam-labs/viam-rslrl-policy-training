# MicroDuck in Isaac Sim, step 1: results (2026-11-23)

## Verdict: PASS

The MicroDuck asset exported from the MuJoCo model loads in Isaac Sim through `viam-isaac-sim` on a
Viam machine. It behaves like the same MJCF in MuJoCo: pinned (sag and a head drive) and free (the
first 0.3 s of the unpowered tip).

| Check | Result | Pass |
|---|---|---|
| spawn | worst joint 0.0298 rad from STAND, pinned and free (≤ 0.03) | pass |
| sag | worst joint `neck_pitch` 0.0086 rad from MuJoCo after 3 s (≤ 0.01) | pass |
| drive | `head_pitch` 0.6469 vs MuJoCo 0.6374 rad (≤ 0.02 apart); the move returned, no timeout | pass |
| fall | see the table below (≤ 3 mm, ≤ 2°, lean ≤ 0.035 at 0.3 s) | pass |
| look | the frames below | pass |

**The free fall, ours / MuJoCo:**

| t | trunk z (m) | tilt | lean (x of the trunk's z axis) |
|---|---|---|---|
| 0.1 s | 0.1160 / 0.1158 | 1.0° / 1.2° | +0.016 / +0.021 |
| 0.2 s | 0.1151 / 0.1152 | 2.7° / 3.5° | +0.048 / +0.061 |
| 0.3 s | 0.1146 / 0.1144 | 5.3° / 6.4° | +0.093 / +0.111 |

Both engines land within about 1 mm of each other, then tip forward the same way. Isaac tips about
15 % slower. After a few seconds the duck lies on its face at about 0.048 m in Isaac, against about
0.044 m in MuJoCo.

**Pinned sag after 3 s, ours / MuJoCo (rad):** hip rolls ±0.051 / ±0.048, hip pitches ±0.016 /
±0.013, knees ±0.018 / ±0.015, `neck_pitch` 0.036 / 0.028, `head_pitch` 0.052 / 0.048. Isaac sags a
little more on every loaded joint, by 7–30 %. That's within tolerance. The likely cause is the
difference in how each engine applies the same per-degree drive and armature, and the sag would
change with BAM anyway.

![Pinned at the trunk, 3 s after a reset](2026-11-23-microduck-isaac-pinned.jpg)
![Free, 0.5 s after a reset, tipping forward](2026-11-23-microduck-isaac-free-0.5s.jpg)

## What ran

| | |
|---|---|
| Package | `duck-isaac` 0.1.1 (private `archive`, DevRelDemos). 0.1.0 had nested rigid bodies (below) |
| Export | `scripts/export_duck_usd.py` → `mujoco-usd-converter` 0.10.0 in Docker, then `scripts/duck_usd_physx.py` |
| Manifest gate | 14 joints, 15 bodies (0.7372 kg, equal to MuJoCo), articulation root `/microduck`, no nested bodies, no dangling targets, joint-anchor mismatch 1.4e-9 m |
| Machine | `microduck-isaac` (DevRelDemos/test), a Viam Isaac Sim sandbox, `viam-labs:isaac-sim` 0.0.7-rc4; config in `duck-isaac-machine.json` |
| Reference | `scripts/duck_isaac_check.py mujoco`: the same `duck.xml`, its own position actuators, a floor, a 5 ms step |
| Check | `scripts/duck_isaac_check.py ours pinned` and `ours free`, then `report` |

## What changed during the run

1. **Nested rigid bodies (0.1.0 → 0.1.1).** The converter keeps MuJoCo's nested body tree.
   - Isaac's PhysX rejected every link below the trunk ("missing xformstack reset when child of
     another enabled rigid body"). No joint had bodies, so the arm found none of its joints.
   - **The fix:** the PhysX pass now flattens the bodies under `Geometry`, keeping their world poses
     (largest change 3.4e-8). It repoints every relationship and moves the articulation root to
     `/microduck`.
   - **The gate** now rejects nested bodies, dangling targets and joint anchors that don't line up.
2. **Archive package path.** An archive package has to be referenced as
   `${packages.archive.duck-isaac}`.
3. **Sampling.** This sandbox runs Isaac at about half real time, and samples land 0.04–0.06 s of sim
   apart. The fall check's largest allowed gap went from 0.05 to 0.08 s, agreed with the user.
   Interpolating over 0.08 s of the tip errs by about 0.1°.
4. **Spawn.** Isaac's reset always resumes the timeline, so the first joint read lands about 0.05 s
   of sim in. By then, about a third of the sag has happened (pinned), or the landing (free). The
   spawn tolerance went from 0.005 to 0.03 rad, agreed with the user.
   - **The margin is thin:** this run measured 0.0298, the free case's right knee just after landing.
     A slower round trip could fail it.
   - **Exactness is checked offline:** the manifest gate verifies the STAND targets to 1e-6 rad.
5. **Camera source name.** Isaac's camera source is named `overview`, not `color`, so filtering on
   `color` returns no image.
6. **First load.** Loading the duck took longer than viam-server's resource timeout on the first try.
   The arm came up on the automatic retry.

## Gaps (unchanged from the spec)

- Joint friction is 0 in Isaac; MuJoCo's `frictionloss` has no faithful PhysX mapping.
- Soft contact isn't ported.
- Self-collision is off.
- There are no sensors beyond the trunk body.

All of these wait for BAM and the policy steps.

## What's next

1. **An `io` DoCommand and a reset** for `duck_policy` on Isaac. This is a floating-base legged
   robot model in `viam-isaac-sim`, the equivalent of milestone 1 for mujoco-sim.
2. **BAM's motor model as an Isaac actuator,** first with constant friction, then gated on BAM's
   pendulum testbench in PhysX.
3. **The cross-engine transfer test:** the MuJoCo-trained walk and dance policies, unchanged, on
   the Isaac duck.

The machine and its key (`mujoco-sim-cell-20261123-151359`) are kept, with the simulation stopped.
