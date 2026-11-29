# Mug push: G1b and the MuJoCo sim dataset (2026-11-25)

Teacher: `mug-push-teacher` 8-hook300 (reward v6: progress only while the jaw is inside the mug; curriculum).
G1 (mjlab, 200 episodes): 196/200 (98%), 4 tips.

## G1b: teacher on the `viam-labs:mujoco-sim` cell (`mug-sim-cell`)

`python -m mug_push.sim_runner --episodes 50 --seed 1000` (no capture): **50/50 (100%)**, 25 per instruction,
36–48 steps (about 2 s) each, 1 overrun in 50 episodes. Passes (within 10 points of G1).

## Data

`--capture --episodes 480 --seed 0 --dart 0.3 --dart_sigma 0.03`:

| | blue | pink |
|---|---|---|
| success (no DART) | 159 | 165 |
| success (DART) | 74 | 73 |
| tipped | 5 (4 DART) | 2 (DART) |
| timeout | 2 | 0 |

471/480 succeeded. Each sequence captures `follower-arm` JointPositions, `follower-gripper` DoCommand `{"get": true}`,
both cameras' GetImages and the world's DoCommand `get_prop_pose mugscene/mug` (the mug pose per frame works through
generic DoCommand capture), tagged `cmd:push the mug to the <color> square`, `episode:data1-<k>`, `teacher:data1`.

Dataset **`mug-push-sim-mujoco`** (`6b073002d0edfe4e5ed2771c`, DevRelDemos): 400 successful sequences, 200 per
instruction, the lowest-numbered episodes per instruction (`scripts/mug_add_sequences.py <jsonl> --limit 400 --add <id>`).

## Teacher v7 (2026-11-26): G1 passes, G1b fails

`mug-push-teacher` 9-still600b (reward v7: success needs the mug still, progress capped at 0.08 m/s, overspeed cost;
600 iterations, training success ~97%). G1 (mjlab, 200 episodes, stillness included): 192/200 (96%), 3 tips, 5 timeouts.

G1b on the cell (50 episodes, seeds 40000-40049, fixed jaw): 15/50 (30%): 33 timeouts, 2 tips. With a free jaw, seeds
40000-40019: 11/20, against 8/20 fixed. In the timeouts the mug barely moves (p95 2 mm/s); they started farther out
(median 19.6 cm from the target against 11.9 cm for the successes). Seed 40049 on camera: the arm reaches down beside the
mug, presses its wrist against the outside wall and stays there; it never drops into the mug. v6 had no such gap (50/50).

### Why v7 fails on the cell (diagnosis, 2026-11-26)

mjlab rollouts of v7 from the cell's exact 50 G1b starts (mug xy, yaw, instruction; target at the square's center):

| mjlab setting changed toward the cell | success |
|---|---|
| none (training physics) | 48/50 |
| actuator delay 0 (the cell has none) | 50/50 |
| joint velocity as (q - q_prev)/dt, as the runner computes it | 47/50 |
| nconmax 1024 / njmax 4000 (rule out dropped contacts) | 49/50 |
| impratio 10 (mujoco-sim applies MuJoCo's grasping advice when a jaw gripper is attached; training uses 1) | 39/50 |
| impratio 10 + Euler | 42/50 |
| impratio 10 + Euler + finite-difference velocity + delay 0 + nominal mass, friction and gains | 32/50 (all 18 failures timeouts, as on the cell) |
| the cell | 15/50 |

Ruled out on the cell itself: RPC latency (read 1.6 ms, write 1.0 ms), real-time factor (1.000, no slips), and the arm's
step response (a 3 degree step overshoots to ~4 degrees at 50 ms and settles, the same as the training model in MuJoCo).
Replaying the cell's actions open-loop in mjlab, the joints drift apart before any contact (0.11 rad by step 15).

impratio is the one setting that alone reproduces the failure: grippier wrist-to-mug friction pins the wrist on the
mug's outside wall. v6's fast fling didn't depend on sliding contact, which is likely why it transferred.
The remaining gap (32 vs 15) is unexplained: MuJoCo vs MuJoCo Warp numerics, or the mujoco-sim gripper component's
changes to the jaw (gripper_shape.py), are the next suspects.

### The rest of the gap (32 vs 15): what it isn't

- Collision shapes: the cell's arm defaulted to `collision: "kinematics"` (the fitted boxes in so101_kinematics.json)
  where training collides with the MJCF meshes. Set to `"mesh"` on the cell (kept: it matches training). G1b v7 on the
  same 50 seeds: 15/50 again (32 timeouts, 3 tips), though seed 40000 flipped to a success.
- The compiled model: the cell's arm and gripper built in-process with mujoco-sim's own handles match the training model
  joint by joint (damping, armature, frictionloss, kp, kv, force limits), body by body (mass, gravcomp 1), and in options
  (timestep 0.002, elliptic, implicitfast; impratio 10 on the cell). MuJoCo 4.0.0 (cell) vs 4.0.1 (training).
- MuJoCo Warp: plain MuJoCo with the training model, replaying the cell's actions with the cell's 180 deg/s ctrl slew,
  drifts from the cell like mjlab does (shoulder_lift +0.17 rad by step 15, before contact). Without gravcomp it drifts
  more (+0.21), so it isn't missing gravity compensation either.

Still open: with identical physics, the cell arm covers less ground per step than an offline replay of the same
actions, mostly on shoulder_lift. What's left is how the cell executes a command within the 50 ms step (when the
target lands relative to the sim's real-time stepping, ctrl slew start). Next check: log ctrl and qpos at every
physics step inside the module during one episode and replay that exact ctrl sequence offline.

### Resolved: the fixed jaw (2026-11-26)

Teacher v8 (`10-imp300`: v7 resumed to iteration 900 with impratio 10 and joint_vel as the step difference):
G1 183/200 (91.5%; 16 timeouts, 0 tips). G1b on the cell (fixed jaw, seeds 40000-40049): 13/50.

A per-step trace inside mujoco-sim (ctrl, qpos, target at every physics step; debug code, reverted) showed the cell
executes commands on schedule: sets every 50.0 ms of sim time, 2-4 ms after the read, 25 physics steps apart, ctrl
slewing at 180 deg/s from the previous target. Plain MuJoCo driven with the cell's logged ctrl reproduces its joints.

`scripts/mug_c_cell.py` replicates the cell runner closed-loop in plain MuJoCo (training arm + mug + floor, impratio 10,
the 180 deg/s slew, the runner's observation/ONNX/success code) on the G1b starts:

| | jaw free (policy) | jaw held at 0 rad (`--fixed_jaw`) | jaw held closed (-0.17453) | cell, fixed jaw |
|---|---|---|---|---|
| v7 | 32/50 | 11/50 | 28/50 | 15/50 |
| v8 | 43/50 | 13/50 | 32/50 | 13/50 |

Cell with a free jaw, v7, seeds 40000-40019: 11/20; the replica: 12/20. The replica now matches the cell in both jaw
modes, so the gap is explained: v7 and v8 learned to close the jaw (to -0.175) as part of the hook, and the runner's
`--fixed_jaw` holds it at 0 rad, about 10 degrees open, where it catches the mug wall. v6 never used the jaw, which is
why fixing it was safe for v6 (jaw check 49/50) and why the problem appeared only with v7.

Fix: the teacher's action space must be the deployment's. Hold the jaw at one value in training (the action term
ignores the jaw output) and have `--fixed_jaw` hold the same value; or let both teacher and student drive the jaw.

### Teacher v8 with a free jaw: G1b passes (2026-11-26)

Decision: free jaw end to end (the teacher drives the jaw at capture, the student gets a gripper action), because
the real demonstrations were recorded with the jaw free, so the sim-to-real comparison stays like for like.
G1b, v8, free jaw, seeds 40000-40049: 48/50 (96%; 2 timeouts), median 73.5 steps (3.7 s). G1 was 91.5%: passes.

Labels: lerobot-training v10 (viam-lerobot-training `label-arm-gripper`, 89e0c1c) accepts
`--action_source=teacher-arm --grippers=follower-gripper`: arm columns from the teacher's labels at tick t, the jaw
column the gripper's reading at t+1. In DAgger episodes the jaw label is the student's own next jaw, not a teacher
correction (the teacher's jaw behavior is simple: close early).

Next capture: data4, 520 episodes from seed 50000, free jaw, labeled, DART 0.7 at sigma 0.08 (arm only), 1.5 s hold.
