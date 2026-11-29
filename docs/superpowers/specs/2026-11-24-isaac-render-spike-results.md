# Spike 0: Isaac render feasibility (results, 2026-11-24)

Answers the timing question of the mug-push design, component 6
(`2026-11-24-mug-push-teacher-student-design.md`).

## Setup

- Machine: `mug-isaac-spike` (DevRelDemos, location `test`), Viam Isaac Sim sandbox (L4), viam-server 1.12.0.
- Module: `viam-labs:isaac-sim`, `latest-with-prerelease` (the resolved version is not reported by `status`).
- World `world`: headless, livestream off, dome light, `capture_rate_hz: 20`, `real_time: true`,
  `render_quality: default`.
- Arm `arm`: asset `uf850_g2` (the plan's `ufactory_850` is not a preset name).
- Prop `cup`: floating cube, 0.08 m, scale [1, 1, 1.2], spawned at (0.45, 0, 0.05).
- Cameras: `overhead-camera` (fixed, 0.9 m above, targeting (0.45, 0, 0)) and `wrist-camera`
  (parent `/World/arm/link6`). Each JPEG frame is about 16 KB.
- Client: `scripts/isaac_render_spike.py`, run from a laptop over the cloud connection. 200 frames
  (10 s of trajectory): base joint 10° sine at 0.25 Hz, cup on a 5 cm circle.

## Run 1: `real_time: true`

```json
{
  "frames": 200,
  "wall_s": 61.65,
  "frame_s_median": 0.1617,
  "frame_s_p95": 0.1934,
  "fps": 6.18,
  "render_hz_median": 20.008,
  "render_hz_min": 20.007,
  "arm_lag_deg_median": 2.4e-05,
  "arm_lag_deg_max": 5.5e-05,
  "prop_err_mm_median": 2.00,
  "prop_err_mm_max": 2.00,
  "perf": {"render_hz": 20.008, "step_ms": 27.48, "real_time_factor": 1.0004, "loop_ms": 49.98},
  "settings": {"real_time": true, "camera_idle_sec": 0.0, "livestream": false, "headless": true,
               "render_quality": "default", "kit_settings": {}}
}
```

Per-call latency, median of 20 calls each, same client:

| Call | ms |
|---|---|
| arm `set_joint_targets_radians` | 50 |
| world `set_prop_pose` | 50 |
| arm `get_joint_positions` | 50 |
| one camera `get_images` | 50 to 100 |
| both cameras `get_images`, gathered | 100 |
| `set_joint_targets_radians` + `set_prop_pose`, gathered | 98 |
| both sets + both cameras, gathered | 104 |
| world `status` | 100 |

What it shows:
- **The sim renders at 20 Hz and real time with two RTX cameras.** `perf.render_hz` is 20.0,
  `real_time_factor` 1.0, and one step takes 27 ms of the 50 ms budget, so the L4 has about 45%
  headroom. The "runs at half real time" worry in component 6 does not hold for this scene.
- **The replay client is the bottleneck, not rendering.** Every call that touches the sim thread
  resolves on a sim loop tick (`SimManager.run` queues the call and the loop drains the queue once
  per 50 ms step), so it costs about 50 ms whatever the network. The script's loop makes five such
  calls per frame and ran at 6.2 states/s. Setting the arm and the cup concurrently still takes about
  100 ms (two ticks), so with the module's current commands the best replay rate is about 10 states/s.
- **Arm lag is negligible** for this slow trajectory (5e-5° max): with the drive targets set and at
  least one tick passing before the read, the stiff drive tracks. A teleport would remove even that.
- **`set_prop_pose` places a free prop every frame.** The constant 2.0 mm error is the cup settling
  under gravity: it is commanded at z = 0.05 m and its half-height is 0.048 m. Command the resting
  height and it is 0.

Frames are real RTX renders (640x480 JPEG). The overhead camera shows the cup, the floor axes and the
arm base. The wrist camera's view is mostly blocked by the arm's own link and gripper fingers, so its
mount pose needs adjusting before the mug-push render.

## Combined calls (`--combined`, `real_time: true`)

The world loop runs every queued sim task, then one `world.step(render=True)`, then waits out the
rest of the 50 ms. So calls that are queued together should land in the same tick. `--combined` sends
the arm and prop sets for a frame together (`asyncio.gather`), then starts the next frame at once.
Only every 10th frame reads back joints, cup pose and both cameras, also together. `--with-images`
adds both cameras' `get_images` to every frame's gather.

| Variant | states/s | frame_s median | frame_s p95 | wall s (200 frames) | render_hz |
|---|---|---|---|---|---|
| arm set, then prop set | 12.2 | 0.097 | 0.122 | 18.2 | 20.0 |
| prop set, then arm set | 12.8 | 0.080 | 0.134 | 17.7 | 20.0 |
| prop set, then arm set, plus both `get_images` | 7.7 | 0.144 | 0.153 | 28.3 | 20.0 |

(The first `--with-images` run, arm set first, gave 8.3 states/s, median 0.105, p95 0.154.)

**State check:** on all 20 sampled frames, in every variant, the read-back state is the commanded state
of *that* frame, not the frame before. Joint 0 was within 0.005° of this frame's target and 0.09 to 0.78°
from the previous one. The cup's xy was within 0.0002 mm of this frame's pose and 2.5 mm from the
previous one. A set is applied before the step that follows it, with no lag of one frame.

**Why the sets don't share a tick.** Pairs of calls sent together, median of 20:

| Pair | ms |
|---|---|
| arm set + arm set | 50 |
| arm set + arm `get_joint_positions_radians` | 50 |
| prop set + prop set | 100 |
| prop set + `get_prop_pose` | 100 |
| arm set + prop set | 100 |
| prop set + arm set | 51 |

The arm's `do_command` hands the sim call to a thread (`asyncio.to_thread`), so two arm calls land in one
tick. The world's `do_command` calls `sim.set_prop_pose` / `sim.get_prop_pose` straight from the async
handler (`models/world.py` around line 406), so `SimManager.run` blocks the module's event loop until
the tick. That serializes world calls, and when the arm call goes first the pair costs two ticks. With
the world call first, a frame costs one tick sometimes and two other times: median 80 ms, so 12.8 states/s.

**Module fix (small):** wrap the world's `get_prop_pose` / `set_prop_pose` (and `park_props`) in
`asyncio.to_thread`, as the arm already does (about 3 lines). Better still, add one DoCommand that sets
arm joints and prop poses in a single `sim.run` (20 to 30 lines). Either way the replay can at best match
the tick, one state per 50 ms with zero slack. Holding 20 Hz would also need the client to send the
next state without waiting for the last one to return, and every hiccup would show up as a repeated
or skipped captured frame.

## Run 2: `real_time: false`

Pending. It needs the world's `real_time` set to `false` in the machine config (the controller
changes it; the spike does not edit machine configs), then the same command again. Expected:
the loop runs as fast as a step (about 27 ms), so each sim-thread call costs about 27 ms instead of
50 ms, and `real_time_factor` rises above 1. That helps option 3 throughput, not option 1, since
wall-clock capture needs real time.

## Joint-state write

The articulation handle already exposes the teleport call.

- `src/isaac_module/models/arm.py`, `IsaacArm.do_command` (around line 616) handles
  `set_joint_targets_radians`: validates one finite value per DOF and calls
  `self._h().set_joint_targets(targets)` in a thread.
- `src/isaac_module/sim_manager.py`, `IsaacArmHandle.set_joint_targets` (around line 4423) runs
  `_apply` on the sim thread via `self._sim.run(...)`, which ends in
  `self._art.apply_action(ArticulationAction(joint_positions=..., joint_indices=self._joint_indices))`.
  `self._art` is an Isaac `SingleArticulation`, and the module already calls its
  `set_joint_velocities(..., joint_indices=...)` in `stop_trajectory`.
- A `set_joint_positions_radians` DoCommand is about 25 lines:
  - `ArmHandle.set_joint_positions` raising `NotImplementedError` (3 lines);
  - `IsaacArmHandle.set_joint_positions`: same validation as `set_joint_targets`, then on the sim
    thread `self._art.set_joint_positions(q, joint_indices=idx)`,
    `self._art.set_joint_velocities(zeros, joint_indices=idx)`, and set
    `self._target = self._commanded = list(q)` plus `self._apply_commanded()` so the drive holds the
    new pose instead of pulling back to the old target, and the ramp callback does not ramp from a
    stale `_commanded` (about 15 lines);
  - `MockArmHandle.set_joint_positions`: under its existing `_lock`, set `_start = _target = q`
    (about 4 lines);
  - the `do_command` branch in `models/arm.py`, sharing the targets branch's validation (about 5 lines).
- It needs no physics callback and no new lock. Like the targets, it goes through `self._sim.run`,
  which executes between steps on the sim thread, so the write lands before the next
  `world.step`. The physics-callback pattern is only for timestamped trajectories and the speed
  ramp; the mock's `_lock` is the only lock and it stays as is.

A combined world command that sets the arm joints and every prop pose in one `sim.run` would make a
replayed state cost one tick (50 ms) instead of two. That is another 20 to 30 lines in
`models/world.py` and `sim_manager.py`.

## Decision (component 6)

Option 1 (wall-clock replay at one state per 50 ms, with Viam capture at 20 Hz) is **not met** as
measured. The replay ran at 6.2 states/s sequentially and 12.8 states/s with combined calls (7.7 when it
also reads both cameras each frame), against the 20 needed.
The sim side is fine (20 Hz, real time), but a combined one-call state write would land exactly one
state per tick with no margin, and any late RPC would make capture record a duplicate or skip a state.

Per the rule, option 2 if the data API can build sequences from uploaded data, else option 3:

- **Option 2 is plausible from the docs but not verified.** A sequence is a saved filter (part,
  resources and methods, time window) over captured data, and `BinaryDataCaptureUpload` /
  `TabularDataCaptureUpload` take a part ID, component name, method name and explicit
  `data_request_times`. Whether a sequence selects uploaded data the same as data-manager data, and
  whether `GetImages`/`JointPositions` uploads need a matching method name and payload, needs one
  test: upload 20 frames 50 ms apart for the part and create a sequence over them.
- **Option 3 mostly exists already.** The module's world has `start_episode` / `stop_episode`
  (`episode_capture.py`): a sim-time episode writer that records both cameras, joint state and target
  poses per step to `samples.parquet` plus videos, keyed by `sim_time_s`, and `upload_episode`
  uploads the episode zip to a Viam dataset. It is the module's native format, not LeRobot, so this
  repo would need a converter and a merge step.

**Pick: option 3 with the module's existing episode writer**, unless the option 2 upload test passes
first; option 2 keeps this repo unchanged and is worth the one short test. Either way, add the
`set_joint_positions_radians` teleport, and drive the replay from sim time (`real_time: false`),
since frame timing then no longer depends on RPC latency.
