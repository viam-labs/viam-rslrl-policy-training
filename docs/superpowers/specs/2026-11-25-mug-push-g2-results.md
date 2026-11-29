# Mug push: G2 results (2026-11-25)

G2 = the SmolVLA student through `viam-labs:vla` 0.5.0 (`vla-policy` + `vla-controller`) on the `mug-sim-cell`
mujoco-sim cell, 100 held-out starts (seeds 100000-100099). Pass: >= 70.

## Student v8 (free jaw + DAgger + HG-DAgger recoveries): 13/100, fail; the sim push stops here

`mug-push-sim-mujoco-freejaw-dagger3-hg1`: v7's 596 episodes + 79 teacher recoveries from HG-DAgger
(`mug_push/hg_dagger.py`: student v5 drives until the mug stalls off target, tilts past 12 deg or 20 s pass, then
teacher v8 takes over and only its segment is captured; 200 seeds: 9 student successes, 191 takeovers, 79 finished
by the teacher, 74 of them from stalls; tilt takeovers mostly came too late, 54 of 75 still tipped). 675 episodes,
149,188 frames; 10000 steps, best checkpoint, eval loss 0.220. G2: 13 successes, 79 timeouts, 8 tipped; blue 4/50,
pink 9/50; start x < 0.17 m 0/30, 0.17-0.20 m 3/39, >= 0.20 m 10/31; successes 16.8 s median.

Stop rule (plan Task 14): neither v7 (8) nor v8 (13) reached 30/100.

Summary of the students on G2 (100 held-out seeds, mujoco-sim cell; the teacher scores 48/50 there):

| student | data | G2 |
|---|---|---|
| v3 | teacher v6 (flings), hold + DART | 4 |
| v4 | + DAgger round 1 (teacher v6) | 4 |
| v5 | teacher v8, free jaw, 396 episodes | 12 |
| v6 | v5 with the best checkpoint | 12 |
| v7 | + plain DAgger (teacher v8) | 8 |
| v8 | + HG-DAgger teacher recoveries | 13 |

Starts nearer than 0.17 m to the base failed for every student (0/30 each time); students take 12-17 s against the
teacher's ~4 s; the leading failure moved from tipping (v3/v4) to stalling short of the square (v5-v8).

## Student v7 (free jaw + plain DAgger round): 8/100, fail

`mug-push-sim-mujoco-freejaw-dagger3`: data4's 396 teacher successes + 200 DAgger episodes (student v5 driving, teacher
v8 labelling the arm on teacher-arm; 18 student successes, 39 tips, 141 timeouts, 1 out of workspace; all kept).
596 episodes, 140,046 frames (DAgger episodes run the full 30 s). 10000 steps on 2 GPUs (5.8 epochs), best checkpoint,
eval loss 0.141 (still falling). G2: 8 successes, 85 timeouts, 5 tipped, 2 out of workspace; blue 3/50, pink 5/50;
start x < 0.17 m 0/30, 0.17-0.20 m 2/39, >= 0.20 m 6/31; successes 11.7 s median. Plain DAgger did not help (v5: 12):
tips fell from 19 to 5, timeouts rose from 68 to 85.

## Student v6 (free jaw, best checkpoint): 12/100, fail

Same data and settings as v5, with `checkpoint=best`, `early_stop_patience=3`: stopped at step 5000 (7.9 epochs),
eval loss 0.278 (v5 packaged 0.445). G2: 12 successes, 34 tipped, 35 timeouts, 2 out of workspace, and 17
`controller_error`: the controller's start check refused to run (first action 15.5-20 deg from the home pose, over
`max_start_delta_degs` 15). Excluding those, 12/83. Blue 3/50, pink 9/50; start x < 0.17 m 0/30, 0.17-0.20 m 4/39,
>= 0.20 m 8/31; successes 12.6 s median. Less overfitting did not move G2: v5 and v6 tie at 12.

## Student v5 (free jaw, teacher v8): 12/100, fail

Model `mug-push-smolvla-sim` 5: SmolVLA from `lerobot/smolvla_base`, 20000 steps on 2 GPUs (31.5 epochs), batch 32,
on `mug-push-sim-mujoco-freejaw` (data4: 396 successful teacher-v8 episodes, free jaw, DART 0.7 at sigma 0.08 on the
arm, 1.5 s still hold; 44,990 frames). Actions: teacher-arm labels for the arm, the gripper's next reading for the jaw
(lerobot-training v10), jaw normalized open 100 -> 0, closed 0 -> 1. Packaged the last checkpoint: overfit, eval loss
0.283 at step 2000 rising to 0.445 at 20000 (train 0.10). Controller with the gripper block restored.

| | success | tipped | timeout | out of workspace |
|---|---|---|---|---|
| blue | 2 | | | |
| pink | 10 | | | |
| total | 12 | 19 | 68 | 1 |

Successes took 14.5 s median. By start x: < 0.17 m 0/30, 0.17-0.20 m 9/39, >= 0.20 m 3/31. Three times v3/v4, with
half the tips; timeouts dominate. Seed 100000 on camera: hooks, pushes toward blue, stops a few cm short at the
square's edge and holds still: it learned the post-success hold, and sometimes triggers it early.

## Student v4 (DAgger round 1): 4/100, fail

Model `mug-push-smolvla-sim` 4: SmolVLA from `lerobot/smolvla_base`, 25000 steps, batch 32, ~11 epochs on
`mug-push-sim-mujoco-dagger1` (398 teacher episodes from data3, fixed jaw, plus 200 episodes driven by student v3 with
the teacher's labels on `teacher-arm`; 598 episodes, 88,908 frames). Arm-only: 5-dim state and action,
`action_source=teacher-arm`, no gripper block on the controller. Final eval loss 0.161 (best 0.158 at step 12000).

| | success | tipped | timeout |
|---|---|---|---|
| blue | 3 | 18 | 29 |
| pink | 1 | 26 | 23 |

Successes took 9.6 s median (28.8 s max). By start x: < 0.17 m 0/30, 0.17-0.20 m 4/39, >= 0.20 m 0/31.
Tips moved from 51 to 44 and later (median 25 polls vs 17); timeouts rose to match. Seed 100007, re-run on camera:
hooks, drags the mug onto the pink square, keeps pushing and drags it back off.

The serving stack is ruled out (`viam-vla-inference-service/tools/replay_eval.py` against the local conversion of
the training set): immediate-action error 2.8 / 2.6 deg L2 on episodes 0 and 5, against 3.2-4.0 for holding the
current state over the whole chunk, 33-37 deg mean; 2.65 deg through the 640x480 camera and the controller's pad resize.
Error grows to 8-10 deg at k=4 and 13-17 deg at k=24 (open-loop drift), worst in the first quarter of the episode
(the reach). Controller status during an episode: `overlap` regime, 0.40 s latency, no clamps, no starved ticks.
The policy is faithful to its data; the gap is closed-loop.

## Student v3: 4/100, fail

Model `mug-push-smolvla-sim` 3: SmolVLA from `lerobot/smolvla_base`, 9000 steps, batch 32 per device (2 GPUs),
~20 epochs on `mug-push-sim-mujoco-v2` (400 teacher episodes, 200 per instruction, DART on ~2/3 at sigma 0.08 rad,
1.5 s still hold after success), 224 px, 20 fps, gripper normalized open 100 / closed 0, `n_action_steps` 25.
Final eval loss 0.219. Controller: `arm_write: stream`, fps 20, the `machine_config(student_package=...)` block.

| | success | tipped | timeout |
|---|---|---|---|
| blue | 4 | 23 | 23 |
| pink | 0 | 28 | 22 |

Successes took 7.5 s median (26.1 s max); the teacher takes ~2 s. By start distance from the base (x): < 0.17 m 0/30,
0.17-0.20 m 3/39, >= 0.20 m 1/31.

Failure classes (from contact sheets of the 10-seed smoke runs): hooks and drags but tips the mug (over-pushing, or
lifting the rim); misses the hook and swings the empty jaw along the teacher's path, then wanders until timeout.

## Earlier

- v1 (400 episodes ending at success, DART 30% at 0.03 rad, `n_action_steps` 10): 0/10 smoke. 0.4 s MPS inference
  against 0.5 s chunks put vla:controller in its sequential regime; republished as v2 with `n_action_steps` 25
  (overlap regime, no starved ticks), still 0/10: kept pushing past the square, no recovery from missed hooks.

Next: DAgger round 2 (plan Task 10 Step 7), student v4 collecting.
