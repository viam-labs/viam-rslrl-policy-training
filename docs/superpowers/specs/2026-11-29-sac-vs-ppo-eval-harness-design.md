# SAC vs PPO pilot, Phase 2: eval harness — design

Status: approved in brainstorming, 2026-11-29. Pilot doc: [Pilot plan: overnight SAC vs PPO agent loop](https://claude.ai/artifact/XAVZZjen7WnavTGpcJVvVf). Phases 0–1: `docs/superpowers/plans/2026-11-29-sac-vs-ppo-trainer.md`, `PILOT_LOG.md`.

## Goal

Give the pilot's unattended loop a trustworthy, identical-every-time judgment of each training run and of each session, so the agent can report a verdict without a person. Also test one theory from Phase 1: that SAC's curriculum stalls because its *noisy* training-time success hides a better noise-free policy.

## Why the pilot doc's metrics needed changing

Training success is measured at whatever curriculum difficulty a run has reached. In Phase 1's 110-min paired job SAC ended at difficulty 0.95 (training success 0.71) and PPO at 1.0 (0.96): different tests. So every comparison here is made at a fixed, stated difficulty with the curriculum off, and "time to 80%" is measured at full difficulty only. Phase 1 also showed PPO with the same seed reaching difficulty 0.60, 0.80 and 0.85 in three 30-min jobs: single runs decide nothing.

## Components and data flow

```
training job (one per algorithm; two per paired job)
  train 110 min ──► checkpoints model_<n>.pt, policy.onnx
        │  (training clock stops)
        ▼
  mug_push/eval.py
    ├─ final eval:  packaged checkpoint, difficulty 1.0, 1,024 episodes, fixed eval seeds
    ├─ sweep:       4 checkpoints (25/50/75/100% of the run) × difficulty 0.25/0.5/0.75/1.0
    │               + the checkpoint's own training difficulty, 512 episodes each
    └─ ONNX parity: policy.onnx vs PyTorch on 1,000 recorded observations
        ▼
  eval.json in the package (next to config.json)

session end (the loop's device, no GPU)
  scripts/compare.py <exported packages>
    ├─ fairness checks (refuse with reasons)
    └─ report table: median and range across seeds, per algorithm (markdown + JSON)
```

- **`mug_push/eval.py`**: one purpose — evaluate a checkpoint at a difficulty and return success, termination counts, mean return and mean episode length. Built from `scripts/mug_eval.py` (one episode per env, noise-free policy via `get_inference_policy`), which it replaces. Unlike that script it builds the agent config from the run's `config.json`: `mug_push_ppo_cfg()` when `run.algo` is `ppo`, `mug_push_sac_cfg(**run.sac)` when it's `sac` (the SAC actor is a squashed Gaussian, possibly a ResidualMLP, so a PPO config can't load it), with a small `replay_buffer_capacity` because SAC allocates its buffer at construction. It loads only the actor (`load_cfg={"actor": True}`). `get_inference_policy` returns the noise-free action for both: the mean for PPO, the squashed and scaled mean for SAC. Every eval point builds a fresh env seeded from the eval seed, so starts are identical across runs. If env builds eat into the 15-min cap (up to 21 per run), reuse one env per difficulty and reseed it with `env.reset(seed=...)` instead. Two entry points share the core: `evaluate_run(...)`, called by `train.py` after the training clock stops, and a CLI over an exported package (final eval only: Viam drops `tmp/` from packages, so the per-iteration checkpoints exist only inside the job).
- **`mug_push/task/env_cfg.py`**: the play config can take a difficulty other than 1.0 (today `play=True` forces 1.0). Play keeps the curriculum off and observation noise off.
- **`mug_push/train.py`**: after `write_package`, call the eval and write `eval.json`. It also records `run.train_start_unix`: the wall time just before the training call, the same clock `run.train_s` measures, used for `train_min`. Training stays at 110 min; eval and packaging fit inside a **130-min job cap** (up from 120), so the session cap becomes **13 A100-hours** (3 jobs × 2 A100s × 130 min). The guard plan must use these numbers. `--job_limit_min` (the job's limit, default 130; 0 means unknown) shortens the eval cap so the package is still collected before the job deadline.
- **`scripts/compare.py`**: reads only `config.json` and `eval.json`; standard library only, so it runs on the device without mjlab or a GPU.

## `eval.json`

```json
{
  "final":   {"checkpoint": "checkpoint.pt", "difficulty": 1.0, "episodes": 1024,
              "success": 0.94, "ends": {"success": 962, "time_out": 41, "tipped": 21},
              "mean_return": 31.2, "mean_length_s": 6.8},
  "sweep":   [{"iteration": 262, "env_steps": 25.8e6, "train_min": 27.4, "difficulty": 0.5,
               "success": 0.88, "train_success": 0.71, "train_difficulty": 0.5}],
  "time_to_80": {"train_min": 55.1, "env_steps": 51.6e6},
  "onnx_parity": {"max_abs_diff": 3e-6, "pass": true},
  "meta":    {"eval_seed": 10000, "episodes_final": 1024, "episodes_sweep": 512,
              "eval_s": 412, "skipped": [], "error": null}
}
```

- **final**: the packaged `checkpoint.pt` (the same policy as the shipped `policy.onnx`: PPO's best checkpoint, or the last when there's no best, as with SAC in Phase 1), difficulty 1.0, 1,024 episodes, noise-free, curriculum off. `ends` counts terminations; one episode can end on two terms at once, so they can sum past `episodes` (as `scripts/mug_eval.py` notes).
- **sweep**: each point is one checkpoint at one difficulty. Points run in three passes (difficulty 1.0 at every checkpoint, then each checkpoint's training-difficulty point, then the remaining difficulties, lowest difficulty first across all checkpoints) so a time-cap cut loses the least important points; `sweep` is written sorted by `(iteration, difficulty)`. Each point has `eval_s` (wall seconds); `meta.final_s` times the final eval plus parity.
  - **Which checkpoints**: the target iterations are 25/50/75/100% of `run.last_iteration`; each snaps to the latest saved `model_<n>.pt` at or below it (saves come every 50 PPO or 150 SAC iterations, plus the final one). Duplicates collapse, so a short run may have fewer than 4.
  - **Which difficulties**: 0.25, 0.5, 0.75, 1.0, plus the checkpoint's own `train_difficulty` when that isn't already one of them; that point carries `"at_train_difficulty": true`.
  - `env_steps` = (iteration + 1) × steps per iteration × num_envs. `train_min` = the checkpoint file's save time minus `run.train_start_unix`.
  - `train_difficulty` is the curriculum difficulty training logged at that iteration; `train_success` is training's success rate averaged over the iterations just before the checkpoint that cover 5% of the whole run's env steps (`run.last_iteration`) (one SAC iteration is only 8 steps per env, too noisy on its own). Both come from the TensorBoard event file; points from the same checkpoint share them.
- **time_to_80**: the `train_min` and `env_steps` of the first sweep checkpoint with success ≥ 0.8 at difficulty 1.0; `null` when none reaches it ("not reached"). Coarse (up to 4 checkpoints) but always at full difficulty for both algorithms. It replaces the pilot doc's training-curve version. `meta.time_to_80_measured` is `false` when the cap skipped a difficulty-1.0 point that could change the answer (nothing reached 80%, or the skipped point precedes the first that did); `time_to_80` is then `null` and compare.py says "not measured", not "not reached". A missing key means measured.
- **Curriculum test**: on the `at_train_difficulty` points, noise-free `success` well above `train_success` means training's noise hid a better policy. compare.py averages that difference per algorithm. The training figure includes both exploration noise and observation noise (play turns off both), so the report states the gap as "noise in training", not exploration alone.
- **onnx_parity**: max |ONNX − PyTorch| over 1,000 observations recorded from the eval env; pass at ≤ 1e-4. The exported ONNX takes a batch of 1, so the check feeds rows one at a time.
- **Eval seeds**: episode starts come from a fixed eval seed (10000 and up), never a training seed, so every run is judged on the same starts. The final eval runs first, then the sweep.

## `compare.py`

`uv run python scripts/compare.py <package dirs...> [--json out.json]` groups runs by `run.algo` from `config.json`.

**Fairness checks** — any failure means no verdict, and the report names the runs and the reason:
- Same task, `num_envs`, `time_limit_min`, and eval seed and episode counts across all runs.
- PPO and SAC have the same set of training seeds (runs pair up seed for seed).
- Every run has an `eval.json` with no error and ONNX parity passed.
- Every run stopped the same way (`run.stopped`: all `time_limit`, or all `max_iterations`).
- A failed or missing run appears as a row with its reason; it is never dropped silently.

**Verdict** on final success at full difficulty, as the median across seeds and the range:
- "PPO better" / "SAC better" only when the two ranges don't overlap;
- "no clear difference" when they overlap;
- "not enough seeds" below 3 seeds per algorithm: the table still prints, without a verdict.

**Report**: a markdown table plus the same data as JSON. Per algorithm: median and range of final success, time to 80% (GPU minutes and env steps, or "not reached"), failure breakdown, episode length, and the curriculum check (mean noise-free minus training success over the `at_train_difficulty` points).

**Deferred to Phase 4**: the "same number of tuning tries" rule; the guard's ledger records tries.

## Errors

- Eval never costs a run its package: `train.py` writes the package first, then evaluates; any eval exception is caught and recorded in `meta.error`.
- A failed ONNX parity check is recorded, not fatal; compare.py refuses a verdict that includes that run.
- Eval has its own time cap of 15 min. The final eval runs first; sweep points left when the cap is hit are skipped and listed in `meta.skipped`. Skipped full-difficulty points make time to 80% "not measured" (see `time_to_80`); such a run still counts for the final-success verdict.

## Tests

CPU, small envs, short episodes:
- `eval.py`: the same checkpoint with the same eval seed gives identical results twice (checked on CPU; MuJoCo Warp contacts may not be bitwise repeatable on GPU, so on Viam "agree" means within a few episodes, and the gate's local check is the exact one); a SAC checkpoint with the residual network loads and evaluates; a difficulty override runs at that difficulty with the curriculum off; a random policy scores near 0 at difficulty 1.0; the parity check catches a perturbed ONNX file; the time cap skips and lists sweep points.
- `compare.py` on synthetic packages: each fairness check refuses with its reason; the verdict rules (non-overlapping ranges, overlap, fewer than 3 seeds); a failed run is shown as a row.
- `train.py`: an eval that raises still leaves a complete package and records the error in `eval.json`.

## Phase 2 gate

1. Free check, on CPU locally: the CLI's final eval on Phase 1's 110-min packages (`mug-push-sac-pilot` version `pair-110min-residual`). PPO's noise-free success lands near its training EMA of 0.953; two evals of the same checkpoint agree exactly.
2. One paired 110-min job on the new script version (v14): finishes inside the 130-min cap with a complete `eval.json` for both runs (about 4.3 A100-hours).
3. compare.py on that pair prints its table with "not enough seeds", and refuses a deliberately mismatched package with a clear reason.

## Out of scope

The guard (`bin/exp`), budget.toml, the watchdog and the session loop (their own plan); the tuning-tries rule (Phase 4); evaluation on the real cell or with videos.
