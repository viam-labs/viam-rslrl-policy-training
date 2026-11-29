# Pilot log: SAC vs PPO agent loop

Append only. Each entry: date, phase, kind (Worked well / Needed fixing / Lesson), evidence (commit, job ID, log line, link).
"Needed fixing" entries tag the cause: false assumption, inaccurate source, platform issue, or code bug.

## Unchecked assumptions

- [x] A PPO and a SAC run fit side by side in one job (memory, CPU, and both under 120 min). Confirmed 2026-11-29: job 6b0c8913d5872195e0dd90dd, 110-min limit, 114.5 min of job time.
- [x] Mug-push run times hold for SAC. Wrong: SAC (residual) needs more than 110 min to reach full difficulty; PPO gets there in ~55 min. See the 2026-11-29 Phase 1 entry.
- [ ] Viam's per-hour training rate makes a 12 A100-hour session cap affordable.
- [x] mjlab 6ab9846 has auto_reset=False. Confirmed 2026-11-29 (mjlab/envs/manager_based_rl_env.py:144).

## Entries

### 2026-11-29 · Phase 0 · Worked well
Branched sac-vs-ppo from mug-push rather than main: main has no mug_push package. Evidence: `git log --oneline main..mug-push` (57 commits).

### 2026-11-29 · Phase 0 · Lesson
Two plan reviews against the real rsl_rl 6.0 and mjlab source caught bugs that would have failed every SAC run: tuple obs_groups crash SAC.__init__ (sac.py:226), and mjlab's ONNX export has a fixed batch of 1 (mjlab rl/runner.py:67). Lesson for the rl-scaffold skill: review a plan against the installed library source, not its docs.

### 2026-11-29 · Phase 0 · Worked well
Baseline before the rsl-rl 6.0 bump: `uv run pytest -q tests/test_mug*.py` → 69 passed, 1 skipped.

### 2026-11-29 · Phase 0 · Worked well
PPO trains on rsl-rl 6.0 (2 iterations, 16 envs, CPU, `mug_push.train`): exit 0, package written. Evidence: commit d216480. Same run shows the renamed-tag bug Task 3 fixes: model_metrics.json lacks mean_reward, mean_episode_length and steps_per_s.

### 2026-11-29 · Phase 0 · Lesson
model/package.py (peg-insert packaging) still reads rsl-rl 5.x tags (Train/*, Perf/*). Deferred: main stays on 5.5.2 and the mug-push sdist doesn't ship package.py. If peg insertion ever moves to 6.0, rename them (Performance/collection_time, Performance/learning_time, ...). build_metrics is duplicated in mug_push/train.py and model/package.py; that duplication is why the drift went unnoticed. Evidence: Task 3 quality review of d3e92f9.

### 2026-11-29 · Phase 1 · Lesson
SAC runs with RSL-RL's default use_cuda_graph=False. With 8 small updates per iteration the update is kernel-launch bound on an A100, which costs SAC wall-clock time in the wall-clock budget. Deferred: untested on GPU, so not turned on before the first jobs. Candidate allow-listed argument for Phase 4. Evidence: Task 5 quality review of c43280a.

### 2026-11-29 · Phase 1 · Worked well
Script mug-push-train v12 on container 0.2.0-1 (rsl-rl-lib 6.0.0): both probes pass on Viam A100s. PPO probe job 6b0c63281356d8022557bbe9: 2 iterations, 64 envs, 234.5 s. SAC probe job 6b0c6328a4f2626a3f2e0deb: 6 iterations, 64 envs, 166.5 s. Most of each is startup and kernel compile, not training.

### 2026-11-29 · Phase 1 · Needed fixing (open)
30-min SAC run, job 6b0c69ec433ba62d5d344159 (4096 envs, seed 1): stopped by the time limit at iteration 1433 (~47M env steps, ~26k steps/s), full package written, ONNX interface matches PPO's (obs [1,25] -> actions [1,6]). Gate not met: success rate fell to 0.15-0.23 at the end and the curriculum never passed difficulty 0.15. Success 0.99 at iteration 0 suggests the easiest levels are solved by random actions, so early success rate says little. Next: a 30-min paired job (6b0c7310a4f2626a3f372ae1) for a PPO reference at the same seed and time before tuning SAC. Cause: not yet known.

### 2026-11-29 · Phase 1 · Worked well
First paired job on Viam, 6b0c7310a4f2626a3f372ae1 (pair, 30 min, seed 1): both children exit 0 at the time limit, wall 2030 s each, pair.json and both packages written. The launcher, the time limit, the run record and the ONNX export all work on real hardware.

### 2026-11-29 · Phase 1 · Needed fixing (open) — false assumption
Same job, same seed and time: PPO reaches curriculum difficulty 0.85 (success 0.71, ~34M env steps); SAC stays at 0.15 (success 0.37, time-outs 0.63, ~38M env steps), repeating the solo SAC run. So the gap is SAC's settings, not the 30-minute budget. Assumption that was wrong: "RSL-RL's SAC defaults plus PPO-sized networks will learn mug push". Suspects, untested: PPO-sized (256,128,64) plain MLPs where FlashSAC uses bigger networks; num_updates/batch_size changed from the library's defaults (16 / 2048). Tuning needs SAC settings as CLI args (none exist yet), so every try is a new script version today.

### 2026-11-29 · Phase 1 · Needed fixing (partly) — SAC tuning tries 1 and 2
Script v13 (commit 82a8d73) adds --sac_network/--sac_num_updates/--sac_batch_size/--sac_lr. Two 30-min paired jobs, seed 1, one change each from the baseline:
- A residual network (FlashSAC), job 6b0c7fea433ba62d5d40d258: SAC curriculum max 0.15, success rising 0.41 -> 0.60, time-outs 0.35 (baseline 0.63). Meets the Phase 1 gate's "above zero and rising", weakly.
- B mlp (256x3) + 16 updates x 2048 batch, job 6b0c7feb433ba62d5d40d290: SAC curriculum max 0.20, success falling 0.71 -> 0.44.
PPO in the same three jobs, same seed: curriculum 0.85, 0.60, 0.80. Training isn't repeatable on GPU even with a fixed seed, so one run per algorithm can't decide anything: Phase 2's fairness rules (3+ seeds, median and range) are needed, not optional.
Next: 110-min paired timing job 6b0c8913d5872195e0dd90dd with sac_network=residual (Task 10 Step 4) to see whether SAC keeps climbing with time and whether a pair fits a 120-min job. Third tuning try held back until then.

### 2026-11-29 · Phase 1 · Worked well — gate met
110-min paired job 6b0c8913d5872195e0dd90dd (v13, seed 1, sac_network=residual): job time 114.5 min, both runs exit 0 at the time limit.
- PPO: curriculum 0.60/1.00/1.00/1.00 at 25/50/75/100% of the run, success 0.96 at the end, best checkpoint EMA 0.953 at iteration 1050.
- SAC: curriculum 0.15/0.30/0.60/0.95, success 0.71 at the end and rising, never reached full difficulty, so its package uses the last checkpoint (iteration 3768).
Phase 1 gate met: SAC learns (success above zero and rising, curriculum climbing), its ONNX matches PPO's interface, and a pair fits a 120-min job. Task decision: mug push for every phase. Default for Phases 3-4: sac_network=residual. SAC is slower per wall-clock minute, not stuck.
