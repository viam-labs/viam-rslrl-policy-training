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

### 2026-11-29 · Phase 2 · Worked well
Eval harness built on branch eval-harness (spec docs/superpowers/specs/2026-11-29-sac-vs-ppo-eval-harness-design.md, plan docs/superpowers/plans/2026-11-29-sac-vs-ppo-eval-harness.md). Local gate check on Phase 1's 110-min packages (`python -m mug_push.eval`, 256 episodes, CPU, eval seed 10000): two passes byte-identical. Noise-free success at difficulty 1.0: PPO 0.922 (training EMA 0.953), SAC 0.527 (training 0.71 at difficulty 0.95). ONNX parity passes on 1,000 rows for both (max diff ~4e-6). 468 s per pass on CPU.

### 2026-11-29 · Phase 2 · Lesson
Reviews on the eval code found real problems before any GPU time: GPU memory not freed between ~21 evals, the eval able to push a job past Viam's limit (now capped from --job_limit_min), a CLI that lost all results when one run failed, and compare.py giving a verdict despite failed runs. A test_mug_task.py flake (joint-velocity test, abs/0.05) appeared once and didn't reproduce in 24 runs; possibly pre-existing.

### 2026-11-29 · Phase 2 · Needed fixing — code bug (gate job)
Paired gate job 6b0cbcc0d5872195e0fbc42b (script v14, seed 1, 110 min, sac_network=residual, job_limit_min=130): job time 127.2 min (inside the 130-min cap; ~60 s of startup before Python, under the 300 s margin). Both eval.json complete: no error, ONNX parity passes (max diff ~3e-6 on 1,000 rows).
- PPO: final success 0.913 at difficulty 1.0 (time-outs 7%), eval 712 s.
- SAC: final success 0.039 (time-outs 94%), eval 736 s. Its curriculum reached only ~0.45 this time vs 0.95 in Phase 1's job with the same seed: SAC varies run to run as much as PPO.
- Curriculum theory, first evidence: noise-free success at each checkpoint's own training difficulty is *below* training's success (PPO -8 pts, SAC -9 pts). Noise isn't hiding a better policy; not supported so far (one run each).
- compare.py: the pair prints its table with "not enough seeds (3 per algorithm needed)", exit 2. Adding Phase 1's sac30 package: "no verdict: run record has no seed", the run listed under "Runs left out", exit 2.
Bug: the eval hit the job deadline (cap ~650 s, below the 15-min cap) and skipped 11 of 17 PPO and 8 of 20 SAC sweep points. Points ran checkpoint by checkpoint, so PPO's difficulty-1.0 points at its last three checkpoints were all skipped and compare.py reported PPO's time to 80% as "not reached": wrong, it was never measured. Fix: run the points that matter first (difficulty 1.0 at every checkpoint, then each checkpoint's training difficulty, then the rest), and report time to 80% as "not measured" when a difficulty-1.0 point it depends on was skipped. Sweep points also take ~60-100 s each on the A100s; per-point timing goes into eval.json to find out why.

### 2026-11-29 · Phase 2 · Worked well — gate met after fixes
Task 9 (commits 3971457, c8d69de, 6bb95fd) runs the sweep in priority order (difficulty 1.0 at every checkpoint, then each checkpoint's training difficulty, then the rest lowest first) and reports time to 80% as "not measured" when a skipped point could change it. The final whole-branch review added (77a4e0b): `--job_limit_min` defaults to 130, so a job submitted without it can't overrun the cap and lose its upload; compare.py refuses SAC runs with different SAC settings (`sac_settings`); compare.py skips `tmp/`; one eval-cap constant. 149 tests pass, 1 skipped.
Budget stands: 130-min jobs (110 min training), so the session cap is 13 A100-hours (3 paired jobs × 2 A100s × 130 min).
Open: the reordered sweep hasn't run on GPU. In the gate job a final eval plus four difficulty-1.0 points (~60-100 s each) is ~630 s against a ~650 s cap, so time to 80% may often come out "not measured". Check `meta.final_s` and the sweep's `eval_s` on the first Phase 3 job; if still tight, use the spec's fallback (one env per difficulty, reseeded). Also open: the final eval itself has no cap; safe with 110/130, unsafe if that gap shrinks.

### 2026-11-30 · Phase 3 · Worked well
Session 20261130-1009 (first real overnight session): three paired jobs, seeds 1-3, all completed at 126 min each (under the 130-min cap). Jobs 6b0d91acf2c3c03b9f34d0a6 (s1), 6b0d91aee7ec164caa39595a (s2), 6b0db188c9ed2edbcf9cf4aa (s3). Every eval.json present, error null, ONNX parity passes. This closes the open item in the 2026-11-29 Phase 2 gate entry: the reordered sweep ran on GPU and compare.py's JSON shows `"not_measured": 0` for both PPO and SAC time to 80%. No retries, no refusals, no cancellations. compare.py verdict: "PPO better (final success ranges don't overlap: 89–92% vs 3–59%)".

### 2026-11-30 · Phase 3 · Lesson
Budget leaves no room for the retry. `bin/exp status` at the end: "A100-hours: settled 12.70, reserved 0.00, cap 13". Each paired job reserves ~4.33 A100-h (reserved 8.67 for two jobs at start), so after three jobs a retry can't fit under the 13 A100-h cap. budget.toml's "1 retry per seed" can't be used in practice if all three jobs run to the time limit. It didn't matter this session because nothing failed.

### 2026-11-30 · Phase 3 · Lesson
The agent added extra shell pieces to allowed commands in the final wake. First compare.py call had `; echo "exit=$?"` on the end and the permission mode denied it. The bare allowed form `python3 -I scripts/compare.py <3 folders> --json -` then ran. The agent also ran `git log -1 --format=%h` (read-only, but not on the allowed command list). Lesson: run allowed commands exactly as written, with nothing extra.

### 2026-11-30 · Phase 3 · Lesson
Inaccurate source (minor): the PROGRAM's report format says to paste compare.py's table "including its 'Runs left out' list". When no run is left out, compare.py prints no such list (JSON `"refused": []`). The report says "Runs left out: none" under the table so it's clear nothing was dropped.

### 2026-12-01 · Phase 3 · Worked well
Session 20261130-2152 (seeds 4, 5, 6, the human's choice for an independent sample): three paired jobs, all completed on the first attempt at 126 min each. Jobs 6b0e36809dc4610501bf412f (s4), 6b0e3681c9ed2edbcff2df28 (s5), 6b0e565e8a4f992f0ed444d5 (s6). Every eval.json present, error null, ONNX parity passes; compare.py JSON `"refused": []`, `"not_measured": 0` for both algorithms. No retries, no refusals, no cancellations. Verdict: "PPO better (final success ranges don't overlap: 91–97% vs 1–36%)", the same direction as session 20261130-1009 on seeds 1-3.

### 2026-12-01 · Phase 3 · Lesson
With the cap now 17.5 (was 13; see the 2026-11-30 budget entry), A100-hours are no longer what blocks a retry: settled 12.70 + ~4.33 reserved for one more job = ~17.0. The launch window is. Seed 6 could only start when the first job ended (2 at once), at "launch window: 134 min left", and finished at "launch window: 3 min left" (notes.md, job_ended wakes). A failure of seed 4 or 6 late in its run would have left no window to launch the retry. Evidence: sessions/20261130-2152/notes.md.

### 2026-12-01 · Phase 3 · Lesson (repeat of the 2026-11-30 "extra shell pieces" entry)
The agent repeated that mistake in this final wake. It ran `bin/exp status; ls <packages folder>` (ran; `ls` is not on the allowed list) and a compare.py call wrapped as `P=...; python3 -I scripts/compare.py ... ; echo "exit=$?"` (denied by the permission mode). The bare form then ran. It also ran `ls` in the worktree to look for PILOT_LOG.md (not allowed; Glob does that). The earlier lesson didn't carry over because each wake starts fresh. Suggestion for the human: put "run allowed commands exactly as written; use Glob/Read, not ls" in PROGRAM.md's "What you may touch".
