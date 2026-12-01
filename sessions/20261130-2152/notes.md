# Session 20261130-2152 notes

## Plan (start wake)
- Real session (not dry run). Seeds 4, 5, 6 (human's choice: independent sample after session 20261130-1009 ran seeds 1, 2, 3). Nothing else changed.
- Status at start: A100-hours settled 0.00, reserved 0.00, cap 17.5 | running 0 of 2 | launch window 270 min left. No jobs exist.
- Submit seed 4 and seed 5 now (2 jobs at once max). Seed 6 pending until the first job_ended.
- On job_ended: export completed job, read eval.json files, then submit seed 6 (or a retry for a failed/canceled seed, 1 retry per seed).
- On final: compare.py on one package folder per seed, report, commit, push origin pilot/nightly.

## Log
- start: submitted seed 4 -> job 6b0e36809dc4610501bf412f (pilot-20261130-2152-s4)
- start: submitted seed 5 -> job 6b0e3681c9ed2edbcff2df28 (pilot-20261130-2152-s5)
- start: status after submit: both pending; "A100-hours: settled 0.00, reserved 8.67, cap 17.5 | running 2 of 2 | launch window: 270 min left"
- Pending: seed 6 (submit on next job_ended). No refusals, no errors.
- job_ended (seed 5, job 6b0e3681c9ed2edbcff2df28, completed, 126 min): exported to packages/pilot-20261130-2152-s5. eval.json present for ppo/ and sac/, both error null, onnx parity pass. Final success at difficulty 1.0 (1024 episodes): ppo 0.9111, sac 0.3604 (raw per-run numbers only; the verdict is compare.py's at final).
- job_ended: submitted seed 6 -> job 6b0e565e8a4f992f0ed444d5 (pilot-20261130-2152-s6). No refusal.
- job_ended: status after submit: s6 pending, s5 completed 126, s4 in_progress 117; "A100-hours: settled 4.23, reserved 8.67, cap 17.5 | running 2 of 2 | launch window: 134 min left"
- Seeds 4, 5, 6 all launched; no failed/canceled seed; nothing pending. Seed 4 still running (if it fails or is canceled, its retry becomes pending again).
done
- job_ended (seed 4, job 6b0e36809dc4610501bf412f, completed, 126 min): exported to packages/pilot-20261130-2152-s4. eval.json present for ppo/ and sac/, both error null, onnx parity pass. Final success at difficulty 1.0 (1024 episodes): ppo 0.9668, sac 0.2061 (raw per-run numbers only; the verdict is compare.py's at final). SAC sweep never reached train_difficulty 1.0 (curriculum topped out at 0.8); time_to_80 null for sac, iteration 900 for ppo.
- job_ended: status this wake: s6 in_progress 6, s5 completed 126, s4 completed 126; "A100-hours: settled 8.47, reserved 4.33, cap 17.5 | running 1 of 2 | launch window: 124 min left"
- Nothing pending (seeds 4, 5, 6 all launched, none failed/canceled), so nothing submitted. No refusals, no errors. Waiting on seed 6 (job 6b0e565e8a4f992f0ed444d5).
- job_ended (seed 6, job 6b0e565e8a4f992f0ed444d5, completed, 126 min): exported to packages/pilot-20261130-2152-s6. eval.json present for ppo/ and sac/, both error null, onnx parity pass. Final success at difficulty 1.0 (1024 episodes): ppo 0.959, sac 0.0059 (raw per-run numbers only; the verdict is compare.py's at final). SAC curriculum only reached train_difficulty 0.3 (963/1024 final episodes timed out); time_to_80 null for sac, iteration 750 for ppo.
- job_ended: status this wake: s6 completed 126, s5 completed 126, s4 completed 126; "A100-hours: settled 12.70, reserved 0.00, cap 17.5 | running 0 of 2 | launch window: 3 min left"
- Nothing pending (all three seeds completed on first attempt, no retries used), so nothing submitted. No refusals, no errors. Next: final event (compare.py on s4, s5, s6 folders).
- final: status unchanged (all 3 completed 126; "A100-hours: settled 12.70, reserved 0.00, cap 17.5 | running 0 of 2 | launch window: 2 min left"). compare.py on s4, s5, s6 folders: "PPO better (final success ranges don't overlap: 91–97% vs 1–36%)", refused []. A wrapped compare.py call (`P=...; ...; echo`) was denied by the permission mode; the bare form ran. 3 pilot-log entries appended. Report written to reports/2026-11-30-2152.md.
