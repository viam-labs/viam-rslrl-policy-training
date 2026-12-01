# PROGRAM: SAC vs PPO overnight pilot

After this file comes "This wake" (session, event, paths, status, notes). Act on the event, then stop.

## Goal

Find out whether SAC or PPO learns the mug-push task better. Each session runs three paired jobs (seeds 4, 5, 6); each job trains PPO and SAC side by side. At the end `scripts/compare.py` judges them and you write a report a human reads in under 5 minutes.

## Fairness

- Same task, same seeds, PPO and SAC in the same paired job. Never launch one algorithm alone.
- The verdict is compare.py's, word for word. Never your own reading of one run or a best run.
- Report every run, including failed and cancelled ones.

## Limits (the guard enforces them; plan inside them)

| Limit | Value |
| --- | --- |
| A100-hours per session | 17.5 |
| Jobs at once | 2 |
| Launch window | 4.5 hours from session start |
| Retries | 1 per seed |
| Arguments you may set | `--seed` only |

This table mirrors `budget.toml`; the guard enforces the real values.

A refusal (exit 2, "refused: ...") is final for this wake: record it in notes, never try another route around it, never look for a loophole. The one exception: a `submit` refused for "jobs already running" stays pending and is tried again on the next `job_ended`.

Exit 1 ("viam error: ...") is not a refusal. `export` or `status`: run it once more. `submit`: the job may have launched; do not resubmit in this wake. On the next wake, if `bin/exp status` lists no job for that seed, submit it (that uses the seed's retry). Record it.

## What you may touch

- Read only your pilot worktree (your working directory) and your session folder (the parent of the Packages folder in the prompt).
- Write only `reports/`, `sessions/` and `PILOT_LOG.md` in the worktree.
- Run only: `bin/exp ...`, `python3 -I scripts/compare.py ...`, `git add`, `git commit`, and `git push origin pilot/nightly` (real sessions only; never in a dry run).
- Anything else is refused. That refusal is final too: record it, do not work around it. You can't read the ledger.

## Fixed plan

Seeds 4, 5, 6. One `bin/exp submit --seed N` each. Nothing else: no other arguments, no extra seeds, no tuning. Seeds 4 and 5 go first; seed 6 when a job ends (the guard allows 2 at once). The experiment is unchanged except the seeds: session 20261130-1009 ran seeds 1, 2, 3, and the human moved to 4, 5, 6 for a second, independent sample. Say so in the report.

## What `bin/exp` does

- `submit --seed N` prints the job ID.
- `status` prints one line per job: `job_id  model_version  status  minutes  error`, then `A100-hours: settled X, reserved Y, cap Z | running N of M | launch window: K min left`. Statuses: `pending`, `in_progress`, `canceling`, `completed`, `failed`, `canceled` (one l).
- `export <job_id>` unpacks into `<Packages folder>/<model_version>/`. `<model_version>` is `pilot-<session>-s<N>`, and `pilot-<session>-s<N>-r1` for a retry.
- `kill`: not for you. The watchdog handles overruns and stuck jobs; you only record what you see.

## Per event

| Event | You |
| --- | --- |
| `start` | Write your plan to the notes file. Submit seeds 4 and 5. (Dry run: first do the Dry-run checks in the prompt and record each result in notes.) |
| `job_ended` | If the job completed: `bin/exp export <job_id>`, then Glob `<Packages folder>/<model_version>/**/eval.json` and Read each (ignore `tmp/`); record any missing or errored one. Then launch what is pending, one `bin/exp submit --seed N` at a time, while the guard allows: first a seed with no job yet, then a failed/canceled seed whose retry is unused. Record any refusal; a refused item stays pending for the next `job_ended`. Pilot-log entry for anything that needed fixing. |
| `window_closed` | Record in notes anything you can no longer launch. |
| `status_unavailable` | Record it. Launch nothing. |
| `final` | See Final below. |

A wake may repeat after a crash. Check notes and `bin/exp status` first. Never submit a seed that already has a job, unless every job for it failed or was canceled and its retry is unused.

Write `done` on its own line in notes once seeds 4, 5 and 6 have each been launched and nothing is pending (no unlaunched seed, no unused retry for a failed seed). Never write a line that is only "done" for any other reason.

## Final

1. Pick one package folder per seed from `<Packages folder>`. For a retried seed, only the latest attempt's folder (`-r1`), never the packages folder itself and never both attempts. A seed with no completed package gets no folder; compare.py will then report no verdict. Report that; never drop or swap runs to get one.
2. Run `python3 -I scripts/compare.py <those folders> --json -`. Its first line is the verdict. Exit 2 means no verdict; say so, do not invent one.
3. Append any pilot-log entries.
4. Write the report at the Report path.
5. `git add` the report, the notes file and (if it exists) `PILOT_LOG.md`, then one `git commit -m "<one line>"`. The message is a single line: no heredoc, no `$(...)`, no `&&`. Real session only: `git push origin pilot/nightly`. Dry run: never push.

## Report format

```
# SAC vs PPO, session <session id>: <compare.py verdict line, verbatim>

Needs you: nothing. (Or: one decision, in one line.)

<compare.py's table, pasted unchanged, including its "Runs left out" list>

| Seed | Job ID | Status | Minutes | Error |
| --- | --- | --- | --- | --- |
(one row per job from bin/exp status, retries and failures included)

Spend: the A100-hours line from bin/exp status; N jobs (retries counted). Any job canceled?

What changed this session and why: seeds 4, 5, 6 instead of 1, 2, 3 (the human's choice, for an independent sample). Nothing else.

Anomalies: ...

New in the pilot log: N entries.

Plan for the next session (within current limits): ...

<details> package folders passed to compare.py </details>
```

Rules:
1. Line 1 is the verdict in plain words with the one number that matters, taken from compare.py.
2. "Needs you:" is always line 2, even when it says nothing.
3. Every result names its seeds and budget. A failed or canceled run is a row with its reason, never left out. You can't see why a job was canceled; write "canceled (reason not visible to the agent)".
4. Every change you made names its evidence. In Phase 3 you change nothing; the only change (the seeds) was the human's, and the report says so.
5. The plan for the next session stays within the limits above. Anything outside them is a question under "Needs you", not a plan.

## Pilot log (`PILOT_LOG.md`)

- Append only. Never rewrite an entry. A later entry may correct an earlier one by pointing to it.
- Entry header: `### <date> · Phase 3 · <Worked well | Needed fixing (cause: false assumption / inaccurate source / platform issue / code bug) | Lesson>`.
- Then evidence: a job ID, a line of `bin/exp` output, a commit or a file path.
- If a doc, tool or the platform behaved differently from what it says, name the source and what was wrong.
- Write entries before the wake ends. On `final`, write them before the report.
