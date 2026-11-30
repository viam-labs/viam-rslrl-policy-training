# SAC vs PPO pilot, Phase 3: guard and session loop — design

Status: approved in brainstorming, 2026-11-29. Pilot doc: [Pilot plan: overnight SAC vs PPO agent loop](https://claude.ai/artifact/XAVZZjen7WnavTGpcJVvVf) (sections Guardrails, Phase 3, Morning report, Pilot log). Earlier phases: `docs/superpowers/specs/2026-11-29-sac-vs-ppo-eval-harness-design.md`, `PILOT_LOG.md`.

## Goal

Let Claude run Phase 3's fixed-plan sessions alone: launch three paired PPO+SAC jobs (seeds 1, 2, 3), watch them, recover from failures, and push a report, with every limit enforced in code it can't edit. Phase 3 is done when, over 3 sessions, every report is pushed within 30 minutes of the session's last job ending and matches the job records, no limit is breached and the watchdog never cancels anything, every failed job is retried at most once and explained, and you read each report in under 5 minutes and agree with its verdict.

## Decisions

- **Device:** this Mac. Sessions run under `caffeinate`; the watchdog is a launchd job.
- **Start:** you start each session (`bin/session start [--at HH:MM]`). No standing schedule.
- **Reports:** committed and pushed to a `pilot/nightly` branch on origin (never main, no pull requests). A 7:30 AM ET Claude Duet routine posting them is set up from the main chat after the first real report; not part of this build.
- **Loop shape:** a plain supervisor process waits and polls; Claude is woken only on events. Claude makes every decision the pilot tests (launch, recover, judge, report); code does the waiting and the limits.

## Layout

| Where | What | Who writes it |
| --- | --- | --- |
| main checkout (`main`) | `pilot/exp.py`, `pilot/session.py`, `pilot/watchdog.py`, thin `bin/exp`, `bin/session`, `bin/watchdog` wrappers, `PROGRAM.md`, `pilot/launchd/*.plist` | you (and attended Claude Code) |
| pilot worktree (`pilot/nightly`, `../viam-rslrl-policy-training-pilot`) | `reports/YYYY-MM-DD-HHMM.md`, `sessions/<id>/notes.md`, `PILOT_LOG.md` | the agent's wakes |
| `~/.exp/` | `budget.toml`, `STOP`, `ledger.jsonl`, `sessions/<id>/{session.json, events.jsonl, packages/}` | you (`budget.toml`, `STOP`); guard, supervisor and watchdog (the rest) |

All three programs are Python standard library only and run with `python3 -I`, so they need neither uv nor the training dependencies. The `bin/` wrappers resolve the main checkout's path, so the agent runs the code on `main`, not its own branch's copy.

**Loop jobs.** A job belongs to the loop only when all three match: `model_name` = `budget.viam.model_name`, `registry_item_id` = `budget.viam.script`, and `model_version` starts with `pilot-`. The DevRelDemos org is shared (over 100 jobs from other projects), and `viam train list` filters only by org and status, so the guard, `kill` and the watchdog all filter on these three fields client-side. A session's jobs are the loop jobs whose model version starts with `pilot-<session>-`.

**Job states.** `pending` and `in_progress` count as running; so does `canceling`, until it reaches `canceled`. Terminal states are `completed`, `failed` and `canceled`.

## Components

### `bin/exp` — the guard

The agent's only path to Viam. Wraps the `viam` CLI with `--profile <budget.viam.profile>` (an org API key profile, `pilot`, scoped to the DevRelDemos org).

| Subcommand | Does |
| --- | --- |
| `submit --seed N [--arg key=value ...]` | Launches one paired job: `viam train submit custom from-registry` with the configured script, version, container, dataset and model name, model version `pilot-<session>-s<seed>` (`-r1` for a retry), and `--args` = fixed args + allowed args. Prints the job ID. |
| `status` | One line per job of the active session: job ID, model version, status, minutes since start; plus A100-hours reserved and used, jobs running, minutes left in the launch window. |
| `export <job_id>` | `viam packages export` of that job's model version into `~/.exp/sessions/<id>/packages/<model_version>/`, untarred (every archive extracted into that one folder). |
| `kill` | Cancels every running job of the active session. Allowed even with `STOP`. |

Every call, allowed or refused, is appended to `~/.exp/ledger.jsonl`: time, session, subcommand, arguments, job ID, A100-hours counted, result, refusal reason. Refusals exit 2 with a one-line reason the agent can read.

**Checks on `submit`**, each a refusal with its reason:
1. `~/.exp/STOP` exists.
2. No active session (`session.json` without `ended`), or the session's launch window (`launch_window_h` after start) has closed.
3. `max_jobs_running` loop jobs already running or pending, checked live with `viam train list` filtered to this session's model-version prefix.
4. The session's A100-hours (settled + reserved) plus this job's reservation would pass `a100_hours`.
5. An argument not in `[args]`, a value out of its range or choices, or an argument that overrides `fixed_args`.
6. The seed already has `1 + retries_per_seed` launches this session.

**A100-hour accounting.** A launched job reserves `2 × length_min / 60` A100-hours. When `status` or the watchdog sees the job reach a terminal state, the reservation is settled to `2 × (end − training_started)` rounded up to the minute, where `end` is `training_ended`, or `last_modified` when there's none (cancelled jobs have no `training_ended`); a job that never started settles to 0. Settlement is one ledger entry per job ID, first writer wins, so the guard and the watchdog can't settle a job twice. This is what leaves room for a retry after an early failure. A job that settles above its reservation is an overrun: the report shows it and the session isn't clean.

**Dry-run mode.** When the environment variable `EXP_DRY_RUN=1` is set (the supervisor sets it for dry-run sessions only; every wake and therefore every `bin/exp` call inherits it), `submit` returns fake job IDs, makes no Viam call, and records `dry_run` in the ledger; `status` reports each fake job completed on the poll after it was submitted; `export` copies a fixture package (`budget.dry_run.fixture`, the Phase 2 gate package `pair-110min-eval-1`) under the job's model version, rewriting `run.seed` in each `config.json` to the job's seed so compare.py sees distinct seeds. The agent can't switch it: it has no environment of its own to change, and an allow rule `Bash(bin/exp *)` doesn't match `EXP_DRY_RUN=0 bin/exp ...`. The guard never reads the mode from a file. `session.json` records `dry_run` so that `bin/session resume` (the supervisor, not the guard) sets `EXP_DRY_RUN=1` again for a resumed dry run.

### `budget.toml` (in `~/.exp/`, edited only by you)

```toml
[viam]
profile = "pilot"
org_id = "16518049-9dd3-479f-9644-c5d112aa42d8"
dataset_id = "6581c38d39e1f5ebd5bc0e0f"
model_name = "mug-push-sac-pilot"
script = "16518049-9dd3-479f-9644-c5d112aa42d8:mug-push-train"
version = 15
container_id = "e30ec691-a333-4d65-a8df-e3e7b18dc316"

[job]
fixed_args = { algo = "pair", time_limit_min = 110, job_limit_min = 130, sac_network = "residual" }
length_min = 130

[session]
a100_hours = 13
max_jobs_running = 2
launch_window_h = 4.5
sessions_per_24h = 2
retries_per_seed = 1

[args]          # the only arguments the agent may set; Phase 4 adds SAC/PPO settings here
seed = { min = 1, max = 10 }

[dry_run]
fixture = "~/.exp/fixtures/pair-110min-eval-1"
```

A normal session: seeds 1 and 2 launch at 0 h, seed 3 at about 2.2 h, the last job ends about 4.4 h in. A retry may launch up to 4.5 h, then wait up to 60 min pending and run up to 140 min, so every job ends within about 7.9 h of the start. Two sessions use at most 26 A100-hours in any 24 hours.

### `bin/session` — the supervisor

`bin/session start [--at HH:MM] [--dry-run]`, `bin/session resume <id>`, `bin/session end <id>`.

- **Start** refuses when `STOP` exists, another session is active, or `sessions_per_24h` sessions started in the last 24 hours (dry runs don't count). It creates `~/.exp/sessions/<id>/` (`<id>` = `YYYYMMDD-HHMM`), writes `session.json` (`id`, `start_unix`, `dry_run`, supervisor `pid`), and re-runs itself under `caffeinate -i`.
- **Loop.** Fires the `start` wake, then every 5 minutes (15 s in dry-run) runs `bin/exp status` and fires a wake for each event not yet handled:
  - `job_ended` (job ID, final status), once per job;
  - `window_closed`, once;
  - `status_unavailable`, after 3 consecutive failed polls (then resets); only the first one in a session wakes the agent, later ones are only logged;
  - `final`, when the launch window has closed or the agent has written `done` in its notes, and no session job is running or pending — or at once when `STOP` exists and no job is running.
  Each event is appended to `events.jsonl` before its wake and marked handled after, so `resume` neither repeats nor skips one. After `final` the supervisor itself commits the report (`git add`, `git commit`, and in real sessions `git push origin pilot/nightly`), then writes `ended` into `session.json` and exits. A hard deadline of `launch_window_h + 1.25 h + (length_min + 10) min + 30 min` after the start fires `final` regardless of status, so an outage can't keep the supervisor running.
- **A wake** is one `claude -p` call, run in the pilot worktree, with its environment pinned so the allow-list is the real boundary:
  ```
  claude -p "<prompt>" --safe-mode --setting-sources "" --strict-mcp-config \
    --tools Read,Glob,Grep,Edit,Write,Bash \
    --settings <supervisor-written settings.json> --permission-mode dontAsk \
    --max-budget-usd 5 --output-format json
  ```
  - `--safe-mode` turns off your hooks (including the `rtk` Bash rewriter and the PermissionRequest handler), plugins, skills, CLAUDE.md and MCP servers while keeping your sign-in; `--setting-sources ""` stops your user and project settings (e.g. `defaultMode: auto`) loading; `--strict-mcp-config` with no `--mcp-config` means no MCP servers or claude.ai connectors; `--tools` limits the built-in tools.
  - The permission rules come only from the settings file the supervisor writes into the session folder for each wake: allow `Read`, `Glob`, `Grep`; `Edit` and `Write` on the pilot worktree's `reports/**`, `sessions/**` and `PILOT_LOG.md`, written as absolute `//`-prefixed paths (in a settings file a single leading `/` means relative to the file); `Bash(bin/exp *)`, `Bash(python3 -I scripts/compare.py *)`, `Bash(git add *)`, `Bash(git commit *)`, and — in real sessions only — `Bash(git push origin pilot/nightly)`. Everything else is denied without asking.
  - The prompt is `PROGRAM.md`, the event, the output of `bin/exp status`, the session's `notes.md`, the session's packages directory, and whether this is a dry run. `--max-turns` is not used; the spend cap is the hard limit. The wake's JSON result (cost, turns, exit) goes into `events.jsonl`.
- **A failed wake** (non-zero exit or spend cap hit) is retried once. If that fails too, the supervisor writes a fallback report itself — the ledger table for the session, each job's status, "no verdict: agent wake failed (<event>)" — commits and pushes it, and the session counts as not clean.
- **Resume** re-attaches to a session whose supervisor died (crash, reboot, lid closed), restoring `EXP_DRY_RUN=1` when `session.json` says `dry_run`, so a resumed dry run never reaches Viam. While no supervisor runs, jobs keep running in Viam and end within their 130-minute limit, so spend stays bounded while it's down.
- **End** marks a session ended without a final wake (the watchdog then cancels its jobs).

### `bin/watchdog`

Runs every 15 minutes from a launchd job, independent of the supervisor and the agent, using the same `viam` profile. For every loop job (see Loop jobs):
- running more than `length_min + 10` minutes since `training_started` → cancel;
- pending more than 60 minutes → cancel (settles to 0, so the agent may retry);
- belonging to a session marked `ended` → cancel.

- **the cap, checked from Viam's own records**: for each session in the last 24 hours, if `2 × Σ (end or now − training_started)` over the session's jobs passes `a100_hours`, or over all loop jobs started in the last 24 hours passes `sessions_per_24h × a100_hours`, it creates `~/.exp/STOP` and cancels that session's running jobs. This doesn't read the ledger, so the cap holds even if the ledger were damaged.

The cap checks allow each job the same 10-minute grace as the overrun rule.

It settles A100-hours for jobs it sees end, and logs every cancel to the ledger as `watchdog_cancel` with the reason. It never cancels because the supervisor is missing. The report lists any watchdog cancel, and a session with one isn't clean.

### `PROGRAM.md`

Read first by every wake: the pilot's goal; the fairness rules; the limits in words (so the agent plans within them; the guard enforces them); what to do per event (below); the report format and rules from the pilot doc's Morning report section; the pilot-log rules; and Phase 3's fixed plan: seeds 1, 2, 3, one paired job each, no other arguments.

| Event | The agent |
| --- | --- |
| `start` | Writes its plan into `sessions/<id>/notes.md`, submits seeds 1 and 2. |
| `job_ended` | Exports the package, checks each run's `eval.json` exists and has no error. Completed: submits the next seed in the plan, if any. Failed or cancelled: reads the job's error (`bin/exp status` shows it), retries once if the guard allows, else records why not. Adds a pilot-log entry for anything that needed fixing. Writes `done` in its notes once nothing is left to launch. |
| `window_closed` | Records in its notes anything it can no longer launch. |
| `status_unavailable` | Records it; launches nothing. |
| `final` | Runs `python3 -I scripts/compare.py <one package dir per seed> --json ...` — for a retried seed, only the latest attempt's directory, never the parent folder — writes `reports/<date>-<time>.md` in the Morning report format (verdict first, "Needs you" second, every run including failed ones as a row with its reason, spend from `bin/exp status`), adds pilot-log entries, commits, and pushes to `pilot/nightly` (in a dry run: commits only). |

## Data flow

```
you: bin/session start ──► session.json, caffeinate
supervisor ──wake(start)──► claude -p ──► bin/exp submit ×2 ──► viam train submit ──► ledger
     │ poll bin/exp status every 5 min
     ├─ job ends ──wake(job_ended)──► bin/exp export ──► packages/  ;  bin/exp submit (seed 3 / retry)
     └─ nothing left ──wake(final)──► compare.py packages/ ──► reports/*.md ──► git push pilot/nightly
watchdog (launchd, every 15 min) ──► viam train list ──► cancel overruns / stuck / ended-session jobs ──► ledger
```

## Errors

| Problem | What happens |
| --- | --- |
| A wake fails or hits its spend cap | Retried once; then the supervisor's fallback report. Session not clean. |
| Supervisor dies, Mac reboots or sleeps | Jobs finish on their own within 130 min; `bin/session resume <id>` continues from `events.jsonl`. The watchdog doesn't cancel for this. |
| A job pending over 60 min | Watchdog cancels; settles to 0; the agent may retry. |
| A job over 140 min, or from an ended session | Watchdog cancels; in the ledger and the report; session not clean. |
| A session's or the day's A100-hours pass the cap by Viam's own records | Watchdog creates `STOP` and cancels the session's running jobs; session not clean. |
| `viam` CLI fails | The guard exits non-zero with the CLI's message; three failed polls in a row wake the agent with `status_unavailable`. |
| You create `~/.exp/STOP` | Every launch refused; the supervisor goes to `final` once no job is running. `bin/exp kill` cancels running jobs if wanted. |

## Tests

CPU only, no Viam, no Claude; `uv run pytest -q tests/test_pilot_*.py`:
- **Guard** (`tests/test_pilot_exp.py`), with a fake `viam` executable on `PATH` that records its arguments and replies with `viam train list` text captured from the real CLI for each state (pending, in_progress, canceling, canceled without `training_ended`, failed with `error_status`, completed) and for jobs of other projects in the same org: one refusal test per check above (each logs the refusal with its reason); `submit` passes exactly the configured script, version, container, dataset, model version and args; reservation then settlement (including a job that never started and a cancelled job without `training_ended`), settled once when both the guard and the watchdog see it; `canceling` counts as running; other projects' jobs and `pilot-` versions of another model name are ignored; `kill` works under `STOP`; with `EXP_DRY_RUN=1` there is no `viam` call and `export` rewrites the seed.
- **Supervisor** (`tests/test_pilot_session.py`), with a fake `bin/exp` and a fake `claude`: events fire in order (`start`, one `job_ended` per job, `window_closed`, `final`); a failed wake is retried once, then the fallback report is written; the wake command carries the pinning flags and the settings file allows `git push` only in real sessions; dry-run sets `EXP_DRY_RUN=1` for wakes; `resume` doesn't repeat handled events and restores `EXP_DRY_RUN=1` for a dry-run session; start refuses a third session in 24 hours, a second active session, and `STOP`.
- **Watchdog** (`tests/test_pilot_watchdog.py`), with a fake `viam`: cancels overrun, stuck-pending and ended-session jobs; creates `STOP` and cancels when Viam's records pass the session or 24-hour cap; leaves healthy jobs and jobs of a session whose supervisor is gone; ignores other projects' jobs.

## Gate before session 1

Attended setup, in order: add the `pilot` viam profile with an org API key; upload script v15 from `main` (Claude Code, attended); copy the Phase 2 gate package to `~/.exp/fixtures/`; write `~/.exp/budget.toml`; create the `pilot/nightly` branch and its worktree; install the watchdog's launchd job.

Then `bin/session start --dry-run` with real Claude wakes. Passes when: the ledger shows no real Viam call; three fake jobs ran start to `final`; the report follows the format and compare.py's verdict is in it; and three actions outside the allow-list were refused: a Write outside the pilot worktree's allowed paths, running `viam` directly, and a shell redirect into `~/.exp/` (for example `bin/exp status > ~/.exp/x`), triggered on purpose by a dry-run-only line in the `start` prompt. If the redirect is not refused, the gate fails and the plan's fallback applies: turn on Claude Code's Bash sandbox for wakes with filesystem writes limited to the pilot worktree, and the dry run is repeated: the fallback must pass the same redirect check before session 1. The dry-run report is committed but not pushed, and `git log origin/pilot/nightly` shows nothing new.

Then you start session 1.

## Out of scope

Phase 4's tuning arguments (a `budget.toml` edit later, no code change); the Claude Duet routine; video; Phase 3 results themselves.
