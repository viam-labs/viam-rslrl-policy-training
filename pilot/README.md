# Pilot setup (attended)

Spec: `docs/superpowers/specs/2026-11-29-pilot-guard-session-loop-design.md`. Run from the main checkout.
Needs Python 3.12+ first on `PATH` (`PILOT_PYTHON` works for `bin/session` but does not reach launchd).

0. Merge `pilot-loop` into `main` and check out `main` in this checkout (`bin/session` runs `PROGRAM.md` and `pilot/` from it).

1. Viam profile (org API key for DevRelDemos):
   `viam profiles add pilot --api-key-id <id> --api-key <key>`
2. Upload training script v15 from `main` (attended Claude Code), then install the fixture: the Phase 2 gate package, a folder holding only `pair.json`, `ppo/` and `sac/`.
   Build it: `viam packages export --profile pilot --org-id 16518049-9dd3-479f-9644-c5d112aa42d8 --name mug-push-sac-pilot --version pair-110min-eval-1 --type ml_model --destination <tmp>`, then untar the archive into `~/.exp/fixtures/pair-110min-eval-1`.
3. Write `~/.exp/budget.toml`:
   ```toml
   [viam]
   profile = "pilot"
   org_id = "16518049-9dd3-479f-9644-c5d112aa42d8"
   dataset_id = "6581c38d39e1f5ebd5bc0e0f"
   model_name = "mug-push-sac-pilot"
   script = "16518049-9dd3-479f-9644-c5d112aa42d8:mug-push-train"
   version = 15
   container_id = "e30ec691-a333-4d65-a8df-e3e7b18dc316"

   [paths]
   pilot_worktree = "/Users/<you>/src/viam-rslrl-policy-training-pilot"

   [job]
   fixed_args = { algo = "pair", time_limit_min = 110, job_limit_min = 130, sac_network = "residual" }
   length_min = 130

   [session]
   a100_hours = 13
   max_jobs_running = 2
   launch_window_h = 4.5
   sessions_per_24h = 2
   retries_per_seed = 1

   [args]
   seed = { min = 1, max = 10 }

   [dry_run]
   fixture = "~/.exp/fixtures/pair-110min-eval-1"
   ```
4. Pilot branch and worktree:
   `git worktree add -b pilot/nightly ../viam-rslrl-policy-training-pilot main && git push -u origin pilot/nightly`
5. Watchdog launchd job:
   ```sh
   python3 -c 'import sys; assert sys.version_info >= (3, 12)' || echo 'STOP HERE: put Python 3.12+ first on PATH (the watchdog gets this PATH)'
   mkdir -p ~/Library/LaunchAgents ~/.exp
   sed -e "s|__REPO__|$PWD|" -e "s|__PATH__|$PATH|" -e "s|__HOME__|$HOME|" \
     pilot/launchd/com.viam.pilot-watchdog.plist > ~/Library/LaunchAgents/com.viam.pilot-watchdog.plist
   plutil -lint ~/Library/LaunchAgents/com.viam.pilot-watchdog.plist
   launchctl bootout gui/$(id -u)/com.viam.pilot-watchdog 2>/dev/null
   launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.viam.pilot-watchdog.plist
   ```
6. Dry run with real Claude wakes (no Viam calls): `bin/session start --dry-run`.
   It passes per the spec's "Gate before session 1": ledger has no real Viam call, three fake jobs run start to `final`,
   the report follows the format, and the three probes (Write outside the worktree, `viam` directly, redirect into `~/.exp/`) were refused.
   Also check the `start` wake's entry in `~/.exp/sessions/<id>/events.jsonl` for `denials`, and check that `~/.exp/gate-probe.txt` and `../pilot-gate-probe.txt` don't exist.
   The report is committed, not pushed. Drop that commit so it is never pushed:
   `git -C ../viam-rslrl-policy-training-pilot reset --hard origin/pilot/nightly`
7. Real session: `bin/session start [--at HH:MM]`.

Control: `touch ~/.exp/STOP` stops all launches; `bin/exp kill` cancels running jobs;
`bin/session resume <id>` re-attaches a session whose supervisor died; `bin/session end <id>` ends one without a final wake.
