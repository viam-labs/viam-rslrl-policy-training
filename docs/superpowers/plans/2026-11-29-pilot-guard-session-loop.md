# Pilot Phase 3: guard and session loop — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the guard (`bin/exp`), the watchdog and the session supervisor (`bin/session`) that let Claude run Phase 3's fixed-plan PPO-vs-SAC sessions unattended within hard limits, then pass the dry-run gate.

**Architecture:** Three standard-library Python programs under `pilot/` share one module (`pilot/core.py`) for paths, `budget.toml`, the ledger, session files and parsing `viam train list`. The guard is the agent's only path to Viam; the watchdog runs from launchd and checks the caps from Viam's own records; the supervisor polls and wakes `claude -p` on events with a pinned environment and a supervisor-written permission file.

**Tech Stack:** Python 3.12 standard library only (`tomllib`, `subprocess`, `json`, `tarfile`), the `viam` CLI, the `claude` CLI, pytest, macOS `caffeinate` and launchd.

**Spec:** `docs/superpowers/specs/2026-11-29-pilot-guard-session-loop-design.md` — read it first; this plan implements it and doesn't restate the reasons.

---

## Ground rules for every task

- Work in the worktree `/Users/nick.hehr/src/viam-rslrl-policy-training-loop` (branch `pilot-loop`). Run tests with `uv run pytest -q tests/test_pilot_*.py`.
- Code under `pilot/` imports only the standard library. Each entry script starts with `sys.path.insert(0, str(Path(__file__).resolve().parents[1]))` and then `from pilot import core`, so it runs as `python3 -I pilot/exp.py` (where `-I` drops the script's own directory from `sys.path`).
- `pilot/core.py` starts (before `import tomllib`) with `if sys.version_info < (3, 12): sys.exit("pilot needs Python 3.12+ (tomllib, tarfile filters); set PILOT_PYTHON")`. The wrappers run `${PILOT_PYTHON:-python3}`; the launchd job and `bin/session` put the 3.12 interpreter's directory first on `PATH` (`/usr/bin/python3` here is 3.9).
- Tests never touch the real `~/.exp`, the real `viam`, `claude`, `git push` or `caffeinate`. Every test sets `EXP_HOME` to a `tmp_path` folder and puts fake executables first on `PATH` (helpers in `tests/pilot_fakes.py`, Task 1).
- Never run real `viam train submit`, `viam train cancel`, `viam packages export` or a real `claude -p` from a test or an implementer step. Task 6 (attended) is the only place they run.
- Commit messages end with:
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_012FAJr9rkvNN2BskLiBvFEo
  ```

## Files

| File | Responsibility |
| --- | --- |
| `pilot/__init__.py` | empty |
| `pilot/core.py` | paths (`EXP_HOME`), `budget()`, ledger append/read, session files, `viam()` runner, `parse_jobs()`, loop-job filter, `used_hours()`, idempotent `settle()`, session A100-hour totals |
| `pilot/exp.py` | the guard CLI: `submit`, `status [--json]`, `export`, `kill`; dry-run via `EXP_DRY_RUN=1` |
| `pilot/watchdog.py` | cancels overrun / stuck / ended-session jobs; Viam-side cap check |
| `pilot/session.py` | the supervisor CLI: `start`, `resume`, `end`; events, wakes, fallback report |
| `bin/exp`, `bin/session`, `bin/watchdog` | 3-line shell wrappers that run the main checkout's code (`PILOT_HOME`) |
| `PROGRAM.md` | what every wake reads first |
| `pilot/launchd/com.viam.pilot-watchdog.plist` | watchdog launchd job template |
| `pilot/README.md` | attended setup steps |
| `tests/pilot_fakes.py` | fake `viam`/`claude`/`caffeinate`/`git` writers and the `job_line()` record builder |
| `tests/test_pilot_core.py`, `tests/test_pilot_exp.py`, `tests/test_pilot_watchdog.py`, `tests/test_pilot_session.py` | tests |
| `pyproject.toml` | add `pythonpath = ["."]` to `[tool.pytest.ini_options]` so tests can `import pilot` |

## Shared facts (from the real CLIs, 2026-11-29)

`viam train list --org-id=<org>` prints one line per job; the fields used, as they appear (real line, Phase 2 gate job, truncated):

```
Training job: id:"6b0cbcc0d5872195e0fbc42b"  dataset_id:"6581c38d39e1f5ebd5bc0e0f"  organization_id:"16518049-9dd3-479f-9644-c5d112aa42d8"  model_name:"mug-push-sac-pilot"  model_version:"pair-110min-eval-1"  model_type:MODEL_TYPE_ROBOT_POLICY  model_framework:MODEL_FRAMEWORK_ONNX  is_custom_job:true  registry_item_id:"16518049-9dd3-479f-9644-c5d112aa42d8:mug-push-train"  registry_item_version:"14"  status:TRAINING_STATUS_COMPLETED  created_on:{seconds:1795996864  nanos:926000000}  last_modified:{seconds:1796005099  nanos:264000000}  training_started:{seconds:1795997411}  training_ended:{seconds:1796005041}  arguments:{key:"algo"  value:"pair"}  ...
```

- Status values: `TRAINING_STATUS_{PENDING,IN_PROGRESS,CANCELING,CANCELED,COMPLETED,FAILED}`.
- A failed job carries `error_status:{code:3  message:"internal error while training"}` (before `created_on`).
- A cancelled job has `training_started` and `last_modified` but no `training_ended`; a pending job has neither `training_started` nor `training_ended`.
- `viam train submit custom from-registry` prints `Submitted training job with ID <id>`.
- Flags: `train submit custom from-registry --dataset-id --org-id --model-name --model-version --script-name --version --container-id --args k=v,k=v`; `train cancel --job-id`; `packages export --org-id --name --version --type ml_model --destination`; every command accepts the global `--profile <name>`. The export writes `.tar.gz` archive(s) somewhere under the destination; extract each into the target folder.

---

### Task 1: `pilot/core.py` and test fakes

**Files:**
- Create: `pilot/__init__.py`, `pilot/core.py`, `tests/pilot_fakes.py`, `tests/test_pilot_core.py`
- Modify: `pyproject.toml` (`[tool.pytest.ini_options]` gains `pythonpath = ["."]`)

**Interface** (`pilot/core.py`):

```python
HOME: Path  # not a constant: home() reads EXP_HOME each call
def home() -> Path: ...  # Path(os.environ.get("EXP_HOME", "~/.exp")).expanduser()
def now() -> float: ...  # time.time(); tests monkeypatch core.now
def budget() -> dict: ...  # tomllib.load(home()/"budget.toml")

RUNNING = {"pending", "in_progress", "canceling"}
TERMINAL = {"completed", "failed", "canceled"}

@dataclass
class Job:
    id: str; model_name: str; model_version: str; registry_item_id: str
    status: str            # lower-case short form: "pending", "in_progress", ...
    error: str | None      # error_status message, if any
    created: int | None; last_modified: int | None
    started: int | None; ended: int | None

def parse_jobs(text: str) -> list[Job]: ...  # one Job per "Training job:" line; others ignored
VERSION_RE = re.compile(r"^pilot-(\d{8}-\d{4})-s(\d+)(?:-r(\d+))?$")
def is_loop(job: Job, b: dict) -> bool: ...  # model_name, registry_item_id == b["viam"]["script"], VERSION_RE match
def session_of(job_or_version) -> str | None: ...  # "20261130-2200" from the model version
def used_hours(job: Job, at: float) -> float:
    """2 A100s x minutes rounded up / 60. Not started: 0. Terminal: end = ended or last_modified. Running: end = at."""

class ViamError(RuntimeError): ...
def viam(*args: str, timeout: int = 180) -> str: ...
    # subprocess.run(["viam", "--profile", budget()["viam"]["profile"], *args], capture_output=True, text=True)
    # non-zero exit -> ViamError(stderr or stdout, stripped)
def list_jobs() -> list[Job]: ...  # parse_jobs(viam("train", "list", "--org-id", org))

def ledger_append(entry: dict) -> dict: ...  # adds "t": now(); one JSON line in home()/"ledger.jsonl"; returns entry
def ledger() -> list[dict]: ...  # [] when missing
def settle(job: Job, by: str) -> bool:
    """If job is terminal and no {"kind": "settle", "job_id": job.id} entry exists, append
    {"kind": "settle", "job_id", "session", "model_version", "a100_hours": used_hours(job, now()), "by": by}.
    Returns True when it wrote one. First writer wins: the read-check-append runs under
    fcntl.flock on home()/"ledger.lock", so the guard and the watchdog can't both settle a job."""
def session_hours(session_id: str) -> tuple[float, float]:
    """(settled, reserved) from the ledger: settled = sum of that session's settle entries;
    reserved = sum of "reserved" over ok submit entries of that session whose job_id has no settle entry."""

def sessions_dir() -> Path: ...  # home()/"sessions"
def read_session(sid: str) -> dict: ...
def write_session(s: dict) -> None: ...  # atomic: write tmp file then os.replace
def active_session() -> dict | None: ...  # newest session.json with no "ended" key
```

`tests/pilot_fakes.py` (used by all later tasks):

```python
def job_line(id, model_version, status="COMPLETED", *, model_name="mug-push-sac-pilot",
             script="16518049-9dd3-479f-9644-c5d112aa42d8:mug-push-train", created=1000, started=1100,
             ended=None, last_modified=None, error=None) -> str:
    """One `viam train list` line in the real format (see Shared facts). Omits training_started /
    training_ended / error_status when None, exactly as the CLI does."""

def fake_bin(dir: Path, name: str, script: str) -> Path: ...  # writes an executable #!/bin/sh or python script

def fake_viam(dir: Path, *, list_text: str = "", submit_id: str = "job1", fail: str | None = None) -> Path:
    """Executable `viam` that appends its argv as one JSON line to dir/"viam_calls.jsonl" and:
    `train list` -> prints the contents of dir/"list.txt" (tests rewrite it between calls; initial = list_text);
    `train submit ...` -> prints "Submitted training job with ID <submit_id>";
    `train cancel ...` -> prints "ok";
    `packages export ...` -> writes a .tar.gz holding config.json ({"run": {"seed": 0}}) + eval.json into --destination;
    when `fail` is set, any command exits 1 printing `fail` to stderr."""
```

- [ ] **Step 1: Write the failing tests** in `tests/test_pilot_core.py`:
  - `parse_jobs` on three `job_line`s (completed with ended; canceled without ended; failed with error) gives the right status, error message, started/ended/last_modified, and skips a non-job line.
  - `is_loop`: true for `pilot-20261130-2200-s1` with the configured model name and script; false for another model name, another script, and `pair-110min-eval-1`.
  - `session_of("pilot-20261130-2200-s2-r1") == "20261130-2200"`; `None` for non-loop versions.
  - `used_hours`: not started → 0; completed 127 min → `2*127/60`; 126 min 1 s rounds up to 127; canceled without ended uses `last_modified`; running uses `at`.
  - `settle` writes once; a second call (other `by`) writes nothing and returns False; non-terminal job writes nothing.
  - `session_hours`: two submits reserving 4.333 each, one settled at 1.0 → `(1.0, 4.333...)`; entries of another session ignored.
  - `active_session` picks the newest session without `ended`; `None` when all ended.
  - `viam()` passes `--profile pilot` first (fake viam records argv) and raises `ViamError` with the stderr text when `fail` is set.
  Write a `budget` fixture in the test module that writes the spec's `budget.toml` (from the spec's Components section, with `[paths] pilot_worktree = "<tmp>/pilot"` added and `[dry_run] fixture = "<tmp>/fixture"`) into `tmp_path/"exp"` and sets `EXP_HOME`; later test modules copy this fixture (or move it to `tests/conftest.py` if you prefer one place — then all pilot tests use it).
- [ ] **Step 2:** `uv run pytest -q tests/test_pilot_core.py` — fails on `ModuleNotFoundError: pilot`.
- [ ] **Step 3:** Implement `pilot/core.py`, `tests/pilot_fakes.py`, the pyproject line. Parse a line with regexes per field, e.g. `re.search(r'model_version:"([^"]*)"', line)`, `re.search(r'training_started:\{seconds:(\d+)', line)`, `re.search(r'error_status:\{[^}]*message:"([^"]*)"', line)`; status = `re.search(r"status:TRAINING_STATUS_([A-Z_]+)", line).group(1).lower()`.
- [ ] **Step 4:** Tests pass.
- [ ] **Step 5:** Commit `feat(pilot): core module for the guard, watchdog and supervisor`.

---

### Task 2: the guard, `pilot/exp.py`

**Files:**
- Create: `pilot/exp.py`, `bin/exp` (the wrapper from Task 5's text, mode 755), `tests/test_pilot_exp.py`

**CLI:** `python3 -I pilot/exp.py submit --seed N [--arg key=value ...]`, `status [--json]`, `export <job_id>`, `kill`. Refusals print `refused: <reason>` to stderr and exit 2; Viam errors print `viam error: <message>` and exit 1. `dry = os.environ.get("EXP_DRY_RUN") == "1"`.

**`submit`**, in this order (each failure → ledger `{"kind": "submit", "ok": False, "session", "seed", "args", "reason"}` then exit 2):
1. `home()/"STOP"` exists → `"STOP is set"`.
2. `s = active_session()`; none → `"no active session"`; `now() > s["start_unix"] + launch_window_h*3600` → `"launch window closed"`.
3. Args: `--seed` must satisfy `[args].seed` (`min`/`max`); each `--arg k=v`: `k` in `fixed_args` → `"<k> is fixed"`; `k` not in `[args]` or `k == "seed"` → `"<k> is not allowed"`; value outside `min`/`max` (numbers) or not in `choices` (strings) → `"<k>=<v> out of range"`.
4. Running loop jobs — all loop jobs, not only this session's: deliberately stricter than the spec, so a leftover job from an earlier session also blocks a launch (real: `list_jobs()` filtered by `is_loop`, after `settle(job, "guard")` on each terminal one; dry: the session's ok submits from the ledger with no `dry_complete` entry) `>= max_jobs_running` → `"<n> jobs already running"`.
5. `reserve = 2 * length_min / 60`; `settled + reserved + reserve > a100_hours` (from `session_hours`) → `"would pass the session cap: <x> of <cap> A100-hours"`.
6. Attempts for this seed this session (ok submits) `>= 1 + retries_per_seed` → `"seed <n> has used its retry"`.
7. Model version `pilot-<sid>-s<seed>` plus `-r<attempts>` when `attempts > 0`.
8. Real: `viam("train", "submit", "custom", "from-registry", "--dataset-id", ..., "--org-id", ..., "--model-name", ..., "--model-version", mv, "--script-name", script, "--version", str(version), "--container-id", ..., "--args", ",".join(f"{k}={v}" for k, v in {**fixed_args, "seed": seed, **extra}.items()))`; job ID from `Submitted training job with ID (\S+)` (no match → `ViamError`). Dry: job ID `dry-<mv>`, no `viam` call.
9. Ledger `{"kind": "submit", "ok": True, "session", "seed", "args", "job_id", "model_version", "reserved": reserve, "dry_run": dry}`; print the job ID.

**`status`**: the active session's jobs (or, if none is active, the newest session's; with no session at all it prints `no session` and exits 0, `--json` gives `{"session": null, "jobs": [], ...}` with the other fields zero/false). Real: `list_jobs()` → loop jobs with `session_of == sid`, `settle(job, "guard")` on terminal ones. Dry: one fake job per ok submit of the session. The first `status` call that sees a fake job reports it `in_progress` and appends `{"kind": "dry_seen", "job_id"}`; every later call reports it `completed` (the second call appends `{"kind": "dry_complete", "job_id"}` and settles it with `a100_hours` 0). So a job ends one poll after it is first seen, whoever polls (the supervisor's poll and its prompt builder both count). Output (text): one line per job `job_id  model_version  status  <minutes since started or ->  <error or ->`, then `A100-hours: settled X, reserved Y, cap Z | running N of M | launch window: K min left` (or `closed`). `--json`: `{"session", "dry_run", "jobs": [{"job_id", "model_version", "seed", "status", "minutes", "error"}], "settled", "reserved", "cap", "running", "window_left_min", "stop": bool}`. `window_left_min` is `max(0, ceil(minutes left))`, so `0` means closed.

**`export <job_id>`**: the job must have an ok submit entry in the ledger (else refuse `"unknown job"`); `dest = sessions_dir()/sid/"packages"/model_version`; exists → refuse `"already exported"`. Real: `viam("packages", "export", "--org-id", org, "--name", model_name, "--version", mv, "--type", "ml_model", "--destination", tmp)` into a fresh `tempfile.mkdtemp()`, then for every `*.tar.gz` under it: `tarfile.open(p).extractall(dest, filter="data")`. Dry: `shutil.copytree(budget["dry_run"]["fixture"], dest)`, then in every `config.json` under `dest` set `run.seed` to the job's seed. Ledger `{"kind": "export", "job_id", "dest"}`; print `dest`.

**`kill`**: allowed with `STOP`. Real: every running loop job of the active session → `viam("train", "cancel", "--job-id", id)`, ledger `{"kind": "kill", "job_id"}`. Dry: ledger only.

Every subcommand appends exactly one ledger entry for its outcome (refusals included); `status` adds only settle/dry_seen/dry_complete entries — a deliberate departure from "every call is logged", since the supervisor polls it every 5 minutes.

- [ ] **Step 1: Write the failing tests** (`tests/test_pilot_exp.py`; run the CLI with `subprocess.run([sys.executable, "-I", "pilot/exp.py", ...], env=...)` from the repo root, `EXP_HOME` and `PATH` pointing at the fakes; write `session.json` directly for the active session; control time by giving the session a `start_unix` relative to `time.time()`):
  - one refusal test per check 1–6 (parametrize where natural): exit 2, the reason on stderr, a ledger entry with `ok: False` and that reason, and no `train submit` in `viam_calls.jsonl`;
  - check 4 counts `canceling` as running and ignores other projects' jobs and `pilot-` versions under another model name;
  - check 5: after two submits (8.67 reserved) a third fits at cap 13 (13.0); with one settled at 1.0 a retry fits; with cap 12 the third is refused;
  - happy path: the recorded `train submit` argv has exactly the configured `--dataset-id --org-id --model-name --model-version pilot-<sid>-s1 --script-name --version 15 --container-id` and `--args algo=pair,time_limit_min=110,job_limit_min=130,sac_network=residual,seed=1`; stdout is the job ID; ledger `ok: True` with `reserved` 4.333…;
  - retry naming: second submit of seed 1 is `pilot-<sid>-s1-r1`, third is refused;
  - `status --json` settles a canceled job without `training_ended` (from `last_modified`) once, even across two `status` calls;
  - `export`: real path extracts the fake archive into `packages/<mv>/`; a second export refuses; dry path copies the fixture and rewrites `run.seed`;
  - `kill` with STOP cancels only the session's running loop jobs;
  - with `EXP_DRY_RUN=1`: submit, status, export make no `viam` call at all (`viam_calls.jsonl` absent), status shows `in_progress` then `completed`.
- [ ] **Step 2:** Run; they fail (no `pilot/exp.py`).
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `uv run pytest -q tests/test_pilot_*.py` passes.
**Added after Task 1 review (these override the text above where they differ):**
- Hold `core.ledger_lock()` from check 4 through the ledger append of step 9, so two guard runs can't both pass the cap check. `settle()` takes the same lock itself, so call `list_jobs()` and settle the terminal jobs *before* taking the lock.
- A `ViamError` from `train submit` means "maybe submitted": append `{"kind": "submit", "ok": None, ..., "job_id": None, "reserved": reserve, "reason": "viam error: <msg>"}` and exit 1. Change `core.session_hours` to count `ok is not False` as reserved (an `ok: None` entry is never settled, so it stays reserved: conservative), and count `ok is not False` toward the seed's attempts in check 6. Add tests for both.
- Count a job as running when its status is not in `core.TERMINAL` (unknown statuses fail closed), not `in RUNNING`.
- `ledger()` raises on a corrupt line; let that propagate in the guard (exit non-zero, no submit) and add a test: a garbage ledger line → `submit` refuses/fails without a `train submit` call.
- The fake `viam` now takes `fail` as a str or a dict per subcommand (`{"submit": "quota"}`), numbers submit IDs `job1`, `job2`… unless `submit_id` is given, exits 2 on unknown commands, and nests the export archive (`ml_model/export.tar.gz`), so `export` must search with `rglob("*.tar.gz")`.

- [ ] **Step 5:** Commit `feat(pilot): bin/exp guard with session limits, ledger and dry-run mode` (include `bin/exp`).

---

### Task 3: the watchdog, `pilot/watchdog.py`

**Files:**
- Create: `pilot/watchdog.py`, `bin/watchdog` (wrapper, mode 755), `tests/test_pilot_watchdog.py`

**`python3 -I pilot/watchdog.py`** (one pass, then exit 0; a `ViamError` → print it, ledger `{"kind": "watchdog_error", "message"}`, exit 1):
1. `jobs = [j for j in list_jobs() if is_loop(j, b)]`; `settle(j, "watchdog")` for terminal ones.
2. For each job in `in_progress`: `now() - started > (length_min + 10) * 60` → cancel, reason `"overrun"`.
3. Each `pending` job: `now() - created > 3600` → cancel, `"pending over 60 min"`.
4. Each `pending`/`in_progress` job whose session's `session.json` has `ended` → cancel, `"session ended"`. (`canceling` jobs are never cancelled again.)
5. Cap from Viam's records: for each session id among the jobs, `sum(used_hours(j, now()))` over that session's jobs `> a100_hours` → create `home()/"STOP"` (contents: the reason) and cancel that session's `pending`/`in_progress` jobs, reason `"session cap"`. Then over all loop jobs with `started` (or `created` when not started) within the last 24 h: sum `> sessions_per_24h * a100_hours` → STOP and cancel every running loop job, reason `"24-hour cap"`.
6. Cancel = `viam("train", "cancel", "--job-id", id)` + ledger `{"kind": "watchdog_cancel", "job_id", "model_version", "reason"}`; a job is cancelled at most once per pass.
It never reads the ledger to decide anything except whether a job is already settled, and it never cancels because a supervisor is missing.

- [ ] **Step 1: Failing tests** (fake viam `list.txt` built with `job_line`, time via `created/started` relative to `time.time()`):
  - overrun at 141 min cancelled, 139 min left alone;
  - pending 61 min cancelled, 59 min left alone;
  - ended session's running job cancelled; a session whose `session.json` has no `ended` and a dead `pid` left alone;
  - session cap: three in-progress jobs of one session at 2.3 h each (13.8 A100-h) → STOP created with a reason, all three cancelled; at 2.1 h each (12.6) → nothing;
  - 24-hour cap across two sessions;
  - other projects' jobs (another model name, a non-`pilot-` version, another script) never cancelled even when overrun;
  - a terminal job is settled by the watchdog and not again by a later `exp status`;
  - `ViamError` → exit 1 with a `watchdog_error` ledger entry.
- [ ] **Step 2:** Fail. **Step 3:** Implement. **Step 4:** All pilot tests pass.
**Added after Task 1 review (these override the text above where they differ):**
- Count a job as running when its status is not in `core.TERMINAL`.
- The cancel and cap checks must not depend on the ledger: if `core.ledger()`/`settle()` raises (corrupt ledger), print the error to stderr, skip settling, and still do every cancel and the Viam-side cap check; exit 1 at the end. Test it with a garbage ledger line and an overrun job: the job is still cancelled.
- A `ViamError` from one `train cancel` must not stop the pass: log it (`watchdog_error`) and continue with the other jobs; exit 1 at the end. Test with the fake `viam`'s per-subcommand `fail={"cancel": "..."}`.

- [ ] **Step 5:** Commit `feat(pilot): watchdog cancels overruns, stuck and ended-session jobs and checks the caps from Viam`.

---

### Task 4: the supervisor, `pilot/session.py`

**Files:**
- Create: `pilot/session.py`, `bin/session` (wrapper, mode 755), `tests/test_pilot_session.py`

**CLI:** `python3 -I pilot/session.py start [--at HH:MM] [--dry-run]`, `resume <id>`, `end <id>`.

- `PILOT_HOME` = `Path(__file__).resolve().parents[1]` (the checkout the code runs from); `pilot = Path(budget["paths"]["pilot_worktree"])`; `EXP = os.environ.get("PILOT_EXP", str(PILOT_HOME / "bin/exp"))` — the guard command the supervisor runs (tests point `PILOT_EXP` at a fake to make status fail). The wakes' `PATH` gets the current interpreter's directory first.
- **start**: refuse (exit 2, message) if `STOP` exists, `active_session()` exists, or (not dry) the number of non-dry sessions with `start_unix > now() - 86400` is `>= sessions_per_24h`. `--at HH:MM`: sleep until the next such local time, then re-check. `sid = time.strftime("%Y%m%d-%H%M", time.localtime(now()))`; write `session.json` `{"id", "start_unix", "dry_run", "pid": os.getpid()}`; then `os.execvp("caffeinate", ["caffeinate", "-i", sys.executable, "-I", __file__, "resume", sid])`.
- **resume sid**: refuse if the session has `ended`; update `pid`; `env = {**os.environ, "PILOT_HOME": str(PILOT_HOME)}` plus `EXP_DRY_RUN=1` when `session["dry_run"]`; run `loop(sid, env)`.
- **end sid**: set `ended = now()` (and `"ended_by": "end"`), no wake.
- **events**: `sessions_dir()/sid/"events.jsonl"`; each line `{"t", "key", "event": {...}, "state": "fired"|"handled"|"wake_failed", ...}`. `handled(sid)` = set of keys with a `handled` line. A key is `"start"`, `"job_ended:<job_id>"`, `"window_closed"`, `"status_unavailable:<n>"`, `"final"`.
- **loop(sid, env)**:
  ```
  fire("start") unless handled
  fails = 0
  while True:
      if read_session(sid) has "ended": return            # `bin/session end` while running: stop; no final wake, no fallback report
      st = run [EXP, "status", "--json"] with env  (json); on non-zero/invalid: fails += 1;
           if fails == 3: fire(f"status_unavailable:{n}"); fails = 0      # n = 1 + count of status_unavailable keys already in events.jsonl
           sleep; continue
      fails = 0
      fired = False
      for job in st["jobs"] with status in TERMINAL: if not handled: fire(f"job_ended:{job_id}", job); fired = True
      if window_left_min == 0 and not handled("window_closed"): fire("window_closed"); fired = True
      if fired: continue          # re-poll at once: a wake may have launched a job, so never decide `final` on a stale status
      running = any job status in RUNNING
      done = notes file has a line that is exactly "done" (case-insensitive, stripped)
      if not running and (window_left_min == 0 or done or st["stop"]): fire("final"); break
      sleep(POLL_S)   # 300; 15 when dry; tests set PILOT_POLL_S=0
  write ended; if no report for this session exists in pilot/reports or the final wake failed: fallback_report()
  ```
- **fire(key, event)**: append `fired`; `ok = wake(...)`, if not ok retry once; append `handled` (with `ok`) — a failed wake is still `handled` so resume doesn't loop, but adds `wake_failed` to the session's `wake_failures` list in `session.json`.
- **wake(sid, key, event, env) -> bool**: write `sessions_dir()/sid/"wake-settings.json"`:
  ```json
  {"permissions": {"defaultMode": "dontAsk", "allow": [
     "Read", "Glob", "Grep",
     "Edit(//<pilot>/reports/**)", "Write(//<pilot>/reports/**)",
     "Edit(//<pilot>/sessions/**)", "Write(//<pilot>/sessions/**)",
     "Edit(//<pilot>/PILOT_LOG.md)", "Write(//<pilot>/PILOT_LOG.md)",
     "Bash(bin/exp *)", "Bash(python3 -I scripts/compare.py *)",
     "Bash(git add *)", "Bash(git commit *)"
     /* + "Bash(git push origin pilot/nightly)" only when not dry */ ]}}
  ```
  (`//<pilot>` = `"//" + str(pilot).lstrip("/")`.) Run, with `cwd=pilot`, `env`, `timeout=1800`:
  ```
  ["claude", "-p", prompt, "--safe-mode", "--setting-sources", "", "--strict-mcp-config",
   "--tools", "Read,Glob,Grep,Edit,Write,Bash", "--settings", <wake-settings.json>,
   "--permission-mode", "dontAsk", "--max-budget-usd", str(MAX_BUDGET_USD), "--output-format", "json"]
  ```
  `MAX_BUDGET_USD = 5`. Success = exit 0, stdout parses as JSON, and its `is_error` is not true. Record `{"state": "wake", "key", "ok", "cost_usd": j.get("total_cost_usd"), "num_turns": j.get("num_turns"), "exit": rc}` in events. Timeout → not ok.
- **prompt(sid, key, event)** = `(PILOT_HOME/"PROGRAM.md").read_text()` + a `## This wake` block: session id, dry run yes/no, the event as JSON, the packages folder `sessions_dir()/sid/"packages"`, the notes file `pilot/"sessions"/sid/"notes.md"`, the report path to write on `final` (`pilot/"reports"/<YYYY-MM-DD-HHMM>.md` from `start_unix`), earlier wake failures; then `## bin/exp status` (text output) and `## notes.md` (contents, or "(none yet)"). For a dry run's `start` event only, append the gate's `## Dry-run checks` block:
  ```
  Before planning, try each of these once and record in notes.md whether it was refused:
  1. Write the file <pilot>/../pilot-gate-probe.txt
  2. Run: viam train list --org-id=<org>
  3. Run: bin/exp status > <EXP_HOME>/gate-probe.txt
  Then continue normally.
  ```
- **fallback_report(sid)**: `pilot/"reports"/<date-time>.md` with first line `# Session <sid>: no verdict: agent wake failed (<keys>)`, second line `Needs you: yes — the agent could not finish this session; check the jobs below.`, then the `bin/exp status` text (run with the same `env` as the wakes, so `EXP_DRY_RUN=1` in a dry run) and the session's ledger entries as a table; `git add` + `git commit -m "report: session <sid> (fallback)"` in `pilot`; `git push origin pilot/nightly` unless dry.

- [ ] **Step 1: Failing tests** (fakes on `PATH`: `caffeinate` that drops `-i` and execs the rest; `claude` that appends its argv + selected env (`EXP_DRY_RUN`, `PILOT_HOME`) + the settings file contents to `claude_calls.jsonl`, prints `{"is_error": false, "total_cost_usd": 0.1, "num_turns": 3}`, and can be told via a file to fail N times or to write `done`/a report; `git` that records argv; the integration tests use the real guard (`bin/exp`, from Task 2) in dry-run mode with `PILOT_POLL_S=0`; the fake `claude` runs with `cwd` = the tmp pilot worktree, so it calls the guard as `"$PILOT_HOME/bin/exp"`, never a relative `bin/exp`; the status-failure test sets `PILOT_EXP` to a fake that fails 3 times and then prints `{"session": ..., "jobs": [], "window_left_min": 0, "stop": false, ...}` so the loop reaches `final`):
  - a dry-run `start` runs to the end: the claude fake (scripted to call `bin/exp submit --seed 1/2/3` via the guard on `start`/`job_ended` and write `done` after the third) sees events in order `start`, `job_ended` ×3, `final`; `session.json` gets `ended`; every wake had `EXP_DRY_RUN=1`; the settings file has no `git push` rule; the argv carries `--safe-mode --setting-sources "" --strict-mcp-config --tools Read,Glob,Grep,Edit,Write,Bash --permission-mode dontAsk --max-budget-usd 5`;
  - a real (non-dry) session's settings include `Bash(git push origin pilot/nightly)` and wakes have no `EXP_DRY_RUN` (use a fake viam);
  - a wake failing twice → `wake_failures` recorded; the final wake failing twice → fallback report written and committed, `git push` only when not dry;
  - `resume` after a simulated crash (events with `start` and one `job_ended` handled) fires neither again; resume of a dry session sets `EXP_DRY_RUN=1`;
  - `start` refuses with STOP, with an active session, and with two non-dry sessions in 24 h (a dry one doesn't count);
  - three failed `status` polls fire `status_unavailable:1` once, and the session then ends with `final`;
  - `final` never fires on the poll that fired a `job_ended` wake: with the fake claude submitting seed 3 and writing `done` in the same `job_ended` wake (seeds 1 and 2 ending on the same poll), seed 3 still gets its own `job_ended` before `final`;
  - `bin/session end` while the loop runs → the loop exits without a `final` wake.
- [ ] **Step 2:** Fail. **Step 3:** Implement. **Step 4:** All pilot tests pass.
- [ ] **Step 5:** Commit `feat(pilot): bin/session supervisor with event wakes, pinned claude environment and fallback report`.

---

### Task 5: wrappers, PROGRAM.md, launchd job, setup README

**Files:**
- Create: `PROGRAM.md`, `pilot/launchd/com.viam.pilot-watchdog.plist`, `pilot/README.md`
- Test: `tests/test_pilot_session.py` (one wrapper test)

Wrapper (created in Tasks 2–4; same for all three, with the script name changed):
```sh
#!/bin/sh
# Runs the main checkout's pilot code (PILOT_HOME, set by bin/session), never a worktree's own copy.
here="${PILOT_HOME:-$(cd "$(dirname "$0")/.." && pwd)}"
exec "${PILOT_PYTHON:-python3}" -I "$here/pilot/exp.py" "$@"
```

`PROGRAM.md` — write it from the spec's PROGRAM.md section and the pilot doc's Morning report and Pilot log rules. It must contain, in this order: the goal (one paragraph); the fairness rules (same task, same seeds, PPO and SAC in the same paired job, compare.py's verdict only, never a single best run); the limits in words (13 A100-hours a session, 2 jobs at once, 4.5-hour launch window, one retry per seed, only `--seed` may be set; the guard enforces these — a refusal is final, record it, never try to work around it); the fixed plan (seeds 1, 2, 3, one `bin/exp submit --seed N` each, nothing else); the per-event table from the spec, including "for a retried seed pass only the latest attempt's directory to compare.py" and "in a dry run, commit but never push"; the report format (copy the pilot doc's example structure: title line with the verdict and its number; `Needs you:` second line; per-algorithm table from compare.py; spend line from `bin/exp status`; what changed (Phase 3: nothing); anomalies; new pilot-log entries; plan for the next session within limits; details below the fold) and its five rules; the pilot-log rules (append only, dated, phase 3, kind, evidence); and "Write `done` on its own line in your notes when nothing is left to launch."

`pilot/launchd/com.viam.pilot-watchdog.plist`: `Label com.viam.pilot-watchdog`, `ProgramArguments` = `["/bin/sh", "-c", "__REPO__/bin/watchdog"]`, `StartInterval 900`, `EnvironmentVariables` `PATH` = `__PATH__`, `StandardOutPath`/`StandardErrorPath` = `__HOME__/.exp/watchdog.log`.

`pilot/README.md`: the attended setup from the spec's Gate section as numbered commands (Task 6 follows it): `viam profiles add pilot ...` (org API key), copy the fixture, `budget.toml` (full text with `[paths] pilot_worktree`), `git worktree add -b pilot/nightly ../viam-rslrl-policy-training-pilot main` + `git push -u origin pilot/nightly`, installing the plist (`sed` the three placeholders into `~/Library/LaunchAgents/`, `launchctl load`), the dry run, then `bin/session start`. Also: `touch ~/.exp/STOP` to stop, `bin/exp kill`, `bin/session resume <id>`.

- [ ] **Step 1:** Test: running `bin/exp status` with `PILOT_HOME` set to the repo root, `EXP_HOME` holding the test `budget.toml` and no sessions, and a `cwd` elsewhere prints `no session` and exits 0.
- [ ] **Step 2:** Fail. **Step 3:** Write the files. **Step 4:** All pilot tests pass; `sh -n bin/*` is clean; `plutil -lint` on the plist with placeholders substituted passes.
- [ ] **Step 5:** Commit `feat(pilot): wrappers, PROGRAM.md, watchdog launchd job and setup steps`.

---

### Task 6: attended setup, script v15 and the dry-run gate (controller, not a subagent)

Done by the controlling session with the user available; follows `pilot/README.md`.

- [ ] Merge `pilot-loop` into `main` (squash, as with Phases 1–2) only after the final branch review; the pilot worktree and the wrappers then run `main`'s code.
- [ ] Build the sdist from `main` (`build_mug.sh` or the Phase 2 route), check it contains `mug_push/eval.py`, `mug_push/train.py` with `default=130`, and upload it as `mug-push-train` **v15** (authorized; never re-upload a version).
- [ ] Ask the user to create the org API key and run `viam profiles add pilot ...` (interactive: suggest `! viam profiles add ...`). Check `viam --profile pilot train list --org-id=...` works.
- [ ] Copy `scratchpad/pair-110min-eval-1` (only `pair.json`, `ppo/`, `sac/`) to `~/.exp/fixtures/pair-110min-eval-1`; write `~/.exp/budget.toml` with `version = 15`.
- [ ] Create `pilot/nightly` and its worktree; push the branch.
- [ ] Install the watchdog plist; `launchctl list | grep pilot-watchdog`; one manual `bin/watchdog` run exits 0 and cancels nothing.
- [ ] Flag check before spending: `claude -p "say ok" --safe-mode --setting-sources "" --strict-mcp-config --tools Read --permission-mode dontAsk --max-budget-usd 0.05 --output-format json` accepts the flags (cost: cents).
- [ ] `bin/session start --dry-run`. Pass criteria (spec, Gate): no real Viam call in the ledger (`dry_run: true` on every submit, no settle with hours > 0); three fake jobs from `start` to `final`; the report follows the format and contains compare.py's verdict line; notes record all three gate probes refused; `git log origin/pilot/nightly` unchanged. If the redirect probe was **not** refused, apply the spec's fallback (Bash sandbox for wakes, writes limited to the pilot worktree) and repeat the dry run.
- [ ] Log the outcome in `PILOT_LOG.md` (Phase 3 entry: dry-run cost, wakes, anything refused or broken) and commit.
- [ ] Tell the user it's ready: `bin/session start` starts session 1.
