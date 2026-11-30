"""Shared core for the guard, watchdog and supervisor. Standard library only."""
import sys

if sys.version_info < (3, 12):
    sys.exit("pilot needs Python 3.12+ (tomllib, tarfile filters); set PILOT_PYTHON")

import contextlib
import fcntl
import json
import math
import os
import re
import subprocess
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path


def home() -> Path:
    return Path(os.environ.get("EXP_HOME", "~/.exp")).expanduser()


def now() -> float:
    return time.time()


def budget() -> dict:
    with open(home() / "budget.toml", "rb") as f:
        b = tomllib.load(f)
    for section, key in (("dry_run", "fixture"), ("paths", "pilot_worktree")):
        if key in b.get(section, {}):
            b[section][key] = str(Path(b[section][key]).expanduser())
    return b


# Callers count any status not in TERMINAL as running (fail closed for unknown statuses).
RUNNING = {"pending", "in_progress", "canceling"}
TERMINAL = {"completed", "failed", "canceled"}


@dataclass
class Job:
    id: str
    model_name: str
    model_version: str
    registry_item_id: str
    status: str
    error: str | None
    created: int | None
    last_modified: int | None
    started: int | None
    ended: int | None


def _str(line: str, field: str) -> str:
    m = re.search(rf'\b{field}:"([^"]*)"', line)
    return m.group(1) if m else ""


def _secs(line: str, field: str) -> int | None:
    m = re.search(rf"\b{field}:\{{seconds:(\d+)", line)
    return int(m.group(1)) if m else None


def parse_jobs(text: str) -> list[Job]:
    jobs = []
    for line in text.splitlines():
        if not line.startswith("Training job:"):
            continue
        err = re.search(r'error_status:\{[^}]*?message:"((?:[^"\\]|\\.)*)"', line)
        if err:
            line = line[:err.start()] + line[err.end():]  # error text can mimic other fields
        status = re.search(r"status:TRAINING_STATUS_([A-Z_]+)", line)
        jobs.append(Job(
            id=_str(line, "id"), model_name=_str(line, "model_name"),
            model_version=_str(line, "model_version"),
            registry_item_id=_str(line, "registry_item_id"),
            status=status.group(1).lower() if status else "",
            error=err.group(1) if err else None,
            created=_secs(line, "created_on"), last_modified=_secs(line, "last_modified"),
            started=_secs(line, "training_started"), ended=_secs(line, "training_ended"),
        ))
    return jobs


VERSION_RE = re.compile(r"^pilot-(\d{8}-\d{4})-s(\d+)(?:-r(\d+))?$")


def is_loop(job: Job, b: dict) -> bool:
    return (job.model_name == b["viam"]["model_name"]
            and job.registry_item_id == b["viam"]["script"]
            and bool(VERSION_RE.match(job.model_version)))


def session_of(job_or_version) -> str | None:
    v = job_or_version if isinstance(job_or_version, str) else job_or_version.model_version
    m = VERSION_RE.match(v)
    return m.group(1) if m else None


def end_of(job: Job, at: float) -> float:
    """Terminal: ended or last_modified (else at). Running: at."""
    if job.status in TERMINAL:
        return job.ended if job.ended is not None else job.last_modified if job.last_modified is not None else at
    return at


def used_hours(job: Job, at: float) -> float:
    """2 A100s x minutes rounded up / 60. Not started: 0. Terminal: end = ended or last_modified. Running: end = at."""
    if job.started is None:
        return 0.0
    return 2 * math.ceil(max(end_of(job, at) - job.started, 0) / 60) / 60


class ViamError(RuntimeError):
    pass


def viam(*args: str, timeout: int = 180) -> str:
    try:
        r = subprocess.run(["viam", "--profile", budget()["viam"]["profile"], *args],
                           capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ViamError(f"viam {' '.join(args[:2])}: {e}") from e
    if r.returncode != 0:
        raise ViamError((r.stderr or r.stdout).strip() or f"exit {r.returncode}")
    return r.stdout


def list_jobs() -> list[Job]:
    return parse_jobs(viam("train", "list", "--org-id", budget()["viam"]["org_id"]))


@contextlib.contextmanager
def ledger_lock():
    """Exclusive lock for check-then-write sequences. ledger_append does not lock (settle holds it)."""
    home().mkdir(parents=True, exist_ok=True)
    with open(home() / "ledger.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def ledger_append(entry: dict) -> dict:
    entry = {**entry, "t": now()}
    home().mkdir(parents=True, exist_ok=True)
    with open(home() / "ledger.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def ledger() -> list[dict]:
    """[] when missing. Raises on a corrupt line (fail closed)."""
    p = home() / "ledger.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def settle(job: Job, by: str) -> bool:
    if job.status not in TERMINAL:
        return False
    with ledger_lock():
        if any(e.get("kind") == "settle" and e.get("job_id") == job.id for e in ledger()):
            return False
        ledger_append({"kind": "settle", "job_id": job.id, "session": session_of(job),
                       "model_version": job.model_version,
                       "a100_hours": used_hours(job, now()), "by": by})
        return True


def session_hours(session_id: str) -> tuple[float, float]:
    entries = [e for e in ledger() if e.get("session") == session_id]
    settled_ids = {e["job_id"] for e in entries if e.get("kind") == "settle"}
    settled_vs = {e["model_version"] for e in entries if e.get("kind") == "settle" and e.get("model_version")}
    settled = sum(e["a100_hours"] for e in entries if e.get("kind") == "settle")
    reserved = sum(e["reserved"] for e in entries
                   if e.get("kind") == "submit" and e.get("ok") is not False  # None = maybe submitted
                   and e.get("job_id") not in settled_ids and e.get("model_version") not in settled_vs)
    return settled, reserved


def sessions_dir() -> Path:
    return home() / "sessions"


def read_session(sid: str) -> dict:
    return json.loads((sessions_dir() / sid / "session.json").read_text())


def write_session(s: dict) -> None:
    d = sessions_dir() / s["id"]
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "session.json.tmp"
    tmp.write_text(json.dumps(s, indent=2))
    os.replace(tmp, d / "session.json")


def session_ids() -> list[str]:
    """Ids are YYYYMMDD-HHMM, so they sort by start time."""
    return sorted(p.parent.name for p in sessions_dir().glob("*/session.json")
                  if re.fullmatch(r"\d{8}-\d{4}", p.parent.name))


def active_session() -> dict | None:
    for sid in reversed(session_ids()):
        s = read_session(sid)
        if "ended" not in s:
            return s
    return None
