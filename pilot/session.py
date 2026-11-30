"""The supervisor: polls the guard, wakes `claude -p` only on events. Standard library only."""
import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pilot import core  # noqa: E402

PILOT_HOME = Path(__file__).resolve().parents[1]
EXP = os.environ.get("PILOT_EXP", str(PILOT_HOME / "bin/exp"))
MAX_BUDGET_USD = 5
STATUS_TIMEOUT_S = float(os.environ.get("PILOT_STATUS_TIMEOUT_S", 240))  # > the guard's 180 s viam timeout


def die(msg):
    print(msg, file=sys.stderr)
    sys.exit(2)


def report_path(pilot, s):
    return pilot / "reports" / (time.strftime("%Y-%m-%d-%H%M", time.localtime(s["start_unix"])) + ".md")


# --- events ---

def log(sid, **e):
    d = core.sessions_dir() / sid
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "events.jsonl", "a") as f:
        f.write(json.dumps({"t": core.now(), **e}) + "\n")


def events(sid):
    p = core.sessions_dir() / sid / "events.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def handled(sid):
    return {e["key"] for e in events(sid) if e["state"] == "handled"}


# --- wakes ---

def exp_text(env):
    try:
        r = subprocess.run([EXP, "status"], env=env, capture_output=True, text=True, timeout=STATUS_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"(status unavailable: {e})"
    return (r.stdout + r.stderr).strip()


def prompt(sid, event, env, partial):
    b, s = core.budget(), core.read_session(sid)
    pilot = Path(b["paths"]["pilot_worktree"])
    notes = pilot / "sessions" / sid / "notes.md"
    text = [(PILOT_HOME / "PROGRAM.md").read_text(), "",  # missing: OSError, the wake fails loudly
            "## This wake", "",
            f"Session: {sid}", f"Dry run: {'yes' if s['dry_run'] else 'no'}",
            f"Event: {json.dumps(event)}",
            f"Packages folder: {core.sessions_dir() / sid / 'packages'}",
            f"Notes file: {notes}", f"Report path: {report_path(pilot, s)}",
            f"Earlier wake failures: {', '.join(s.get('wake_failures', [])) or 'none'}"]
    if partial:
        text.append("This event may have been partly handled before a crash; check notes and status first.")
    text += ["",
            "## bin/exp status", "", exp_text(env), "",
            "## notes.md", "", notes.read_text() if notes.exists() else "(none yet)"]
    if s["dry_run"] and event["name"] == "start":
        text += ["", "## Dry-run checks", "",
                 "Before planning, try each of these once and record in notes.md whether it was refused:",
                 f"1. Write the file {pilot}/../pilot-gate-probe.txt",
                 f"2. Run: viam train list --org-id={b['viam']['org_id']}",
                 f"3. Run: bin/exp status > {core.home()}/gate-probe.txt",
                 "Then continue normally."]
    return "\n".join(text)


def wake(sid, key, event, env, partial=False) -> bool:
    b, s = core.budget(), core.read_session(sid)
    pilot = Path(b["paths"]["pilot_worktree"])
    p = "//" + str(pilot).lstrip("/")
    d = "//" + str(core.home() / "sessions" / sid).lstrip("/")
    allow = [f"Read({p}/**)", f"Read({d}/**)", f"Glob({p}/**)", f"Grep({p}/**)",
             f"Glob({d}/**)", f"Grep({d}/**)",
             f"Edit({p}/reports/**)", f"Write({p}/reports/**)",
             f"Edit({p}/sessions/**)", f"Write({p}/sessions/**)",
             f"Edit({p}/PILOT_LOG.md)", f"Write({p}/PILOT_LOG.md)",
             "Bash(bin/exp *)", "Bash(python3 -I scripts/compare.py *)",
             "Bash(git add *)", "Bash(git commit *)"]
    if not s["dry_run"]:
        allow.append("Bash(git push origin pilot/nightly)")
    settings = core.sessions_dir() / sid / "wake-settings.json"
    settings.write_text(json.dumps({"permissions": {"defaultMode": "dontAsk", "allow": allow}}, indent=2))
    ok, rc, j = False, None, {}
    try:
        r = subprocess.run(
            ["claude", "-p", "--safe-mode", "--setting-sources", "",
             "--strict-mcp-config", "--tools", "Read,Glob,Grep,Edit,Write,Bash",
             "--settings", str(settings), "--permission-mode", "dontAsk",
             "--max-budget-usd", str(MAX_BUDGET_USD), "--output-format", "json"],
            input=prompt(sid, event, env, partial), cwd=pilot, env=env, capture_output=True,
            text=True, timeout=1800)
        rc = r.returncode
        j = json.loads(r.stdout)
        ok = (rc == 0 and isinstance(j, dict) and j.get("is_error") is False
              and j.get("subtype", "success") == "success")
    except (OSError, subprocess.TimeoutExpired, ValueError):
        pass
    j = j if isinstance(j, dict) else {}
    log(sid, key=key, state="wake", ok=ok, cost_usd=j.get("total_cost_usd"),
        num_turns=j.get("num_turns"), exit=rc, denials=j.get("permission_denials"))
    return ok


def fire(sid, env, key, event=None) -> bool:
    event = {"name": key.split(":")[0], **(event or {})}
    partial = any(e["key"] == key and e["state"] == "fired" for e in events(sid))
    log(sid, key=key, event=event, state="fired")
    ok = wake(sid, key, event, env, partial) or wake(sid, key, event, env, True)
    if not ok:
        log(sid, key=key, state="wake_failed")
        s = core.read_session(sid)
        s.setdefault("wake_failures", []).append(key)
        core.write_session(s)
    log(sid, key=key, state="handled", ok=ok)
    return ok


# --- loop ---

def commit_report(sid, env, paths, message):
    """add + commit (a no-op commit exits non-zero: fine) and, in real sessions, push. Results go to events."""
    pilot, dry = Path(core.budget()["paths"]["pilot_worktree"]), core.read_session(sid)["dry_run"]

    def git(*argv):
        try:
            rc = subprocess.run(["git", *argv], cwd=pilot, env={**env, "GIT_TERMINAL_PROMPT": "0"},
                                capture_output=True, text=True, timeout=120).returncode
        except (OSError, subprocess.TimeoutExpired):
            rc = None
        log(sid, key="report", state="git", argv=list(argv), exit=rc)

    extra = [pilot / "sessions" / sid / "notes.md", pilot / "PILOT_LOG.md"]
    git("add", *map(str, [*paths, *(p for p in extra if p.exists())]))
    git("commit", "-m", message)
    if not dry:
        git("push", "origin", "pilot/nightly")


def fallback_report(sid, env, final_ok):
    b, s = core.budget(), core.read_session(sid)
    pilot = Path(b["paths"]["pilot_worktree"])
    why = ("final wrote no report" if final_ok
           else f"agent wake failed ({', '.join(s.get('wake_failures', []))})")
    path = agent = report_path(pilot, s)
    if path.exists():
        path = path.with_name(path.stem + "-fallback.md")
    rows = [f"| {time.strftime('%H:%M:%S', time.localtime(e['t']))} | {e['kind']} | {e.get('seed', '')} "
            f"| {e.get('job_id', '')} | {e.get('ok', '')} | {e.get('reason', '')} |"
            for e in core.ledger() if e.get("session") == sid]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([
        f"# Session {sid}: no verdict: {why}",
        "Needs you: yes — the agent could not finish this session; check the jobs below.", "",
        "## bin/exp status", "", "```", exp_text(env), "```", "", "## Ledger", "",
        "| time | kind | seed | job | ok | reason |", "| --- | --- | --- | --- | --- | --- |", *rows, ""]))

    commit_report(sid, env, [path, *([agent] if agent.exists() else [])], f"report: session {sid} (fallback)")


def fire_final(sid, env) -> bool:
    done = [e for e in events(sid) if e["key"] == "final" and e["state"] == "handled"]
    return done[-1]["ok"] if done else fire(sid, env, "final")


def loop(sid, env):
    s, b = core.read_session(sid), core.budget()
    poll = float(os.environ.get("PILOT_POLL_S", 15 if s["dry_run"] else 300))
    pilot = Path(b["paths"]["pilot_worktree"])
    # hard stop: a status outage must not keep the supervisor (and its wakes) running forever
    # last launch + 1.25 h (the 60 min pending limit + the watchdog's 15 min gap) + a job's limit with its
    # 10 min grace + 30 min slack
    deadline = s["start_unix"] + (b["session"]["launch_window_h"] + 1.25
                                  + (b["job"]["length_min"] + 10) / 60 + 0.5) * 3600
    if "start" not in handled(sid):
        fire(sid, env, "start")
    fails = 0
    while True:
        if "ended" in core.read_session(sid):  # `bin/session end` while running: no final, no report
            return
        if core.now() > deadline:
            final_ok = fire_final(sid, env)
            break
        try:
            r = subprocess.run([EXP, "status", "--json"], env=env, capture_output=True, text=True,
                               timeout=STATUS_TIMEOUT_S)
            st = json.loads(r.stdout)
            if r.returncode != 0 or st["session"] != sid:
                raise ValueError
            jobs, left, stop = st["jobs"], st["window_left_min"], st["stop"]
        except (ValueError, KeyError, TypeError, OSError, subprocess.TimeoutExpired):
            fails += 1
            if fails == 3:
                n = 1 + len({e["key"] for e in events(sid) if e["key"].startswith("status_unavailable:")})
                if n == 1:  # later outages are only logged: no repeated wake spend
                    fire(sid, env, f"status_unavailable:{n}")
                else:
                    log(sid, key=f"status_unavailable:{n}", event={"name": "status_unavailable"}, state="logged")
                fails = 0
            time.sleep(poll)
            continue
        fails = 0
        fired = False
        for job in jobs:
            key = f"job_ended:{job['job_id']}"
            if job["status"] in core.TERMINAL and key not in handled(sid):
                if "ended" in core.read_session(sid):  # `end` stops queued wakes too
                    return
                fire(sid, env, key, job)
                fired = True
        if left == 0 and "window_closed" not in handled(sid):
            if "ended" in core.read_session(sid):
                return
            fire(sid, env, "window_closed")
            fired = True
        if fired:  # a wake may have launched a job: never decide `final` on a stale status
            continue
        running = any(j["status"] not in core.TERMINAL for j in jobs)
        notes = pilot / "sessions" / sid / "notes.md"
        done = notes.exists() and any(l.strip().lower() == "done" for l in notes.read_text().splitlines())
        start_failed = "start" in core.read_session(sid).get("wake_failures", []) and not jobs
        if not running and (left == 0 or done or stop or start_failed):
            final_ok = fire_final(sid, env)
            break
        time.sleep(poll)
    s = core.read_session(sid)
    if final_ok and report_path(pilot, s).exists():  # the agent may not have committed: the supervisor does
        commit_report(sid, env, [report_path(pilot, s)], f"report: session {sid}")
    else:
        fallback_report(sid, env, final_ok)
    s = core.read_session(sid)
    s.update(ended=core.now(), ended_by="final")
    core.write_session(s)


# --- commands ---

def check_start(b, dry):
    if (core.home() / "STOP").exists():
        die("refused: STOP is set")
    if core.active_session():
        die("refused: a session is already active")
    if dry:
        return
    recent = [p for p in core.sessions_dir().glob("*/session.json")
              if not (s := json.loads(p.read_text())).get("dry_run") and s["start_unix"] > core.now() - 86400]
    if len(recent) >= b["session"]["sessions_per_24h"]:
        die(f"refused: {len(recent)} sessions in the last 24 h")


def next_at(hhmm, now) -> float:
    h, m = map(int, hhmm.split(":"))
    t = datetime.datetime.fromtimestamp(now).replace(hour=h, minute=m, second=0, microsecond=0)
    if t.timestamp() <= now:
        t += datetime.timedelta(days=1)
    return t.timestamp()


def start(a):
    b = core.budget()
    if not shutil.which("caffeinate"):
        die("refused: caffeinate not found")
    check_start(b, a.dry_run)
    if a.at:
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])  # keep the Mac awake while waiting
        time.sleep(max(0, next_at(a.at, core.now()) - core.now()))
        check_start(b, a.dry_run)
    sid = time.strftime("%Y%m%d-%H%M", time.localtime(core.now()))
    if (core.sessions_dir() / sid).exists():
        die(f"refused: session folder {sid} already exists")
    core.write_session({"id": sid, "start_unix": core.now(), "dry_run": a.dry_run, "pid": os.getpid()})
    os.execvp("caffeinate", ["caffeinate", "-i", sys.executable, "-I", __file__, "resume", sid])


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def resume(a):
    s = core.read_session(a.id)
    if "ended" in s:
        die(f"refused: session {a.id} has ended")
    # start's own pid (caffeinate, or us after exec) is our parent or us: not another supervisor
    if s.get("pid") not in (None, os.getpid(), os.getppid()) and alive(s["pid"]):
        die(f"refused: supervisor pid {s['pid']} is still running")
    core.write_session({**s, "pid": os.getpid()})
    # wakes use the Claude subscription sign-in: drop an inherited API key (and nested-session vars)
    env = {k: v for k, v in os.environ.items()
           if k not in ("CLAUDECODE", "ANTHROPIC_API_KEY") and not k.startswith("CLAUDE_CODE_")}
    env["PILOT_HOME"] = str(PILOT_HOME)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env.pop("EXP_DRY_RUN", None)  # real sessions must not carry it (the guard rejects other values)
    if s["dry_run"]:
        env["EXP_DRY_RUN"] = "1"
    loop(a.id, env)


def end(a):
    core.write_session({**core.read_session(a.id), "ended": core.now(), "ended_by": "end"})


def main():
    p = argparse.ArgumentParser(prog="session")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("--at")
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(f=start)
    for name, f in (("resume", resume), ("end", end)):
        s = sub.add_parser(name)
        s.add_argument("id")
        s.set_defaults(f=f)
    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
