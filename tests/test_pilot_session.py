import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from pilot import core
from tests.pilot_fakes import fake_bin, fake_viam

ROOT = Path(__file__).resolve().parents[1]
SID = "20261130-2200"

_CLAUDE = '''#!/usr/bin/env python3
import json, os, re, subprocess, sys
from pathlib import Path
d = Path(__file__).parent
argv = sys.argv[1:]
prompt = sys.stdin.read()
settings = argv[argv.index("--settings") + 1]
field = lambda name: re.search(rf"^{name}: (.*)$", prompt, re.M).group(1)
event = json.loads(field("Event"))
name, sid = event["name"], field("Session")
notes, report = Path(field("Notes file")), Path(field("Report path"))
call = {"argv": argv, "prompt_in_argv": prompt in argv, "partial": "partly handled" in prompt, "name": name, "cwd": os.getcwd(), "dry": os.environ.get("EXP_DRY_RUN"),
        "home": os.environ.get("PILOT_HOME"),
        "claude_env": [k for k in os.environ if k in ("CLAUDECODE", "ANTHROPIC_API_KEY") or k.startswith("CLAUDE_CODE_")], "settings": json.loads(Path(settings).read_text())}
with open(d / "claude_calls.jsonl", "a") as f:
    f.write(json.dumps(call) + "\\n")
ctl = json.loads((d / "ctl.json").read_text()) if (d / "ctl.json").exists() else {}
left = ctl.get("fail_keys", {})
if left.get(name, 0) > 0:
    left[name] -= 1
    (d / "ctl.json").write_text(json.dumps({**ctl, "fail_keys": left}))
    sys.exit(1)
if name in ctl.get("error_keys", []):
    print(json.dumps({"type": "result", "subtype": "error_max_budget_usd", "is_error": True}))
    sys.exit(0)
exp = os.environ["PILOT_HOME"] + "/bin/exp"
def submit(seed):
    subprocess.run([exp, "submit", "--seed", str(seed)], check=True, capture_output=True)
def done():
    notes.parent.mkdir(parents=True, exist_ok=True)
    with open(notes, "a") as f:
        f.write("plan\\ndone\\n")
if ctl.get("seeds"):
    if name == "start":
        submit(1); submit(2)
    elif name == "job_ended":
        n = int(Path(d / "next").read_text()) if (d / "next").exists() else 3
        if n <= 3:
            submit(n)
            (d / "next").write_text(str(n + 1))
            if n == 3:
                done()
if name in ctl.get("done_on", []):
    done()
if name in ctl.get("end_on", []):
    subprocess.run([os.environ["PILOT_HOME"] + "/bin/session", "end", sid], check=True)
if name == "final" and ctl.get("report"):
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("# report\\n")
print(json.dumps({"type": "result", "subtype": "success", "is_error": False, "total_cost_usd": 0.1,
                  "num_turns": 3, "result": "ok", "permission_denials": ctl.get("denials", [])}))
'''

_GIT = '''#!/usr/bin/env python3
import json, sys
from pathlib import Path
with open(Path(__file__).parent / "git_calls.jsonl", "a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\\n")
'''

_CAFFEINATE = '#!/bin/sh\nshift\nexec "$@"\n'


@pytest.fixture
def s(budget, tmp_path, monkeypatch):
    bindir = tmp_path / "fakes"
    fake_viam(bindir)
    fake_bin(bindir, "claude", _CLAUDE)
    fake_bin(bindir, "git", _GIT)
    fake_bin(bindir, "caffeinate", _CAFFEINATE)
    (tmp_path / "pilot").mkdir()
    home = tmp_path / "home"  # a copy of the code as PILOT_HOME, with a stub PROGRAM.md
    shutil.copytree(ROOT / "pilot", home / "pilot", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "bin", home / "bin")
    (home / "PROGRAM.md").write_text("# Program\n")
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("PILOT_POLL_S", "0")
    monkeypatch.delenv("EXP_DRY_RUN", raising=False)

    class S:
        pass

    s = S()
    s.bindir, s.pilot, s.home = bindir, tmp_path / "pilot", home
    s.ctl = lambda **c: (bindir / "ctl.json").write_text(json.dumps(c))
    s.run = lambda *a, **kw: subprocess.run([sys.executable, "-I", "pilot/session.py", *a], cwd=home,
                                            capture_output=True, text=True, timeout=120, **kw)
    s.lines = lambda f: [json.loads(l) for l in (bindir / f).read_text().splitlines()] \
        if (bindir / f).exists() else []
    s.calls = lambda: s.lines("claude_calls.jsonl")
    s.git = lambda: s.lines("git_calls.jsonl")
    s.events = lambda sid=SID: [json.loads(l) for l in
                                (core.sessions_dir() / sid / "events.jsonl").read_text().splitlines()]
    s.fired = lambda sid=SID: [e["key"] for e in s.events(sid) if e["state"] == "fired"]
    s.notes = lambda sid=SID: s.pilot / "sessions" / sid / "notes.md"

    def seed_session(dry=True, **extra):
        core.write_session({"id": SID, "start_unix": time.time() - 60, "dry_run": dry, **extra})

    s.seed = seed_session
    return s


def test_dry_start_runs_to_the_end(s):
    s.ctl(seeds=True, report=True)
    r = s.run("start", "--dry-run")
    assert r.returncode == 0, r.stderr
    (sid,) = [p.name for p in core.sessions_dir().iterdir()]
    fired = s.fired(sid)
    assert fired[0] == "start" and fired[-1] == "final"
    assert sorted(fired[1:-1]) == sorted(f"job_ended:dry-pilot-{sid}-s{n}" for n in (1, 2, 3))
    assert "ended" in core.read_session(sid)
    calls = s.calls()
    assert [c["name"] for c in calls].count("job_ended") == 3
    assert all(c["dry"] == "1" and c["home"] == str(s.home) and c["cwd"] == str(s.pilot.resolve())
               for c in calls)
    allow = calls[0]["settings"]["permissions"]["allow"]
    assert not any("git push" in a for a in allow)
    p = "//" + str(s.pilot).lstrip("/")
    e = "//" + str(core.home() / "sessions" / sid).lstrip("/")
    assert f"Edit({p}/reports/**)" in allow and f"Write({p}/PILOT_LOG.md)" in allow
    assert [a for a in allow if a.startswith(("Read", "Glob", "Grep"))] == [
        f"Read({p}/**)", f"Read({e}/**)", f"Glob({p}/**)", f"Grep({p}/**)",
        f"Glob({e}/**)", f"Grep({e}/**)"]
    assert not any(c["prompt_in_argv"] for c in calls)
    assert calls[0]["argv"] == ["-p",
        "--safe-mode", "--setting-sources", "", "--strict-mcp-config", "--tools",
        "Read,Glob,Grep,Edit,Write,Bash", "--settings",
        str(core.sessions_dir() / sid / "wake-settings.json"), "--permission-mode", "dontAsk",
        "--max-budget-usd", "5", "--output-format", "json"]
    assert [g[0] for g in s.git()] == ["add", "commit"]  # the supervisor commits the report; dry: no push


def test_final_never_fires_on_a_poll_that_woke(s):
    """Seeds 1 and 2 end on the same poll; the first wake launches seed 3 and writes done."""
    s.seed()
    s.ctl(seeds=True, report=True)
    assert s.run("resume", SID).returncode == 0
    fired = s.fired()
    assert fired[-1] == "final"
    assert fired.index(f"job_ended:dry-pilot-{SID}-s3") < fired.index("final")


def test_real_session_settings_and_env(s, monkeypatch):
    s.seed(dry=False)
    s.ctl(done_on=["start"], report=True)
    monkeypatch.setenv("EXP_DRY_RUN", "1")  # a stray value must not leak into a real session
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "cli")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    assert s.run("resume", SID).returncode == 0
    calls = s.calls()
    assert [c["name"] for c in calls] == ["start", "final"]
    assert all(c["dry"] is None and c["claude_env"] == [] for c in calls)
    assert "Bash(git push origin pilot/nightly)" in calls[0]["settings"]["permissions"]["allow"]
    assert s.git()[-1] == ["push", "origin", "pilot/nightly"]


@pytest.mark.parametrize("dry", [True, False])
def test_wake_failures_and_fallback_report(s, dry):
    s.seed(dry=dry)
    s.notes().parent.mkdir(parents=True)
    s.notes().write_text("done\n")
    s.ctl(fail_keys={"start": 2, "final": 2})
    assert s.run("resume", SID).returncode == 0
    sess = core.read_session(SID)
    assert sess["wake_failures"] == ["start", "final"] and "ended" in sess
    (rep,) = (s.pilot / "reports").iterdir()
    text = rep.read_text().splitlines()
    assert text[0] == f"# Session {SID}: no verdict: agent wake failed (start, final)"
    assert text[1].startswith("Needs you: yes")
    git = s.git()
    assert git[0][0] == "add" and git[1][:2] == ["commit", "-m"] and "fallback" in git[1][2]
    assert (["push", "origin", "pilot/nightly"] in git) == (not dry)


def test_resume_skips_handled_events(s):
    s.seed()
    s.notes().parent.mkdir(parents=True)
    s.notes().write_text("done\n")
    s.ctl(report=True)
    for key in ("start", "job_ended:x"):
        for state in ("fired", "handled"):
            with open(core.sessions_dir() / SID / "events.jsonl", "a") as f:
                f.write(json.dumps({"t": 1, "key": key, "state": state}) + "\n")
    assert s.run("resume", SID).returncode == 0
    calls = s.calls()
    assert [c["name"] for c in calls] == ["final"] and calls[0]["dry"] == "1"


def test_resume_refuses_ended_session(s):
    s.seed(ended=1)
    assert s.run("resume", SID).returncode == 2 and s.calls() == []


def test_start_refusals(s):
    (core.home() / "STOP").write_text("")
    r = s.run("start", "--dry-run")
    assert r.returncode == 2 and "refused: STOP is set" in r.stderr
    (core.home() / "STOP").unlink()
    s.seed()
    r = s.run("start")
    assert r.returncode == 2 and "active" in r.stderr
    core.write_session({"id": SID, "start_unix": time.time() - 3600, "dry_run": True, "ended": 1})
    core.write_session({"id": "20261120-0100", "start_unix": time.time() - 90000, "dry_run": False,
                        "ended": 1})  # older than 24 h: doesn't count
    for i, dry in enumerate([False, False, True]):
        core.write_session({"id": f"2026112{i}-0100", "start_unix": time.time() - 7200 * (i + 1),
                            "dry_run": dry, "ended": 1})
    r = s.run("start")  # two non-dry in 24 h: refused; the dry one doesn't count
    assert r.returncode == 2 and "24 h" in r.stderr
    assert s.calls() == []


def test_start_allowed_with_one_real_and_dry_sessions(s):
    core.write_session({"id": "20261128-0100", "start_unix": time.time() - 7200, "dry_run": False, "ended": 1})
    core.write_session({"id": "20261128-0200", "start_unix": time.time() - 3600, "dry_run": True, "ended": 1})
    s.ctl(done_on=["start"], report=True)
    assert s.run("start").returncode == 0
    assert s.fired(sorted(p.name for p in core.sessions_dir().iterdir())[-1])[-1] == "final"


def test_three_failed_polls_fire_status_unavailable(s, monkeypatch):
    s.seed()
    fake_bin(s.bindir, "fake_exp", f'''#!/usr/bin/env python3
import sys
from pathlib import Path
c = Path("{s.bindir}/n")
n = int(c.read_text()) + 1 if c.exists() else 1
if sys.argv[1:] == ["status", "--json"]:
    c.write_text(str(n))
    if n <= 3:
        sys.exit(1)
print('{{"session": "{SID}", "dry_run": true, "jobs": [], "window_left_min": 0, "stop": false}}')
''')
    monkeypatch.setenv("PILOT_EXP", str(s.bindir / "fake_exp"))
    s.ctl(report=True)
    assert s.run("resume", SID).returncode == 0
    fired = s.fired()
    assert fired.count("status_unavailable:1") == 1 and fired[-1] == "final"


def test_end_while_running_stops_the_loop(s):
    s.seed()
    s.ctl(end_on=["start"])
    assert s.run("resume", SID).returncode == 0
    assert s.fired() == ["start"]
    sess = core.read_session(SID)
    assert sess["ended_by"] == "end" and not (s.pilot / "reports").exists()
    assert s.git() == []


def test_end_during_a_poll_stops_queued_wakes(s):
    s.seed()
    s.ctl(seeds=True, end_on=["job_ended"])
    assert s.run("resume", SID).returncode == 0
    assert len([k for k in s.fired() if k.startswith("job_ended")]) == 1
    assert "final" not in s.fired()


def test_status_timeout_is_a_failed_poll(s, monkeypatch):
    s.seed()
    fake_bin(s.bindir, "slow_exp", f'''#!/usr/bin/env python3
import sys, time
from pathlib import Path
c = Path("{s.bindir}/n")
if sys.argv[1:] == ["status", "--json"]:
    n = int(c.read_text()) + 1 if c.exists() else 1
    c.write_text(str(n))
    if n <= 3:
        time.sleep(5)
print('{{"session": "{SID}", "dry_run": true, "jobs": [], "window_left_min": 0, "stop": false}}')
''')
    monkeypatch.setenv("PILOT_EXP", str(s.bindir / "slow_exp"))
    monkeypatch.setenv("PILOT_STATUS_TIMEOUT_S", "0.5")
    s.ctl(report=True)
    assert s.run("resume", SID).returncode == 0
    assert "status_unavailable:1" in s.fired() and s.fired()[-1] == "final"


def test_missing_program_md_fails_the_wake(s):
    (s.home / "PROGRAM.md").unlink()
    s.seed()
    s.notes().parent.mkdir(parents=True)
    s.notes().write_text("done\n")
    assert s.run("resume", SID).returncode == 0
    assert core.read_session(SID)["wake_failures"] == ["start", "final"] and s.calls() == []


def done_notes(s):
    s.notes().parent.mkdir(parents=True, exist_ok=True)
    s.notes().write_text("done\n")


def flaky_exp(s, monkeypatch, bad_polls, other_session=None):
    """A PILOT_EXP whose first `bad_polls` json status calls fail; later ones report a closed window."""
    fake_bin(s.bindir, "flaky_exp", f'''#!/usr/bin/env python3
import sys
from pathlib import Path
c = Path("{s.bindir}/n")
if sys.argv[1:] == ["status", "--json"]:
    n = int(c.read_text()) + 1 if c.exists() else 1
    c.write_text(str(n))
    if n <= {bad_polls}:
        if {other_session!r}:
            print('{{"session": "{other_session}", "dry_run": true, "jobs": [], "window_left_min": 0, "stop": false}}')
            sys.exit(0)
        sys.exit(1)
print('{{"session": "{SID}", "dry_run": true, "jobs": [], "window_left_min": 0, "stop": false}}')
''')
    monkeypatch.setenv("PILOT_EXP", str(s.bindir / "flaky_exp"))


def test_failed_wake_is_retried_once(s):
    s.seed()
    done_notes(s)
    s.ctl(fail_keys={"start": 1}, report=True)
    assert s.run("resume", SID).returncode == 0
    assert [c["name"] for c in s.calls()] == ["start", "start", "final"]
    assert "wake_failures" not in core.read_session(SID)
    assert [c["partial"] for c in s.calls()] == [False, True, False]


def test_error_result_with_exit_zero_is_a_failed_wake(s):
    s.seed()
    done_notes(s)
    s.ctl(error_keys=["start"], report=True)
    assert s.run("resume", SID).returncode == 0
    assert core.read_session(SID)["wake_failures"] == ["start"]
    assert [c["name"] for c in s.calls()] == ["start", "start", "final"]


def test_final_without_report_gets_a_committed_fallback(s):
    s.seed()
    done_notes(s)
    s.ctl()
    assert s.run("resume", SID).returncode == 0
    (rep,) = (s.pilot / "reports").iterdir()
    assert rep.read_text().splitlines()[0] == f"# Session {SID}: no verdict: final wrote no report"
    git = s.git()
    assert git[0][0] == "add" and git[1][0] == "commit"
    assert [e["exit"] for e in s.events() if e["state"] == "git"] == [0, 0]


def test_fallback_name_when_report_exists(s):
    s.seed()
    done_notes(s)
    start = core.read_session(SID)["start_unix"]
    rp = s.pilot / "reports" / (time.strftime("%Y-%m-%d-%H%M", time.localtime(start)) + ".md")
    rp.parent.mkdir()
    rp.write_text("agent report\n")
    s.ctl(fail_keys={"final": 2})
    assert s.run("resume", SID).returncode == 0
    assert rp.read_text() == "agent report\n"
    assert s.git()[0] == ["add", str(rp.with_name(rp.stem + "-fallback.md")), str(rp), str(s.notes())]
    assert (rp.with_name(rp.stem + "-fallback.md")).exists()


def test_later_status_outages_only_log(s, monkeypatch):
    s.seed()
    flaky_exp(s, monkeypatch, 6)
    s.ctl(report=True)
    assert s.run("resume", SID).returncode == 0
    assert [k for k in s.fired() if k.startswith("status_unavailable")] == ["status_unavailable:1"]
    assert any(e["key"] == "status_unavailable:2" and e["state"] == "logged" for e in s.events())


def test_hard_deadline_fires_final_during_an_outage(s, monkeypatch):
    late = (4.5 + 1.25 + 140 / 60 + 0.5) * 3600 + 100
    s.seed(start_unix=time.time() - late)
    fake_bin(s.bindir, "dead_exp", "#!/bin/sh\nexit 1\n")
    monkeypatch.setenv("PILOT_EXP", str(s.bindir / "dead_exp"))
    s.ctl(report=True)
    assert s.run("resume", SID).returncode == 0
    assert s.fired() == ["start", "final"] and "ended" in core.read_session(SID)


def test_status_for_another_session_is_a_failed_poll(s, monkeypatch):
    s.seed()
    flaky_exp(s, monkeypatch, 3, other_session="19990101-0000")
    s.ctl(report=True)
    assert s.run("resume", SID).returncode == 0
    assert s.fired().count("status_unavailable:1") == 1 and s.fired()[-1] == "final"


def test_failed_start_with_no_jobs_ends_at_once(s):
    s.seed()
    s.ctl(fail_keys={"start": 2}, report=True)
    assert s.run("resume", SID).returncode == 0
    assert s.fired() == ["start", "final"]


def test_partial_event_is_flagged_in_the_prompt(s):
    s.seed()
    done_notes(s)
    s.ctl(report=True)
    with open(core.sessions_dir() / SID / "events.jsonl", "a") as f:
        f.write(json.dumps({"t": 1, "key": "start", "state": "fired"}) + "\n")
    assert s.run("resume", SID).returncode == 0
    assert [c["partial"] for c in s.calls()] == [True, False]


def test_resume_refuses_while_another_supervisor_lives(s):
    sleeper = subprocess.Popen(["sleep", "30"])
    try:
        s.seed(pid=sleeper.pid)
        r = s.run("resume", SID)
        assert r.returncode == 2 and "still running" in r.stderr and s.calls() == []
    finally:
        sleeper.kill()
    dead = subprocess.Popen(["true"])
    dead.wait()
    s.seed(pid=dead.pid)
    done_notes(s)
    s.ctl(report=True)
    assert s.run("resume", SID).returncode == 0


def test_start_needs_caffeinate_and_a_fresh_folder(s, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    r = s.run("start", "--dry-run", env={"PATH": str(empty), "EXP_HOME": str(core.home())})
    assert r.returncode == 2 and "caffeinate" in r.stderr
    assert not (core.sessions_dir() / "x").exists() and not list(core.sessions_dir().glob("*/session.json"))
    (core.sessions_dir() / time.strftime("%Y%m%d-%H%M")).mkdir(parents=True)
    r = s.run("start", "--dry-run")
    assert r.returncode == 2 and "already exists" in r.stderr


def test_next_at_around_midnight():
    from datetime import datetime
    from pilot import session
    ts = lambda *a: datetime(*a).timestamp()
    assert session.next_at("00:00", ts(2026, 11, 29, 23, 59, 30)) == ts(2026, 11, 30, 0, 0)
    assert session.next_at("00:00", ts(2026, 11, 30, 0, 0, 30)) == ts(2026, 12, 1, 0, 0)
    assert session.next_at("00:01", ts(2026, 11, 30, 0, 0, 30)) == ts(2026, 11, 30, 0, 1)
    assert session.next_at("23:59", ts(2026, 11, 29, 23, 59, 0)) == ts(2026, 11, 30, 23, 59)


def test_exp_wrapper_runs_from_another_cwd(budget, tmp_path, monkeypatch):
    monkeypatch.setenv("PILOT_HOME", str(ROOT))
    r = subprocess.run([str(ROOT / "bin/exp"), "status"], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert (r.returncode, r.stdout.strip()) == (0, "no session")


@pytest.mark.parametrize("dry", [True, False])
def test_supervisor_commits_the_final_report(s, dry):
    s.seed(dry=dry)
    done_notes(s)
    s.ctl(report=True)  # the fake writes the report but never commits it
    assert s.run("resume", SID).returncode == 0
    git = s.git()
    (rep,) = (s.pilot / "reports").iterdir()
    assert git[0] == ["add", str(rep), str(s.notes())] and git[1] == ["commit", "-m", f"report: session {SID}"]
    assert (["push", "origin", "pilot/nightly"] in git) == (not dry)
    assert [e["exit"] for e in s.events() if e["state"] == "git"][:2] == [0, 0]


def test_wake_log_records_permission_denials(s):
    s.seed()
    done_notes(s)
    denial = {"tool_name": "Write", "tool_input": {"file_path": "/x"}}
    s.ctl(report=True, denials=[denial])
    assert s.run("resume", SID).returncode == 0
    wakes = [e for e in s.events() if e["state"] == "wake"]
    assert wakes and all(e["denials"] == [denial] for e in wakes)
