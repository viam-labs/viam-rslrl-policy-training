import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from pilot import core
from tests.pilot_fakes import fake_viam, job_line

ROOT = Path(__file__).resolve().parents[1]
S1, S2 = "20261130-2200", "20261129-0900"
MIN = 60


@pytest.fixture
def w(budget, tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    fake_viam(bindir)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    core.write_session({"id": S1, "start_unix": time.time()})
    core.write_session({"id": S2, "start_unix": time.time()})

    def run():
        return subprocess.run([sys.executable, "-I", "pilot/watchdog.py"], cwd=ROOT,
                              capture_output=True, text=True)

    run.set = lambda *lines: (bindir / "list.txt").write_text("\n".join(lines))
    run.fail = lambda **kw: fake_viam(bindir, list_text=(bindir / "list.txt").read_text(), fail=kw)
    def cancelled():
        f = bindir / "viam_calls.jsonl"
        calls = [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []
        return [c[-1] for c in calls if c[2:4] == ["train", "cancel"]]

    run.cancelled = cancelled
    return run


def running(id, minutes, sid=S1, status="IN_PROGRESS", n=1, **kw):
    t = time.time()
    return job_line(id, f"pilot-{sid}-s{n}", status, created=int(t - minutes * MIN - 30),
                    started=int(t - minutes * MIN), **kw)


def kinds(kind):
    return [e for e in core.ledger() if e["kind"] == kind]


def lower_24h_cap(w):
    p = core.home() / "budget.toml"
    p.write_text(p.read_text().replace("sessions_per_24h = 2", "sessions_per_24h = 1"))


def test_overrun(w):
    w.set(running("old", 141), running("ok", 139, n=2))
    assert w().returncode == 0
    assert w.cancelled() == ["old"]
    assert kinds("watchdog_cancel")[0]["reason"] == "overrun"
    assert kinds("watchdog_cancel")[0]["session"]


def test_pending(w):
    t = int(time.time())
    w.set(job_line("stuck", f"pilot-{S1}-s1", "PENDING", created=t - 61 * MIN, started=None),
          job_line("fresh", f"pilot-{S1}-s2", "PENDING", created=t - 59 * MIN, started=None))
    assert w().returncode == 0
    assert w.cancelled() == ["stuck"]


def test_ended_session(w):
    core.write_session({"id": S1, "start_unix": 0, "ended": 1})
    w.set(running("a", 5), running("b", 5, sid=S2), running("c", 5, status="CANCELING", n=3),
          running("u", 5, status="WEIRD", n=4))
    w()
    assert sorted(w.cancelled()) == ["a", "u"]
    assert kinds("watchdog_cancel")[0]["reason"] == "session ended"


def test_session_cap(w):
    w.set(*[running(f"j{i}", 138, n=i) for i in (1, 2, 3, 4)])  # 18.4 > 13 + 4 x 1/3
    w()
    assert sorted(w.cancelled()) == ["j1", "j2", "j3", "j4"]
    assert (core.home() / "STOP").read_text()
    assert {e["reason"] for e in kinds("watchdog_cancel")} == {"session cap"}


def test_under_session_cap(w):
    w.set(*[running(f"j{i}", 138, n=i) for i in (1, 2, 3)])  # 13.8 < 13 + 3 x 1/3 grace
    w()
    assert w.cancelled() == [] and not (core.home() / "STOP").exists()


def test_24h_cap(w):
    lower_24h_cap(w)
    w.set(running("a", 138), running("b", 138, n=2), running("c", 138, sid=S2),
          running("d", 138, n=2, sid=S2))  # each session 9.2; total 18.4 > 13 + 4 x 1/3
    w()
    assert sorted(w.cancelled()) == ["a", "b", "c", "d"]
    assert (core.home() / "STOP").exists()
    assert {e["reason"] for e in kinds("watchdog_cancel")} == {"24-hour cap"}


def test_other_projects_untouched(w):
    w.set(running("m", 500, model_name="other"), running("v", 500, n=1).replace(f"pilot-{S1}-s1", "v2"),
          running("s", 500, script="x:y"))
    w()
    assert w.cancelled() == []


def test_live_session_left_alone(w):
    core.write_session({"id": S1, "start_unix": 0, "pid": 99999999})
    w.set(running("a", 5))
    w()
    assert w.cancelled() == []


def test_settles_terminal_once(w):
    t = int(time.time())
    w.set(job_line("d", f"pilot-{S1}-s1", "COMPLETED", started=t - 600, ended=t - 60))
    w()
    r = subprocess.run([sys.executable, "-I", "pilot/exp.py", "status"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert len(kinds("settle")) == 1 and kinds("settle")[0]["by"] == "watchdog"


def test_viam_error(w):
    w.fail(list="boom")
    r = w()
    assert r.returncode == 1
    assert kinds("watchdog_error")[0]["message"] == "boom"


def test_cancel_error_continues(w):
    w.set(running("a", 150), running("b", 150, n=2))
    w.fail(cancel="nope")
    r = w()
    assert r.returncode == 1
    assert len(kinds("watchdog_error")) == 2


def test_corrupt_ledger_still_cancels(w):
    (core.home() / "ledger.jsonl").write_text("garbage\n")
    w.set(running("a", 150), job_line("d", f"pilot-{S1}-s2", "COMPLETED", ended=1200))
    r = w()
    assert r.returncode == 1 and w.cancelled() == ["a"]


def test_24h_window_excludes_old_jobs(w):
    lower_24h_cap(w)
    t = int(time.time())
    w.set(running("new", 138),  # 4.6 recent; the old 10 would push the sum over 13
          job_line("old", f"pilot-{S2}-s1", "COMPLETED", created=t - 26 * 3600,
                   started=t - 25 * 3600, ended=t - 20 * 3600))
    assert w().returncode == 0
    assert w.cancelled() == [] and not (core.home() / "STOP").exists()


def test_unstarted_job_uses_created(w):
    t = int(time.time())
    w.set(job_line("p", f"pilot-{S1}-s1", "PENDING", created=t - 300, started=None))
    assert w().returncode == 0
    assert w.cancelled() == [] and not (core.home() / "STOP").exists()


def test_corrupt_ledger_cap_still_stops(w):
    (core.home() / "ledger.jsonl").write_text("garbage\n")
    w.set(*[running(f"j{i}", 138, n=i) for i in (1, 2, 3, 4)])
    w()
    assert (core.home() / "STOP").exists() and sorted(w.cancelled()) == ["j1", "j2", "j3", "j4"]


def done_jobs(sid, hours_ago, n=4):
    t = int(time.time())
    return [job_line(f"c{sid}{i}", f"pilot-{sid}-s{i}", "COMPLETED", created=t - hours_ago * 3600 - 60,
                     started=t - hours_ago * 3600, ended=t - hours_ago * 3600 + 135 * MIN)
            for i in range(1, n + 1)]


def test_old_session_not_capped(w):
    w.set(*done_jobs(S2, 30))  # 18 A100-h, but outside the 24 h window
    w()
    assert w.cancelled() == [] and not (core.home() / "STOP").exists()


def test_finished_session_not_capped(w):
    w.set(*done_jobs(S2, 5))  # in window, over the session cap, but nothing running
    w()
    assert w.cancelled() == [] and not (core.home() / "STOP").exists()


def test_unknown_status_overrun(w):
    w.set(running("u", 150, status="WEIRD"))
    w()
    assert w.cancelled() == ["u"] and kinds("watchdog_cancel")[0]["reason"] == "overrun"


def test_existing_stop_kept(w):
    (core.home() / "STOP").write_text("by hand")
    w.set(*[running(f"j{i}", 138, n=i) for i in (1, 2, 3, 4)])
    w()
    assert (core.home() / "STOP").read_text() == "by hand" and len(w.cancelled()) == 4
