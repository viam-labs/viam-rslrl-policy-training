import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from pilot import core
from tests.pilot_fakes import fake_bin, fake_viam, job_line

SID = "20261130-2200"
ROOT = Path(__file__).resolve().parents[1]
RESERVE = 2 * 130 / 60


@pytest.fixture
def g(budget, tmp_path, monkeypatch):
    """Guard runner: fake viam first on PATH, an active session that started a minute ago."""
    bindir = tmp_path / "bin"
    fake_viam(bindir)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv("EXP_DRY_RUN", raising=False)
    core.write_session({"id": SID, "start_unix": time.time() - 60})

    def run(*args, dry=False, session_dry=None):
        sp = core.sessions_dir() / SID / "session.json"  # the session's mode follows the call unless told otherwise
        if sp.exists():
            core.write_session({**json.loads(sp.read_text()), "dry_run": dry if session_dry is None else session_dry})
        env = {**os.environ, **({"EXP_DRY_RUN": "1"} if dry else {})}
        return subprocess.run([sys.executable, "-I", "pilot/exp.py", *args], cwd=ROOT, env=env,
                              capture_output=True, text=True)

    run.bindir = bindir
    run.calls = lambda: [json.loads(l) for l in (bindir / "viam_calls.jsonl").read_text().splitlines()] \
        if (bindir / "viam_calls.jsonl").exists() else []
    run.submits = lambda: [c for c in run.calls() if c[2:4] == ["train", "submit"]]
    run.set_list = lambda *lines: (bindir / "list.txt").write_text("\n".join(lines))
    return run


def entries(kind):
    return [e for e in core.ledger() if e["kind"] == kind]


def refused(g, reason, *args):
    before = len(g.submits())
    r = g("submit", *args)
    assert len(g.submits()) == before
    assert r.returncode == 2 and f"refused: {reason}" in r.stderr
    e = entries("submit")[-1]
    assert e["ok"] is False and e["reason"] == reason


def test_stop(g):
    (core.home() / "STOP").write_text("")
    refused(g, "STOP is set", "--seed", "1")


def test_no_session(g):
    (core.sessions_dir() / SID / "session.json").unlink()
    refused(g, "no active session", "--seed", "1")


def test_window_closed(g):
    core.write_session({"id": SID, "start_unix": time.time() - 5 * 3600})
    refused(g, "launch window closed", "--seed", "1")


@pytest.mark.parametrize("args,reason", [
    (["--seed", "0"], "seed=0 out of range"),
    (["--seed", "11"], "seed=11 out of range"),
    (["--seed", "1", "--arg", "algo=ppo"], "algo is fixed"),
    (["--seed", "1", "--arg", "lr=1"], "lr is not allowed"),
    (["--seed", "1", "--arg", "seed=2"], "seed is not allowed"),
])
def test_arg_refusals(g, args, reason):
    refused(g, reason, *args)
    assert g.submits() == []


def test_arg_ranges(budget, g):
    b = core.home() / "budget.toml"
    b.write_text(b.read_text().replace("[args]", '[args]\nlr = { min = 0.1, max = 1 }\nmode = { choices = ["a", "b"] }'))
    refused(g, "lr=2 out of range", "--seed", "1", "--arg", "lr=2")
    refused(g, "lr=x out of range", "--seed", "1", "--arg", "lr=x")
    refused(g, "mode=c out of range", "--seed", "1", "--arg", "mode=c")
    assert g("submit", "--seed", "1", "--arg", "lr=0.5", "--arg", "mode=a").returncode == 0
    assert g.submits()[0][-1].endswith("seed=1,lr=0.5,mode=a")


def test_running_limit(g):
    g.set_list(job_line("a", "pilot-20260101-0000-s1", "IN_PROGRESS"),
               job_line("b", "pilot-20260101-0000-s2", "CANCELING"))
    refused(g, "2 jobs already running", "--seed", "1")
    assert g.submits() == []


def test_running_ignores_others_and_terminal(g):
    g.set_list(job_line("a", "pilot-20260101-0000-s1", "IN_PROGRESS", model_name="other"),
               job_line("b", "pair-110min-eval-1", "IN_PROGRESS"),
               job_line("c", "pilot-20260101-0000-s2", "COMPLETED", ended=2000),
               job_line("d", "pilot-20260101-0000-s3", "IN_PROGRESS"))
    assert g("submit", "--seed", "1").returncode == 0
    assert [e["job_id"] for e in entries("settle")] == ["c"]


def seed_ledger(n, ok=True, settle=None):
    for i in range(n):
        core.ledger_append({"kind": "submit", "ok": ok, "session": SID, "seed": i + 1, "job_id": f"j{i}",
                            "reserved": RESERVE, "model_version": f"pilot-{SID}-s{i + 1}"})
    for jid, h in (settle or {}).items():
        core.ledger_append({"kind": "settle", "session": SID, "job_id": jid, "a100_hours": h,
                            "model_version": f"pilot-{SID}-s{int(jid[1:]) + 1}"})


def max_jobs(n):
    b = core.home() / "budget.toml"
    b.write_text(b.read_text().replace("max_jobs_running = 2", f"max_jobs_running = {n}"))


def test_cap(g):
    max_jobs(3)
    seed_ledger(2)
    assert g("submit", "--seed", "3").returncode == 0  # 3 x 4.33 = 13.0 fits at cap 13


def test_cap_retry_fits_after_settle(g):
    max_jobs(3)
    seed_ledger(2, settle={"j0": 1.0})
    assert g("submit", "--seed", "1").returncode == 0


def test_cap_refused(g):
    max_jobs(3)
    b = core.home() / "budget.toml"
    b.write_text(b.read_text().replace("a100_hours = 13", "a100_hours = 12"))
    seed_ledger(2)
    refused(g, "would pass the session cap: 8.67 of 12 A100-hours", "--seed", "3")


def test_happy_path_and_retry(g):
    r = g("submit", "--seed", "1")
    assert r.returncode == 0 and r.stdout.strip() == "job1"
    assert g.submits()[0][2:] == [
        "train", "submit", "custom", "from-registry", "--dataset-id", "6581c38d39e1f5ebd5bc0e0f",
        "--org-id", "16518049-9dd3-479f-9644-c5d112aa42d8", "--model-name", "mug-push-sac-pilot",
        "--model-version", f"pilot-{SID}-s1", "--script-name",
        "16518049-9dd3-479f-9644-c5d112aa42d8:mug-push-train", "--version", "15",
        "--container-id", "e30ec691-a333-4d65-a8df-e3e7b18dc316", "--args",
        "algo=pair,time_limit_min=110,job_limit_min=130,sac_network=residual,seed=1"]
    e = entries("submit")[0]
    assert e["ok"] is True and e["job_id"] == "job1" and e["reserved"] == pytest.approx(RESERVE) and not e["dry_run"]
    assert g("submit", "--seed", "1").stdout.strip() == "job2"
    g.set_list(job_line("job1", f"pilot-{SID}-s1", "COMPLETED", ended=2000),
               job_line("job2", f"pilot-{SID}-s1-r1", "COMPLETED", ended=2000))
    assert g.submits()[1][g.submits()[1].index("--model-version") + 1] == f"pilot-{SID}-s1-r1"
    refused(g, "seed 1 has used its retry", "--seed", "1")


def test_viam_error_on_submit_stays_reserved(g):
    fake_viam(g.bindir, fail={"submit": "quota"})
    r = g("submit", "--seed", "1")
    assert r.returncode == 1 and "viam error: quota" in r.stderr
    e = entries("submit")[0]
    assert e["ok"] is None and e["job_id"] is None and e["reason"] == "viam error: quota"
    assert core.session_hours(SID)[1] == pytest.approx(RESERVE)
    fake_viam(g.bindir)
    assert g("submit", "--seed", "1").returncode == 0  # attempt 2 ...
    g.set_list(job_line("job1", f"pilot-{SID}-s1-r1", "COMPLETED", ended=2000))
    refused(g, "seed 1 has used its retry", "--seed", "1")  # ... counted the maybe


def test_corrupt_ledger_fails_closed(g):
    (core.home() / "ledger.jsonl").write_text("garbage\n")
    r = g("submit", "--seed", "1")
    assert r.returncode != 0 and g.submits() == []


def status(g, dry=False):
    return json.loads(g("status", "--json", dry=dry).stdout)


def test_status_settles_once(g):
    seed_ledger(1)
    g.set_list(job_line("j0", f"pilot-{SID}-s1", "CANCELED", started=1100, last_modified=1100 + 600))
    for _ in range(2):
        s = status(g)
    assert s["jobs"][0]["status"] == "canceled" and s["running"] == 0 and s["stop"] is False
    st = entries("settle")
    assert len(st) == 1 and st[0]["a100_hours"] == pytest.approx(2 * 10 / 60)
    assert s["settled"] == pytest.approx(2 * 10 / 60) and s["cap"] == 13 and s["window_left_min"] > 0


def test_status_text_and_no_session(g):
    seed_ledger(1)
    g.set_list(job_line("j0", f"pilot-{SID}-s1", "IN_PROGRESS", started=int(time.time()) - 600))
    out = g("status").stdout
    assert f"j0  pilot-{SID}-s1  in_progress  10  -" in out and "running 1 of 2" in out
    (core.sessions_dir() / SID / "session.json").unlink()
    r = g("status")
    assert r.returncode == 0 and r.stdout.strip() == "no session"
    assert status(g)["session"] is None


def test_export_real_and_twice(g):
    g("submit", "--seed", "1")
    r = g("export", "job1")
    dest = core.sessions_dir() / SID / "packages" / f"pilot-{SID}-s1"
    assert r.returncode == 0 and r.stdout.strip() == str(dest)
    assert (dest / "eval.json").exists() and (dest / "config.json").exists()
    export_call = [c for c in g.calls() if c[2:4] == ["packages", "export"]][0]
    assert export_call[export_call.index("--version") + 1] == f"pilot-{SID}-s1"
    r = g("export", "job1")
    assert r.returncode == 2 and "refused: already exported" in r.stderr
    assert g("export", "nope").returncode == 2


def test_export_dry_rewrites_seed(g, tmp_path):
    fx = tmp_path / "fixture"
    fx.mkdir()
    (fx / "config.json").write_text(json.dumps({"run": {"seed": 0}}))
    g("submit", "--seed", "3", dry=True)
    assert g("export", "dry-" + f"pilot-{SID}-s3", dry=True).returncode == 0
    p = core.sessions_dir() / SID / "packages" / f"pilot-{SID}-s3" / "config.json"
    assert json.loads(p.read_text())["run"]["seed"] == 3


def test_kill_with_stop(g):
    seed_ledger(2)
    (core.home() / "STOP").write_text("")
    g.set_list(job_line("j0", f"pilot-{SID}-s1", "IN_PROGRESS"),
               job_line("j1", f"pilot-{SID}-s2", "COMPLETED", ended=2000),
               job_line("x", "pilot-20260101-0000-s1", "IN_PROGRESS"),
               job_line("y", "pair-110min-eval-1", "IN_PROGRESS"))
    assert g("kill").returncode == 0
    cancels = [c for c in g.calls() if c[2:4] == ["train", "cancel"]]
    assert [c[-1] for c in cancels] == ["j0"]
    assert [e["job_id"] for e in entries("kill")] == ["j0"]


def test_dry_run(g, tmp_path):
    (tmp_path / "fixture").mkdir()
    assert g("submit", "--seed", "1", dry=True).stdout.strip() == f"dry-pilot-{SID}-s1"
    e = entries("submit")[0]
    assert e["dry_run"] is True
    first, second, third = (status(g, dry=True) for _ in range(3))
    assert first["jobs"][0]["status"] == "in_progress" and first["running"] == 1
    assert second["jobs"][0]["status"] == "completed" and third["jobs"][0]["status"] == "completed"
    assert [e["kind"] for e in core.ledger() if e["kind"].startswith(("dry_", "settle"))] == \
        ["dry_seen", "dry_complete", "settle"]
    assert entries("settle")[0]["a100_hours"] == 0
    assert g("export", f"dry-pilot-{SID}-s1", dry=True).returncode == 0
    assert g("kill", dry=True).returncode == 0
    assert g.calls() == []


def test_kill_viam_errors(g):
    seed_ledger(1)
    fake_viam(g.bindir, fail={"list": "no auth"})
    r = g("kill")
    assert r.returncode == 1 and "viam error: no auth" in r.stderr
    e = entries("kill")[-1]
    assert e["ok"] is False and e["reason"] == "viam error: no auth"
    fake_viam(g.bindir, list_text=job_line("j0", f"pilot-{SID}-s1", "IN_PROGRESS"), fail={"cancel": "denied"})
    r = g("kill")
    assert r.returncode == 1 and entries("kill")[-1]["reason"] == "viam error: denied"


def test_export_failure_leaves_nothing(g):
    g("submit", "--seed", "1")
    pk = core.sessions_dir() / SID / "packages"
    fake_viam(g.bindir, fail={"export": "boom"})
    assert g("export", "job1").returncode == 1
    bad = ('#!/bin/sh\nwhile [ "$1" != --destination ]; do shift; done\n'
           'mkdir -p "$2/m" && echo junk > "$2/m/x.tar.gz"\n')
    fake_bin(g.bindir, "viam", bad)
    r = g("export", "job1")
    assert r.returncode == 1 and "export error:" in r.stderr
    assert entries("export")[-1]["ok"] is False
    assert not pk.exists() or list(pk.iterdir()) == []
    fake_viam(g.bindir)
    assert g("export", "job1").returncode == 0  # a retry can run


def one_slot(g, **entry):
    max_jobs(1)
    core.ledger_append({"kind": "submit", "session": SID, "seed": 1, "reserved": RESERVE, **entry})


def test_unlisted_submit_counts_as_running(g):
    one_slot(g, ok=True, job_id="j0", model_version=f"pilot-{SID}-s1")
    refused(g, "1 jobs already running", "--seed", "2")


def test_maybe_submitted_counts_as_running(g):
    one_slot(g, ok=None, job_id=None, model_version=f"pilot-{SID}-s1")
    refused(g, "1 jobs already running", "--seed", "2")


def test_sigterm_during_submit_reserves(g):
    fake_bin(g.bindir, "viam", '#!/bin/sh\n[ "$4" = list ] && exit 0\ntouch "$(dirname "$0")/started"\nexec sleep 30\n')
    p = subprocess.Popen([sys.executable, "-I", "pilot/exp.py", "submit", "--seed", "1"], cwd=ROOT,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    for _ in range(100):
        if (g.bindir / "started").exists():
            break
        time.sleep(0.1)
    p.terminate()
    err = p.communicate(timeout=10)[1]
    assert p.returncode == 1, err.decode()
    assert entries("submit")[0]["ok"] is None and core.session_hours(SID)[1] == pytest.approx(RESERVE)


def test_dry_ignores_real_submits(g):
    core.ledger_append({"kind": "submit", "ok": True, "session": SID, "seed": 1, "job_id": "real",
                        "model_version": f"pilot-{SID}-s1", "reserved": RESERVE, "dry_run": False})
    for _ in range(3):
        assert status(g, dry=True)["jobs"] == []
    assert [e for e in core.ledger() if e["kind"] in ("settle", "dry_seen", "dry_complete")] == []


def test_kill_skips_canceling_and_continues(g):
    seed_ledger(2)
    g.set_list(job_line("j0", f"pilot-{SID}-s1", "IN_PROGRESS"),
               job_line("j1", f"pilot-{SID}-s2", "IN_PROGRESS"),
               job_line("j2", f"pilot-{SID}-s3", "CANCELING"))
    fake_bin(g.bindir, "viam", (g.bindir / "viam").read_text().replace(
        'if word == "list":', 'if word == "cancel" and argv[-1] == "j0":\n    print("denied", file=sys.stderr)\n    sys.exit(1)\nif word == "list":'))
    r = g("kill")
    assert r.returncode == 1
    assert [c[-1] for c in g.calls() if c[2:4] == ["train", "cancel"]] == ["j0", "j1"]
    ks = entries("kill")
    assert ks[0]["ok"] is False and ks[0]["job_id"] == "j0" and ks[1]["job_id"] == "j1"


@pytest.mark.parametrize("arg", ["lr=0.5,seed=9", "mode=a b", "lr=1.5", "n=1.5"])
def test_arg_charset_and_int_ranges(g, arg):
    b = core.home() / "budget.toml"
    b.write_text(b.read_text().replace("[args]", '[args]\nlr = { min = 0.1, max = 1 }\nmode = { choices = ["a b", 3] }\nn = { min = 1, max = 4 }'))
    k, v = arg.split("=", 1)
    refused(g, f"{k}={v} out of range", "--seed", "1", "--arg", arg)


def test_int_choices(g):
    b = core.home() / "budget.toml"
    b.write_text(b.read_text().replace("[args]", '[args]\nmode = { choices = [3] }'))
    assert g("submit", "--seed", "1", "--arg", "mode=3").returncode == 0


def test_export_no_archive(g):
    g("submit", "--seed", "1")
    fake_bin(g.bindir, "viam", '#!/bin/sh\nexit 0\n')
    r = g("export", "job1")
    assert r.returncode == 1 and "no archive in export" in r.stderr
    assert entries("export")[-1]["reason"] == "viam error: no archive in export"


def test_bad_dry_mode(g, monkeypatch):
    monkeypatch.setenv("EXP_DRY_RUN", "yes")
    r = g("status")
    assert r.returncode == 2 and "EXP_DRY_RUN must be 0 or 1" in r.stderr


def test_status_running_counts_other_sessions(g):
    g.set_list(job_line("old", "pilot-20260101-0000-s1", "IN_PROGRESS"))
    s = status(g)
    assert s["running"] == 1 and s["jobs"] == []


def test_window_edge(g):
    core.write_session({"id": SID, "start_unix": time.time() - 4.5 * 3600 + 5})
    assert g("submit", "--seed", "1").returncode == 0


def test_old_maybe_submitted_ages_out(g):
    max_jobs(1)
    e = {"kind": "submit", "session": SID, "seed": 1, "reserved": RESERVE, "ok": None, "job_id": None,
         "model_version": f"pilot-{SID}-s1", "t": time.time() - 131 * 60}
    (core.home() / "ledger.jsonl").write_text(json.dumps(e) + "\n")
    assert g("submit", "--seed", "2").returncode == 0


def test_unlisted_fresh_submit_shows_pending_in_status(g):
    core.ledger_append({"kind": "submit", "session": SID, "seed": 1, "reserved": RESERVE, "ok": True,
                        "job_id": "j0", "model_version": f"pilot-{SID}-s1"})
    st = status(g)
    assert st["running"] == 1
    assert st["jobs"] == [{"job_id": "j0", "model_version": f"pilot-{SID}-s1", "seed": 1,
                           "status": "pending", "minutes": None, "error": None}]
    assert "j0" in g("status").stdout


def test_submit_refuses_a_session_mode_mismatch(g):
    r = g("submit", "--seed", "1", dry=True, session_dry=False)
    assert r.returncode == 2 and "session mode does not match EXP_DRY_RUN" in r.stderr
    r = g("submit", "--seed", "1", dry=False, session_dry=True)
    assert r.returncode == 2 and "session mode does not match EXP_DRY_RUN" in r.stderr
    assert entries("submit")[-1]["reason"] == "session mode does not match EXP_DRY_RUN"
    assert g.submits() == [] and not [e for e in entries("submit") if e.get("ok")]


def test_dry_export_expands_a_tilde_fixture(g, tmp_path, monkeypatch):
    home = tmp_path / "h"
    (home / "fix").mkdir(parents=True)
    (home / "fix" / "config.json").write_text(json.dumps({"run": {"seed": 0}}))
    p = core.home() / "budget.toml"
    p.write_text(p.read_text().replace(f'"{tmp_path}/fixture"', '"~/fix"'))
    monkeypatch.setenv("HOME", str(home))
    g("submit", "--seed", "1", dry=True)
    assert g("export", f"dry-pilot-{SID}-s1", dry=True).returncode == 0


def test_dry_export_oserror_is_logged(g):  # the fixture folder doesn't exist
    g("submit", "--seed", "1", dry=True)
    r = g("export", f"dry-pilot-{SID}-s1", dry=True)
    assert r.returncode == 1 and "export error:" in r.stderr
    e = entries("export")[-1]
    assert e["ok"] is False and e["reason"].startswith("export error:")
    assert not (core.sessions_dir() / SID / "packages" / f"pilot-{SID}-s1").exists()


def test_status_shows_watchdog_cancel_and_kill_logs_session(g):
    seed_ledger(1)
    core.ledger_append({"kind": "watchdog_cancel", "job_id": "j0", "session": SID, "reason": "overrun"})
    g.set_list(job_line("j0", f"pilot-{SID}-s1", "CANCELED", started=1100, last_modified=1700))
    assert status(g)["jobs"][0]["error"] == "watchdog: overrun"
    g.set_list(job_line("j0", f"pilot-{SID}-s1", "IN_PROGRESS"))
    assert g("kill").returncode == 0
    assert entries("kill")[-1]["session"] == SID
