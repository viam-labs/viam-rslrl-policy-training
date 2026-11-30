import json
import os

import pytest

from pilot import core
from tests.pilot_fakes import fake_bin, fake_viam, job_line

def test_parse_jobs():
    text = "\n".join([
        "some header",
        job_line("a", "pilot-20261130-2200-s1", "COMPLETED", started=1100, ended=5000, last_modified=5100),
        job_line("b", "pilot-20261130-2200-s2", "CANCELED", started=1100, last_modified=3000),
        job_line("c", "pilot-20261130-2200-s3", "FAILED", started=None, error="internal error while training"),
    ])
    a, b, c = core.parse_jobs(text)
    assert (a.id, a.status, a.started, a.ended, a.last_modified) == ("a", "completed", 1100, 5000, 5100)
    assert (b.status, b.ended, b.last_modified, b.error) == ("canceled", None, 3000, None)
    assert (c.status, c.error, c.started) == ("failed", "internal error while training", None)
    assert a.model_version == "pilot-20261130-2200-s1" and a.created == 1000


def test_is_loop(budget):
    p = lambda **kw: core.parse_jobs(job_line("x", kw.pop("v", "pilot-20261130-2200-s1"), **kw))[0]
    assert core.is_loop(p(), budget)
    assert not core.is_loop(p(model_name="other"), budget)
    assert not core.is_loop(p(script="org:other-script"), budget)
    assert not core.is_loop(p(v="pair-110min-eval-1"), budget)


def test_session_of():
    assert core.session_of("pilot-20261130-2200-s2-r1") == "20261130-2200"
    assert core.session_of("pair-110min-eval-1") is None


def job(**kw):
    return core.parse_jobs(job_line("x", "pilot-20261130-2200-s1", **kw))[0]


def test_used_hours():
    assert core.used_hours(job(status="PENDING", started=None), 9999) == 0
    assert core.used_hours(job(started=0, ended=127 * 60), 0) == pytest.approx(2 * 127 / 60)
    assert core.used_hours(job(started=0, ended=126 * 60 + 1), 0) == pytest.approx(2 * 127 / 60)
    assert core.used_hours(job(status="CANCELED", started=0, last_modified=600), 0) == pytest.approx(2 * 10 / 60)
    assert core.used_hours(job(status="IN_PROGRESS", started=0), 1800) == pytest.approx(1.0)


def test_settle_once(budget):
    j = job(started=0, ended=3600)
    assert core.settle(j, "guard") is True
    assert core.settle(j, "watchdog") is False
    assert core.settle(job(status="IN_PROGRESS", started=0), "guard") is False
    e = [x for x in core.ledger() if x["kind"] == "settle"]
    assert len(e) == 1 and e[0]["by"] == "guard" and e[0]["a100_hours"] == pytest.approx(2.0)
    assert e[0]["session"] == "20261130-2200"


def test_session_hours(budget):
    r = 2 * 130 / 60
    for jid in ("a", "b"):
        core.ledger_append({"kind": "submit", "ok": True, "session": "S1", "job_id": jid, "reserved": r})
    core.ledger_append({"kind": "submit", "ok": True, "session": "S2", "job_id": "z", "reserved": r})
    core.ledger_append({"kind": "submit", "ok": False, "session": "S1", "reserved": r})
    core.ledger_append({"kind": "settle", "session": "S1", "job_id": "a", "a100_hours": 1.0})
    settled, reserved = core.session_hours("S1")
    assert settled == 1.0 and reserved == pytest.approx(r)


def test_session_hours_releases_maybe_submitted_once_settled(budget):
    r = 2 * 130 / 60
    core.ledger_append({"kind": "submit", "ok": None, "session": "S1", "job_id": None,
                        "model_version": "pilot-S1-s1", "reserved": r})
    assert core.session_hours("S1") == (0, pytest.approx(r))
    core.ledger_append({"kind": "settle", "session": "S1", "job_id": "real", "model_version": "pilot-S1-s1",
                        "a100_hours": 1.0})
    assert core.session_hours("S1") == (1.0, 0)


def test_budget_expands_tilde(budget, monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path / "h"))
    p = core.home() / "budget.toml"
    p.write_text(p.read_text().replace(f'"{tmp_path}/fixture"', '"~/fix"').replace(f'"{tmp_path}/pilot"', '"~/pilot"'))
    b = core.budget()
    assert b["dry_run"]["fixture"] == str(tmp_path / "h/fix") and b["paths"]["pilot_worktree"] == str(tmp_path / "h/pilot")


def test_active_session(budget):
    assert core.active_session() is None
    core.write_session({"id": "20261130-2200", "start_unix": 1})
    core.write_session({"id": "20261201-2200", "start_unix": 2})
    assert core.active_session()["id"] == "20261201-2200"
    core.write_session({"id": "20261201-2200", "start_unix": 2, "ended": 3})
    assert core.active_session()["id"] == "20261130-2200"
    core.write_session({"id": "20261130-2200", "start_unix": 1, "ended": 3})
    assert core.active_session() is None


def test_viam(budget, tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    fake_viam(bindir, list_text=job_line("a", "pilot-20261130-2200-s1"))
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    assert core.viam("train", "cancel", "--job-id", "a").strip() == "ok"
    assert json.loads((bindir / "viam_calls.jsonl").read_text().splitlines()[0])[:2] == ["--profile", "pilot"]
    assert [j.id for j in core.list_jobs()] == ["a"]
    fake_viam(bindir, fail="boom: no auth")
    with pytest.raises(core.ViamError, match="boom: no auth"):
        core.viam("train", "list")


def test_viam_missing_binary(budget, tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    with pytest.raises(core.ViamError, match="viam train list"):
        core.viam("train", "list", "--org-id", "x")


def test_viam_empty_failure(budget, tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    fake_bin(bindir, "viam", "#!/bin/sh\nexit 3\n")
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    with pytest.raises(core.ViamError, match="^exit 3$"):
        core.viam("train", "list")


def test_fake_viam_per_command_fail_and_counter(budget, tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    fake_viam(bindir, fail={"cancel": "nope"})
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    assert "job1" in core.viam("train", "submit", "custom")
    assert "job2" in core.viam("train", "submit", "custom")
    with pytest.raises(core.ViamError, match="nope"):
        core.viam("train", "cancel", "--job-id", "a")


def test_ledger_missing_and_corrupt(budget):
    assert core.ledger() == []
    e = {"kind": "x"}
    out = core.ledger_append(e)
    assert out["kind"] == "x" and "t" in out
    assert e == {"kind": "x"}
    (core.home() / "ledger.jsonl").open("a").write("{corrupt\n")
    with pytest.raises(ValueError):
        core.ledger()


def test_tricky_error_text():
    nasty = r'bad \"quote\" {z} training_started:{seconds:1'
    [j] = core.parse_jobs(job_line("e", "pilot-20261130-2200-s1", "FAILED", started=None, error=nasty))
    assert j.error == nasty and j.started is None and j.status == "failed"


def test_used_hours_terminal_no_end():
    j = job(status="FAILED", started=0, last_modified=None)
    assert core.used_hours(j, 600) == pytest.approx(2 * 10 / 60)


def test_active_session_ignores_odd_folders(budget):
    (core.sessions_dir() / "junk").mkdir(parents=True)
    (core.sessions_dir() / "junk" / "session.json").write_text('{"id": "junk"}')
    assert core.active_session() is None
