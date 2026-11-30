"""The guard: the agent's only path to Viam's training service. Standard library only."""
import argparse
import json
import math
import os
import re
import shutil
import signal
import sys
import tarfile
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pilot import core  # noqa: E402

_mode = os.environ.get("EXP_DRY_RUN", "0")
if _mode not in ("0", "1"):
    print("EXP_DRY_RUN must be 0 or 1", file=sys.stderr)
    sys.exit(2)
DRY = _mode == "1"


def refuse(kind, reason, **fields):
    core.ledger_append({"kind": kind, "ok": False, **fields, "reason": reason})
    print(f"refused: {reason}", file=sys.stderr)
    sys.exit(2)


def viam_fail(e, label="viam error"):
    print(f"{label}: {e}", file=sys.stderr)
    sys.exit(1)


def arg_problem(b, seed, extra):
    spec = b["args"]["seed"]
    if not (isinstance(seed, int) and spec["min"] <= seed <= spec["max"]):
        return f"seed={seed} out of range"
    for k, v in extra.items():
        if k in b["job"]["fixed_args"]:
            return f"{k} is fixed"
        if k not in b["args"] or k == "seed":
            return f"{k} is not allowed"
        spec = b["args"][k]
        ok = re.fullmatch(r"[\w.+-]+", v) is not None
        if ok and "choices" in spec:
            ok = v in map(str, spec["choices"])
        elif ok:
            whole = isinstance(spec["min"], int) and isinstance(spec["max"], int)
            try:
                ok = spec["min"] <= float(v) <= spec["max"] and (not whole or re.fullmatch(r"[+-]?\d+", v) is not None)
            except ValueError:
                ok = False
        if not ok:
            return f"{k}={v} out of range"


def dry_state(es, sid):
    """(ok submits of the session, job ids with dry_seen, job ids with dry_complete)"""
    subs = [e for e in es if e["kind"] == "submit" and e.get("ok") is True and e["session"] == sid
            and e.get("dry_run") is True]
    return (subs, {e["job_id"] for e in es if e["kind"] == "dry_seen"},
            {e["job_id"] for e in es if e["kind"] == "dry_complete"})


def unlisted_submits(es, sid, b, listed):
    """Submits the list may not show yet (or maybe-submitted ones): they count until they age out."""
    settled_vs = {e.get("model_version") for e in es if e["kind"] == "settle"}
    return [e for e in es
            if e["kind"] == "submit" and e.get("session") == sid and e.get("ok") is not False
            and not e.get("dry_run") and e.get("model_version") not in listed | settled_vs
            and core.now() - e["t"] < b["job"]["length_min"] * 60]


def submit(a):
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # a kill mid-submit still reserves
    b = core.budget()
    s = core.active_session()
    sid = s["id"] if s else None
    extra = dict(kv.partition("=")[::2] for kv in a.arg)

    def no(reason):
        refuse("submit", reason, session=sid, seed=a.seed, args=extra)

    if (core.home() / "STOP").exists():
        no("STOP is set")
    if not s:
        no("no active session")
    if s.get("dry_run", False) != DRY:
        no("session mode does not match EXP_DRY_RUN")
    if core.now() > s["start_unix"] + b["session"]["launch_window_h"] * 3600:
        no("launch window closed")
    problem = arg_problem(b, a.seed, extra)
    if problem:
        no(problem)
    jobs = []
    if not DRY:  # settle before taking the lock: settle() locks too
        try:
            jobs = [j for j in core.list_jobs() if core.is_loop(j, b)]
        except core.ViamError as e:
            core.ledger_append({"kind": "submit", "ok": False, "session": sid, "seed": a.seed,
                                "args": extra, "reason": f"viam error: {e}"})
            viam_fail(e)
        for j in jobs:
            core.settle(j, "guard")
    reserve = 2 * b["job"]["length_min"] / 60
    with core.ledger_lock():
        es = core.ledger()
        if DRY:
            subs, _, done = dry_state(es, sid)
            running = sum(e["job_id"] not in done for e in subs)
        else:
            unlisted = unlisted_submits(es, sid, b, {j.model_version for j in jobs})
            running = sum(j.status not in core.TERMINAL for j in jobs) + len(unlisted)
        if running >= b["session"]["max_jobs_running"]:
            no(f"{running} jobs already running")
        settled, reserved = core.session_hours(sid)
        cap = b["session"]["a100_hours"]
        if settled + reserved + reserve > cap + 1e-9:
            no(f"would pass the session cap: {settled + reserved:.2f} of {cap} A100-hours")
        attempts = sum(e["kind"] == "submit" and e.get("ok") is not False and e.get("session") == sid
                       and e.get("seed") == a.seed for e in es)
        if attempts >= 1 + b["session"]["retries_per_seed"]:
            no(f"seed {a.seed} has used its retry")
        mv = f"pilot-{sid}-s{a.seed}" + (f"-r{attempts}" if attempts else "")
        entry = {"kind": "submit", "session": sid, "seed": a.seed, "args": extra, "reserved": reserve,
                 "model_version": mv, "dry_run": DRY}
        if DRY:
            job_id = f"dry-{mv}"
        else:
            v = b["viam"]
            args = {**b["job"]["fixed_args"], "seed": a.seed, **extra}
            try:
                out = core.viam("train", "submit", "custom", "from-registry",
                                "--dataset-id", v["dataset_id"], "--org-id", v["org_id"],
                                "--model-name", v["model_name"], "--model-version", mv,
                                "--script-name", v["script"], "--version", str(v["version"]),
                                "--container-id", v["container_id"],
                                "--args", ",".join(f"{k}={x}" for k, x in args.items()), timeout=90)
                m = re.search(r"Submitted training job with ID (\S+)", out)
                if not m:
                    raise core.ViamError(f"no job ID in: {out.strip()}")
            except (core.ViamError, KeyboardInterrupt) as e:  # maybe submitted: stays reserved
                e = str(e) or "interrupted"
                core.ledger_append({**entry, "ok": None, "job_id": None, "reason": f"viam error: {e}"})
                viam_fail(e)
            job_id = m.group(1)
        core.ledger_append({**entry, "ok": True, "job_id": job_id})
    print(job_id)


def sessions_job_view(b, s):
    """(jobs of session s as dicts, running loop jobs overall). Settles terminal jobs (dry: faked from the ledger)."""
    sid = s["id"]
    rows = []
    if DRY:
        to_settle = []
        with core.ledger_lock():
            subs, seen, done = dry_state(core.ledger(), sid)
            for e in subs:
                jid = e["job_id"]
                if jid in done:
                    status = "completed"
                elif jid in seen:
                    core.ledger_append({"kind": "dry_complete", "job_id": jid})
                    to_settle.append(core.Job(jid, b["viam"]["model_name"], e["model_version"],
                                              b["viam"]["script"], "completed", None, None, None, None, None))
                    status = "completed"
                else:
                    core.ledger_append({"kind": "dry_seen", "job_id": jid})
                    status = "in_progress"
                rows.append({"job_id": jid, "model_version": e["model_version"], "seed": e["seed"],
                             "status": status, "minutes": None, "error": None})
        for j in to_settle:  # settle() takes the lock itself
            core.settle(j, "guard")
        return rows, sum(r["status"] not in core.TERMINAL for r in rows)
    running, listed = 0, set()
    cancels = {e["job_id"]: e["reason"] for e in core.ledger() if e["kind"] == "watchdog_cancel"}
    for j in core.list_jobs():
        if not core.is_loop(j, b):
            continue
        listed.add(j.model_version)
        running += j.status not in core.TERMINAL
        if core.session_of(j) != sid:
            continue
        core.settle(j, "guard")
        mins = None
        if j.started is not None:
            mins = int(max(core.end_of(j, core.now()) - j.started, 0) // 60)
        rows.append({"job_id": j.id, "model_version": j.model_version,
                     "seed": int(core.VERSION_RE.match(j.model_version).group(2)),
                     "status": j.status, "minutes": mins,
                     "error": f"watchdog: {cancels[j.id]}" if j.id in cancels else j.error})
    for e in unlisted_submits(core.ledger(), sid, b, listed):  # pending until they show up in the list
        rows.append({"job_id": e.get("job_id") or e["model_version"], "model_version": e["model_version"],
                     "seed": e["seed"], "status": "pending", "minutes": None, "error": None})
        running += 1
    return rows, running


def newest_session():
    ids = core.session_ids()
    return core.read_session(ids[-1]) if ids else None


def status(a):
    b = core.budget()
    s = core.active_session() or newest_session()
    stop = (core.home() / "STOP").exists()
    if not s:
        if a.json:
            print(json.dumps({"session": None, "dry_run": DRY, "jobs": [], "settled": 0, "reserved": 0,
                              "cap": b["session"]["a100_hours"], "running": 0, "window_left_min": 0,
                              "stop": stop}))
        else:
            print("no session")
        return
    try:
        jobs, running = sessions_job_view(b, s)
    except core.ViamError as e:
        viam_fail(e)
    settled, reserved = core.session_hours(s["id"])
    left = s["start_unix"] + b["session"]["launch_window_h"] * 3600 - core.now()
    left_min = max(0, math.ceil(left / 60))
    cap = b["session"]["a100_hours"]
    if a.json:
        print(json.dumps({"session": s["id"], "dry_run": DRY, "jobs": jobs, "settled": settled,
                          "reserved": reserved, "cap": cap, "running": running,
                          "window_left_min": left_min, "stop": stop}))
        return
    for j in jobs:
        m = "-" if j["minutes"] is None else j["minutes"]
        print(f"{j['job_id']}  {j['model_version']}  {j['status']}  {m}  {j['error'] or '-'}")
    window = f"{left_min} min left" if left_min else "closed"
    print(f"A100-hours: settled {settled:.2f}, reserved {reserved:.2f}, cap {cap} | "
          f"running {running} of {b['session']['max_jobs_running']} | launch window: {window}")


def export(a):
    b = core.budget()
    sub = next((e for e in core.ledger() if e["kind"] == "submit" and e.get("ok") is True
                and e["job_id"] == a.job_id), None)
    if not sub:
        refuse("export", "unknown job", job_id=a.job_id)
    mv = sub["model_version"]
    dest = core.sessions_dir() / sub["session"] / "packages" / mv
    if dest.exists():
        refuse("export", "already exported", job_id=a.job_id)
    tmp = part = None
    try:
        if DRY:
            shutil.copytree(b["dry_run"]["fixture"], dest)
            for p in dest.rglob("config.json"):
                c = json.loads(p.read_text())
                c.setdefault("run", {})["seed"] = sub["seed"]
                p.write_text(json.dumps(c))
        else:
            v = b["viam"]
            tmp = Path(tempfile.mkdtemp())
            part = dest.with_name(dest.name + ".partial")
            core.viam("packages", "export", "--org-id", v["org_id"], "--name", v["model_name"],
                      "--version", mv, "--type", "ml_model", "--destination", str(tmp))
            archives = list(tmp.rglob("*.tar.gz"))
            if not archives:
                raise core.ViamError("no archive in export")
            for p in archives:
                with tarfile.open(p) as t:
                    t.extractall(part, filter="data")
            part.rename(dest)
    except (core.ViamError, tarfile.TarError, OSError) as e:
        label = "viam error" if isinstance(e, core.ViamError) else "export error"
        if DRY:
            shutil.rmtree(dest, ignore_errors=True)  # no half-copied package left behind
        core.ledger_append({"kind": "export", "ok": False, "job_id": a.job_id, "reason": f"{label}: {e}"})
        viam_fail(e, label)
    finally:
        for d in (tmp, part):
            if d:
                shutil.rmtree(d, ignore_errors=True)
    core.ledger_append({"kind": "export", "job_id": a.job_id, "dest": str(dest)})
    print(dest)


def kill(a):
    b = core.budget()
    s = core.active_session()
    ids, failed = [], 0
    if s:
        try:
            if DRY:  # don't advance the fake jobs
                subs, _, done = dry_state(core.ledger(), s["id"])
                ids = [e["job_id"] for e in subs if e["job_id"] not in done]
            else:  # canceling ones are already on their way out
                ids = [j["job_id"] for j in sessions_job_view(b, s)[0] if j["status"] not in core.TERMINAL | {"canceling"}]
        except core.ViamError as e:
            core.ledger_append({"kind": "kill", "ok": False, "session": s["id"], "reason": f"viam error: {e}"})
            viam_fail(e)
        for jid in ids:
            try:
                if not DRY:
                    core.viam("train", "cancel", "--job-id", jid)
            except core.ViamError as e:
                core.ledger_append({"kind": "kill", "ok": False, "session": s["id"], "job_id": jid,
                                    "reason": f"viam error: {e}"})
                print(f"viam error: {e}", file=sys.stderr)
                failed += 1
                continue
            core.ledger_append({"kind": "kill", "session": s["id"], "job_id": jid})
    if not ids:
        core.ledger_append({"kind": "kill", "session": s["id"] if s else None, "job_id": None})
    print(f"killed {len(ids) - failed} job(s)")
    sys.exit(1 if failed else 0)


def main():
    p = argparse.ArgumentParser(prog="exp")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit")
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--arg", action="append", default=[], metavar="key=value")
    s.set_defaults(f=submit)
    s = sub.add_parser("status")
    s.add_argument("--json", action="store_true")
    s.set_defaults(f=status)
    s = sub.add_parser("export")
    s.add_argument("job_id")
    s.set_defaults(f=export)
    sub.add_parser("kill").set_defaults(f=kill)
    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
