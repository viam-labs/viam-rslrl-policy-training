"""Watchdog: cancels overrun, stuck and ended-session jobs; checks the A100-hour caps from Viam's records."""
import contextlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pilot import core  # noqa: E402


def main() -> int:
    try:
        b = core.budget()
        jobs = [j for j in core.list_jobs() if core.is_loop(j, b)]
    except (core.ViamError, OSError, ValueError, KeyError) as e:
        print(f"watchdog: {e!r}", file=sys.stderr)
        with contextlib.suppress(OSError):
            core.ledger_append({"kind": "watchdog_error", "message": str(e)})
        return 1
    failed = False
    now = core.now()
    try:
        for j in jobs:
            core.settle(j, "watchdog")
    except Exception as e:  # corrupt ledger: skip settling, still cancel
        print(f"settle skipped: {e}", file=sys.stderr)
        failed = True

    done = set()

    def cancel(j, reason):
        nonlocal failed
        if j.id in done or j.status in core.TERMINAL or j.status == "canceling":  # unknown statuses fail closed
            return
        done.add(j.id)
        try:
            core.viam("train", "cancel", "--job-id", j.id)
        except (core.ViamError, OSError) as e:
            failed = True
            print(f"cancel {j.id}: {e}", file=sys.stderr)
            with contextlib.suppress(OSError):
                core.ledger_append({"kind": "watchdog_error", "job_id": j.id, "message": str(e)})
            return
        try:
            core.ledger_append({"kind": "watchdog_cancel", "job_id": j.id,
                                "session": core.session_of(j), "model_version": j.model_version,
                                "reason": reason})
        except OSError as e:
            failed = True
            print(f"ledger: {e}", file=sys.stderr)

    limit = (b["job"]["length_min"] + 10) * 60
    for j in jobs:
        if j.status in core.TERMINAL:
            continue
        if j.started is not None:
            if now - j.started > limit:
                cancel(j, "overrun")
        elif j.created is not None and now - j.created > 3600:
            cancel(j, "pending over 60 min")

    def ended(j):
        try:
            return "ended" in core.read_session(core.session_of(j))
        except (OSError, ValueError):
            return False  # no readable session.json: not ended

    for j in jobs:
        if ended(j):
            cancel(j, "session ended")

    def stop(reason, victims, label):
        nonlocal failed
        for j in victims:
            cancel(j, label)
        try:
            with open(core.home() / "STOP", "x") as f:  # never overwrite an existing STOP
                f.write(reason)
        except FileExistsError:
            pass
        except OSError as e:
            failed = True
            print(f"STOP: {e}", file=sys.stderr)

    # the cap checks allow each job the same 10-minute grace as the overrun rule
    grace = 2 * 10 / 60
    cap = b["session"]["a100_hours"]
    recent = [j for j in jobs if (j.started or j.created or 0) >= now - 86400]
    for sid in sorted({core.session_of(j) for j in recent}):
        mine = [j for j in jobs if core.session_of(j) == sid]
        used = sum(core.used_hours(j, now) for j in mine)
        limit_h = cap + len(mine) * grace
        if used > limit_h and any(j.status not in core.TERMINAL for j in mine):
            stop(f"session {sid} used {used:.1f} A100-h > {limit_h:.1f}", mine, "session cap")
    used = sum(core.used_hours(j, now) for j in recent)
    limit_h = b["session"]["sessions_per_24h"] * cap + len(recent) * grace
    if used > limit_h:
        stop(f"24 h used {used:.1f} A100-h > {limit_h:.1f}", recent, "24-hour cap")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
