"""Judge a pilot session: PPO vs SAC from model packages' config.json and eval.json. Standard library only.

uv run python scripts/compare.py <package dir>... [--json out.json | --json -]
Every dir holding a config.json (a paired job's ppo/ and sac/ too) is one run. The verdict is on final
success at full difficulty, median and range across seeds. See
docs/superpowers/specs/2026-11-29-sac-vs-ppo-eval-harness-design.md.

Exit code: 0 when there is a verdict (PPO better, SAC better, no clear difference); 2 when there is none
(no verdict, not enough seeds, no runs found). Any failed or missing run, or a duplicate training seed, means no
verdict. To resolve a retried job, pass only the run dirs you want judged (not the parent holding both attempts).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

MIN_SEEDS = 3
VERDICTS = ("PPO better", "SAC better", "no clear difference")


def read_json(path: Path):
    """(data, None) or (None, error text); data is always a dict."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        return None, str(e)
    return (data, None) if isinstance(data, dict) else (None, "not a JSON object")


def load_runs(dirs: list[Path]) -> list[dict]:
    runs = []
    for d in dirs:
        for cfg in sorted(Path(d).rglob("config.json")):
            if "tmp" in cfg.relative_to(d).parts:  # training's logs copy, not a package
                continue
            c, cerr = read_json(cfg)
            ev, everr = None, None
            if (cfg.parent / "eval.json").exists():
                ev, everr = read_json(cfg.parent / "eval.json")
            c = c or {}
            run = c.get("run")
            runs.append({"path": str(cfg.parent), "task": c.get("task"), "run": run if isinstance(run, dict) else {},
                         "eval": ev, "config_error": cerr, "eval_error": everr})
    for r in runs:
        r["problem"] = problem(r)
    return runs


def problem(r: dict) -> str | None:
    e = r["eval"]
    if r["config_error"]:
        return "unreadable config.json: " + r["config_error"]
    if not r["run"].get("algo"):
        return "config.json has no run record"
    if r["run"].get("seed") is None:
        return "run record has no seed"
    if r["eval_error"]:
        return "unreadable eval.json: " + r["eval_error"]
    if e is None:
        return "no eval.json"
    meta = e.get("meta") or {}
    if meta.get("error") not in (None, False):
        lines = str(meta["error"]).strip().splitlines()
        return "eval failed: " + (lines[-1].strip() if lines else "(no message)")  # a traceback's last line names the error
    if not (e.get("onnx_parity") or {}).get("pass"):
        return "ONNX parity failed"
    if not isinstance(e.get("final"), dict) or e["final"].get("success") is None:
        return "eval.json has no final results"
    return None


def fairness(runs: list[dict]) -> list[dict]:
    reasons = []

    def same(check, label, key):
        vals = sorted({json.dumps(key(r)) for r in runs})
        if len(vals) > 1:
            reasons.append({"check": check, "detail": f"{label} differs across runs: {', '.join(vals)}"})

    same("task", "task", lambda r: r["task"])
    same("num_envs", "num_envs", lambda r: r["run"].get("num_envs"))
    same("time_limit_min", "time_limit_min", lambda r: r["run"].get("time_limit_min"))
    same("stop_reason", "stop reason", lambda r: r["run"].get("stopped"))
    same("eval_settings", "eval seed and episodes", lambda r: [((r["eval"] or {}).get("meta") or {}).get(k)
                                                               for k in ("eval_seed", "episodes_final", "episodes_sweep")])
    sac = [r for r in runs if r["run"].get("algo") == "sac"]
    if len({json.dumps(r["run"].get("sac"), sort_keys=True) for r in sac}) > 1:
        reasons.append({"check": "sac_settings", "detail": "SAC settings differ across runs: "
                        + ", ".join(sorted({json.dumps(r["run"].get("sac"), sort_keys=True) for r in sac}))})
    seeds = {a: sorted(r["run"]["seed"] for r in runs if r["run"].get("algo") == a) for a in ("ppo", "sac")}
    if seeds["ppo"] != seeds["sac"]:
        reasons.append({"check": "seed_pairing",
                        "detail": f"training seeds don't pair up: ppo {seeds['ppo']}, sac {seeds['sac']}"})
    return reasons


def duplicate_seeds(runs: list[dict]) -> list[dict]:
    by = {}
    for r in runs:
        if r["run"].get("algo") and r["run"].get("seed") is not None:
            by.setdefault((r["run"]["algo"], r["run"]["seed"]), []).append(r["path"])
    return [{"check": "duplicate_seed", "detail": f"duplicate seed {seed} for {algo}: {', '.join(paths)}"}
            for (algo, seed), paths in by.items() if len(paths) > 1]


def spread(xs: list[float]) -> dict | None:
    return {"median": round(statistics.median(xs), 4), "min": min(xs), "max": max(xs)} if xs else None


def summarize(runs: list[dict]) -> dict:
    out = {}
    for algo in ("ppo", "sac"):
        rs = [r for r in runs if r["run"].get("algo") == algo and not r["problem"]]
        finals = [r["eval"]["final"] for r in rs]
        reached = [r["eval"]["time_to_80"] for r in rs if r["eval"].get("time_to_80")]
        unmeasured = sum(((r["eval"].get("meta") or {}).get("time_to_80_measured")) is False for r in rs)
        terms = sorted({t for f in finals for t in (f.get("ends") or {})})
        gaps = [p["success"] - p["train_success"] for r in rs for p in (r["eval"].get("sweep") or [])
                if p.get("at_train_difficulty") and p.get("train_success") is not None and p.get("success") is not None]
        out[algo] = {
            "n": len(rs), "seeds": sorted(r["run"]["seed"] for r in rs),
            "success": spread([f["success"] for f in finals]),
            "time_to_80": {"reached": len(reached), "of": len(rs), "not_measured": unmeasured,
                           "train_min": spread([t["train_min"] for t in reached if t.get("train_min") is not None]),
                           "env_steps": spread([t["env_steps"] for t in reached if t.get("env_steps") is not None])},
            "ends": {t: spread([(f["ends"].get(t, 0) / f["episodes"]) for f in finals if f.get("episodes")])
                     for t in terms},
            "mean_length_s": spread([f["mean_length_s"] for f in finals if f.get("mean_length_s") is not None]),
            "noise_gap": round(sum(gaps) / len(gaps), 4) if gaps else None,
        }
    return out


def verdict(algos: dict, refused: list[dict], n_runs: int) -> str:
    if n_runs == 0:
        return "no runs found"
    if refused:
        return "no verdict: " + "; ".join(x.get("detail") or x["problem"] for x in refused)
    if min(algos[a]["n"] for a in algos) < MIN_SEEDS:
        return f"not enough seeds ({MIN_SEEDS} per algorithm needed)"
    p, s = algos["ppo"]["success"], algos["sac"]["success"]
    pr = f"{p['min'] * 100:.0f}–{p['max']:.0%}"
    sr = f"{s['min'] * 100:.0f}–{s['max']:.0%}"
    if p["min"] > s["max"]:
        return f"PPO better (final success ranges don't overlap: {pr} vs {sr})"
    if s["min"] > p["max"]:
        return f"SAC better (final success ranges don't overlap: {pr} vs {sr})"
    return f"no clear difference (ranges overlap: {pr} vs {sr})"


def markdown(result: dict) -> str:
    def rng(x, kind="pct"):
        if not x:
            return "n/a"
        f = {"pct": lambda v: f"{v:.0%}", "num": lambda v: f"{v:.3g}", "M": lambda v: f"{v / 1e6:.1f}M"}[kind]
        return f"{f(x['median'])} ({f(x['min'])}-{f(x['max'])})"

    def t80(key, kind):
        def fn(x):
            t = x["time_to_80"]
            k = t["not_measured"]
            if not t["reached"]:
                if k and k == t["of"]:
                    return f"not measured ({k}/{t['of']})"
                return f"not reached (0/{t['of']})" + (f", {k} not measured" if k else "")
            return f"{rng(t[key], kind)}, reached {t['reached']}/{t['of']}" + (f", {k} not measured" if k else "")
        return fn

    lines = [f"**Verdict:** {result['verdict']}", "",
             "| | PPO | SAC |", "| --- | --- | --- |"]
    a = result["algos"]
    rows = [("Runs (seeds)", lambda x: f"{x['n']} {x['seeds']}"),
            ("Final success, full difficulty: median (range)", lambda x: rng(x["success"])),
            ("Time to 80%, GPU min", t80("train_min", "num")),
            ("Time to 80%, env steps", t80("env_steps", "M")),
            ("Episode length, s", lambda x: rng(x["mean_length_s"], "num")),
            ("Noise in training (noise-free minus training success)",
             lambda x: "n/a" if x["noise_gap"] is None else f"{x['noise_gap'] * 100:+.0f} pts")]
    for t in sorted(set(a["ppo"]["ends"]) | set(a["sac"]["ends"])):
        rows.append((f"Ends: {t}", lambda x, t=t: rng(x["ends"].get(t))))
    lines += [f"| {name} | {fn(a['ppo'])} | {fn(a['sac'])} |" for name, fn in rows]
    bad = [r for r in result["runs"] if r["problem"]]
    if bad:
        lines += ["", "Runs left out:"] + [f"- {r['path']}: {r['problem']}" for r in bad]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="compare.py")
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--json", help="also write the result as JSON to this path ('-': stdout, after the table)")
    a = ap.parse_args(argv)
    runs = load_runs(a.dirs)
    ok = [r for r in runs if not r["problem"]]
    refused = (fairness(ok) + duplicate_seeds(runs)
               + [{"check": "run_problem", "path": r["path"], "problem": r["problem"]}
                  for r in runs if r["problem"]])  # any failure: no verdict
    algos = summarize(runs)
    result = {"verdict": verdict(algos, refused, len(runs)), "refused": refused, "algos": algos,
              "runs": [{"path": r["path"], "algo": r["run"].get("algo"), "seed": r["run"].get("seed"),
                        "problem": r["problem"]} for r in runs]}
    print(markdown(result))
    if a.json == "-":
        print("\n=== JSON ===\n" + json.dumps(result, indent=2))
    elif a.json:
        Path(a.json).write_text(json.dumps(result, indent=2) + "\n")
    return 0 if result["verdict"].startswith(VERDICTS) else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
