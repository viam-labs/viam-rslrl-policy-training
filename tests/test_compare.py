import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pkg(root, algo, seed, success, *, time_to_80=None, error=None, parity=True, num_envs=4096, eval_json=True,
        task="MugPush-SO101", time_limit_min=110, stopped="time_limit", eval_seed=10000, meta=..., name=None,
        run_extra=None, t80_measured=...):
    d = root / (name or f"{algo}-{seed}")
    d.mkdir(parents=True)
    run = {"algo": algo, "seed": seed, "num_envs": num_envs, "steps_per_iteration": 24 if algo == "ppo" else 8,
           "time_limit_min": time_limit_min, "stopped": stopped, **(run_extra or {})}
    (d / "config.json").write_text(json.dumps({"task": task, "run": run}))
    if eval_json:
        ev = {"final": {"success": success, "episodes": 1024, "mean_length_s": 6.0,
                        "ends": {"success": int(success * 1024), "time_out": 1024 - int(success * 1024)}},
              "sweep": [{"iteration": 100, "difficulty": 0.5, "success": success, "train_success": success - 0.1,
                         "at_train_difficulty": True}],
              "time_to_80": time_to_80, "onnx_parity": {"pass": parity},
              "meta": ({"eval_seed": eval_seed, "episodes_final": 1024, "episodes_sweep": 512, "error": error,
                        **({} if t80_measured is ... else {"time_to_80_measured": t80_measured})}
                       if meta is ... else meta)}
        (d / "eval.json").write_text(json.dumps(ev))
    return d


def compare(*dirs):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "compare.py"), *map(str, dirs), "--json", "-"],
                       capture_output=True, text=True)
    assert r.returncode in (0, 2), r.stderr
    return json.loads(r.stdout.split("\n=== JSON ===\n", 1)[1]), r.returncode, r.stdout


def test_ppo_better_when_ranges_do_not_overlap(tmp_path):
    for s, (p, q) in enumerate([(0.95, 0.6), (0.9, 0.7), (0.92, 0.65)], start=1):
        pkg(tmp_path, "ppo", s, p, time_to_80={"train_min": 50, "env_steps": 5e7})
        pkg(tmp_path, "sac", s, q)
    out, code, _ = compare(tmp_path)
    assert out["verdict"] == "PPO better (final success ranges don't overlap: 90–95% vs 60–70%)" and out["refused"] == [] and code == 0
    assert out["algos"]["ppo"]["success"]["median"] == 0.92
    assert out["algos"]["sac"]["time_to_80"]["reached"] == 0
    assert out["algos"]["sac"]["noise_gap"] == 0.1


def test_overlap_is_no_clear_difference(tmp_path):
    for s, (p, q) in enumerate([(0.9, 0.85), (0.7, 0.8), (0.8, 0.75)], start=1):
        pkg(tmp_path, "ppo", s, p)
        pkg(tmp_path, "sac", s, q)
    assert compare(tmp_path)[0]["verdict"].startswith("no clear difference (ranges overlap: 70–90% vs 75–85%)")


def test_fewer_than_three_seeds_gives_a_table_without_a_verdict(tmp_path):
    pkg(tmp_path, "ppo", 1, 0.9)
    pkg(tmp_path, "sac", 1, 0.5)
    out, code, _ = compare(tmp_path)
    assert out["verdict"] == "not enough seeds (3 per algorithm needed)" and out["algos"]["ppo"]["n"] == 1


def test_refuses_with_reasons(tmp_path):
    pkg(tmp_path, "ppo", 1, 0.9)
    pkg(tmp_path, "sac", 2, 0.5, num_envs=2048)
    pkg(tmp_path, "sac", 3, 0.5, error="Traceback: boom")
    pkg(tmp_path, "ppo", 4, 0.5, parity=False)
    pkg(tmp_path, "ppo", 5, 0.5, eval_json=False)
    out, code, _ = compare(tmp_path)
    assert out["verdict"].startswith("no verdict")
    reasons = " ".join(x.get("detail") or x["problem"] for x in out["refused"])
    assert "num_envs" in reasons and "training seeds" in reasons
    problems = {r["path"].rsplit("/", 1)[1]: r["problem"] for r in out["runs"] if r["problem"]}
    assert problems == {"sac-3": "eval failed: Traceback: boom", "ppo-4": "ONNX parity failed", "ppo-5": "no eval.json"}


def three(tmp_path, **sac_kw):
    """Three paired seeds; sac_kw applies to the sac runs."""
    for s in (1, 2, 3):
        pkg(tmp_path, "ppo", s, 0.9)
        pkg(tmp_path, "sac", s, 0.6, **sac_kw)


def test_each_consistency_check_refuses_with_its_code(tmp_path):
    for check, kw in [("task", {"task": "Other"}), ("time_limit_min", {"time_limit_min": 60}),
                      ("stop_reason", {"stopped": "converged"}), ("eval_settings", {"eval_seed": 7}),
                      ("num_envs", {"num_envs": 2048})]:
        d = tmp_path / check
        d.mkdir()
        three(d, **kw)
        out, code, _ = compare(d)
        assert [x["check"] for x in out["refused"]] == [check] and code == 2, check
        assert out["verdict"].startswith("no verdict")


def test_null_meta_and_missing_seed_and_malformed_eval(tmp_path):
    pkg(tmp_path, "ppo", 1, 0.9, meta=None)
    pkg(tmp_path, "ppo", 2, 0.9, run_extra={"seed": None})
    bad = pkg(tmp_path, "sac", 3, 0.5)
    (bad / "eval.json").write_text("{not json")
    pkg(tmp_path, "sac", 4, 0.5, error="  ")
    out, code, _ = compare(tmp_path)
    problems = {r["path"].rsplit("/", 1)[1]: r["problem"] for r in out["runs"]}
    assert problems["ppo-1"] is None  # null meta: no crash
    assert problems["ppo-2"] == "run record has no seed"
    assert problems["sac-3"].startswith("unreadable eval.json: ")
    assert problems["sac-4"] == "eval failed: (no message)"
    assert code == 2 and all(x["check"] in ("run_problem", "eval_settings", "seed_pairing") for x in out["refused"])


def test_malformed_config_is_a_problem(tmp_path):
    d = pkg(tmp_path, "ppo", 1, 0.9)
    (d / "config.json").write_text("nope")
    out, code, _ = compare(tmp_path)
    assert out["runs"][0]["problem"].startswith("unreadable config.json: ") and code == 2


def test_duplicate_seed_is_refused_naming_paths(tmp_path):
    three(tmp_path)
    pkg(tmp_path, "ppo", 1, 0.9, name="ppo-1-retry")
    out, code, _ = compare(tmp_path)
    dup = [x for x in out["refused"] if x["check"] == "duplicate_seed"]
    assert len(dup) == 1 and "duplicate seed 1 for ppo" in dup[0]["detail"]
    assert "ppo-1," in dup[0]["detail"] and "ppo-1-retry" in dup[0]["detail"] and code == 2


def test_no_runs_found_exits_2(tmp_path):
    out, code, _ = compare(tmp_path)
    assert out["verdict"] == "no runs found" and code == 2


def test_markdown_verdict_line_explains_and_rows_are_readable(tmp_path):
    for s, (p, q) in enumerate([(0.95, 0.6), (0.9, 0.7), (0.92, 0.65)], start=1):
        pkg(tmp_path, "ppo", s, p, time_to_80={"train_min": 50, "env_steps": 5e7})
        pkg(tmp_path, "sac", s, q)
    _, code, md = compare(tmp_path)
    assert code == 0
    assert "**Verdict:** PPO better (final success ranges don't overlap: 90–95% vs 60–70%)" in md
    assert "50.0M (50.0M-50.0M), reached 3/3" in md and "not reached (0/3)" in md and "+10 pts" in md


def test_unmeasured_time_to_80_is_not_a_problem_and_is_not_reported_as_not_reached(tmp_path):
    for s in (1, 2, 3):
        pkg(tmp_path, "ppo", s, 0.9, t80_measured=False)
        pkg(tmp_path, "sac", s, 0.6)
    out, code, text = compare(tmp_path)
    assert out["algos"]["ppo"]["time_to_80"]["not_measured"] == 3 and out["algos"]["ppo"]["n"] == 3
    assert out["algos"]["sac"]["time_to_80"]["not_measured"] == 0 and out["verdict"].startswith("PPO better")
    assert "not measured (3/3)" in text and "not reached (0/3)" in text


def test_mixed_sac_settings_refuse_a_verdict(tmp_path):
    for s in (1, 2, 3):
        pkg(tmp_path, "ppo", s, 0.9)
        pkg(tmp_path, "sac", s, 0.5, run_extra={"sac": {"network": "residual" if s == 1 else "pposize"}})
    out, code, _ = compare(tmp_path)
    assert [x["check"] for x in out["refused"]] == ["sac_settings"] and out["verdict"].startswith("no verdict")


def test_tmp_config_is_not_a_run(tmp_path):
    pkg(tmp_path, "ppo", 1, 0.9)
    (tmp_path / "ppo-1" / "tmp" / "logs").mkdir(parents=True)
    (tmp_path / "ppo-1" / "tmp" / "logs" / "config.json").write_text("{}")
    assert compare(tmp_path)[0]["algos"]["ppo"]["n"] == 1


def test_some_unmeasured_and_none_reached(tmp_path):
    for s in (1, 2, 3):
        pkg(tmp_path, "ppo", s, 0.9, t80_measured=False if s == 1 else ...)
        pkg(tmp_path, "sac", s, 0.6)
    _, _, text = compare(tmp_path)
    assert "not reached (0/3), 1 not measured" in text
