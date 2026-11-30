# SAC vs PPO pilot, Phase 2: eval harness — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every mug-push training job ends by writing `eval.json` (a noise-free judgment at fixed difficulties, plus an ONNX parity check), and `scripts/compare.py` turns a session's packages into a fair PPO-vs-SAC verdict.

**Architecture:** A new `mug_push/eval.py` evaluates one checkpoint at one difficulty with a fresh, fixed-seed play env (built from `scripts/mug_eval.py`, which it replaces), and `evaluate_run()` composes the final eval, a checkpoint × difficulty sweep and the parity check into `eval.json`. `mug_push/train.py` calls it after the package is written, outside the training clock, and never lets an eval error cost the package. `scripts/compare.py` uses only the standard library and reads `config.json` + `eval.json`.

**Tech Stack:** mjlab @ 6ab9846 (MuJoCo Warp), rsl-rl-lib 6.0.0, PyTorch, onnxruntime, tensorboard's EventAccumulator, uv, pytest.

**Spec:** `docs/superpowers/specs/2026-11-29-sac-vs-ppo-eval-harness-design.md` (read it first). Pilot log: `PILOT_LOG.md`.

**Worktree:** `/Users/nick.hehr/src/viam-rslrl-policy-training-eval`, branch `eval-harness` (from main `dd75869`). All commands run from there. Baseline: `uv run pytest -q` → all pass except `tests/test_duck_parity.py::test_dance_report_requires_holding`, which needs the duck build output `dist/duck-sim/duck.xml` (absent in this worktree; unrelated).

**Facts this plan relies on (checked 2026-11-29):**
- `mug_push_env_cfg(p, play=True)` turns the curriculum and observation noise off and forces `difficulty_init = 1.0` (`mug_push/task/env_cfg.py:90-91`). The episode is 30 s at 20 Hz (600 steps). Termination terms: `time_out`, `success`, `tipped`, `out_of_workspace`.
- `env.unwrapped.push_state.difficulty` is the live difficulty (`mug_push/task/mdp.py:39`).
- `cfg.seed` seeds torch, numpy and warp when the env is built; reset sampling uses torch's global RNG. So a fresh env with the same seed gives the same starts.
- `runner.get_inference_policy()` returns the noise-free action for PPO (the mean) and SAC (the squashed, scaled mean). `runner.load(path, load_cfg={"actor": True}, strict=True)` works for both. A SAC runner needs `mug_push_sac_cfg(**run["sac"])`, not the PPO config. SAC allocates its replay buffer at construction: the buffer needs at least `max(3, ceil(num_warmup_transitions / num_envs))` slots per env.
- The exported ONNX takes a batch of 1 (input `obs` [1, 25], output `actions` [1, 6]).
- `train()` in `mug_push/train.py` writes the `run` record (`algo`, `seed`, `num_envs`, `steps_per_iteration`, `max_iterations`, `last_iteration`, `train_s`, `time_limit_min`, `stopped`, and `sac` for SAC) via `write_package(out, log_dir, p, run_name, run)`. `log_dir` holds `model_<n>.pt` and the TensorBoard event file. Viam drops `tmp/` from packages.
- TensorBoard tags per iteration: `Episode_Termination/<term>` (counts), `Curriculum/difficulty`.

## File structure

| File | Change | Responsibility |
| --- | --- | --- |
| `mug_push/task/env_cfg.py` | modify | `play_difficulty` parameter |
| `mug_push/eval.py` | create | `agent_cfg_for`, `evaluate`, `onnx_parity`, `training_curve`, `train_point`, `sweep_checkpoints`, `evaluate_run`, CLI |
| `scripts/mug_eval.py` | delete | replaced by `python -m mug_push.eval` |
| `mug_push/train.py` | modify | `run.train_start_unix`; `_write_eval` after `write_package` |
| `scripts/compare.py` | create | session verdict, stdlib only |
| `tests/test_mug_eval.py` | create | eval tests (CPU, tiny runs) |
| `tests/test_compare.py` | create | compare tests (synthetic packages) |
| `tests/test_mug_train_cli.py` | modify | `_train` stubs the eval; run record test |
| `PILOT_LOG.md` | modify | gate results |

---

### Task 1: Play config at a chosen difficulty

**Files:** Modify `mug_push/task/env_cfg.py:81-91`. Test: `tests/test_mug_eval.py` (create).

- [ ] **Step 1: Write the failing test.** Create `tests/test_mug_eval.py`:

```python
from mug_push.task import mug_push_env_cfg


def test_play_difficulty_sets_the_start_difficulty_with_the_curriculum_off():
    cfg = mug_push_env_cfg(play=True, play_difficulty=0.5)
    assert cfg.curriculum == {}
    assert mug_push_env_cfg(play=True).curriculum == {}  # default stays 1.0, curriculum off


def test_play_difficulty_reaches_the_env():
    from mjlab.envs import ManagerBasedRlEnv

    cfg = mug_push_env_cfg(play=True, play_difficulty=0.25)
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        assert env.push_state.difficulty == 0.25
    finally:
        env.close()
```

- [ ] **Step 2: Run it, see it fail.** `uv run pytest -q tests/test_mug_eval.py` → FAIL: `TypeError: ... unexpected keyword argument 'play_difficulty'`.

- [ ] **Step 3: Implement.** Change the signature to `def mug_push_env_cfg(p: TaskParams = TaskParams(), play: bool = False, play_difficulty: float = 1.0) -> ManagerBasedRlEnvCfg:` and the play line to `pd["difficulty_init"] = play_difficulty  # eval runs at a fixed difficulty (curriculum off)`.

- [ ] **Step 4: Run tests.** `uv run pytest -q tests/test_mug_eval.py tests/test_mug_task.py` → PASS.

- [ ] **Step 5: Commit.** `git add mug_push/task/env_cfg.py tests/test_mug_eval.py && git commit -m "feat: play config at a chosen difficulty"`

---

### Task 2: Evaluate one checkpoint at one difficulty

**Files:** Create `mug_push/eval.py`. Test: `tests/test_mug_eval.py`.

- [ ] **Step 1: Write the failing tests.** Append to `tests/test_mug_eval.py` (imports at the top of the file). The module fixture trains two real, tiny runs through the training CLI, so the checkpoints and `config.json` are exactly what jobs produce:

```python
import json

import pytest

from mug_push.task import TaskParams

SHORT = TaskParams(episode_s=1.0, hold_s=0.1)  # 20 steps keeps CPU evals fast; a short hold keeps success possible


@pytest.fixture(scope="module")
def packages(tmp_path_factory):
    """One tiny PPO and one tiny SAC (residual network) package, made by the real training entry point."""
    from mug_push.train import main

    out = {}
    with pytest.MonkeyPatch.context() as mp:
        # Task 6 makes training jobs evaluate themselves (1,024 x 30-s episodes): too slow here, so skip it
        mp.setattr("mug_push.train._write_eval", lambda *a, **k: None, raising=False)
        mp.setenv("CUDA_VISIBLE_DEVICES", "")  # train() sets it for the process; undo it after the fixture
        for algo, extra in (("ppo", []), ("sac", ["--sac_network=residual"])):
            d = tmp_path_factory.mktemp(algo)
            main([f"--model_output_directory={d}", "--dataset_file=x", f"--algo={algo}", "--num_envs=16",
                  "--max_iterations=2", "--video_every_iters=0", *extra])
            out[algo] = d
    return out


def _run(pkg):
    return json.loads((pkg / "config.json").read_text())["run"]


@pytest.mark.parametrize("algo", ["ppo", "sac"])
def test_evaluate_is_repeatable_and_reports_its_difficulty(packages, algo):
    from mug_push.eval import evaluate

    pkg = packages[algo]
    a = evaluate(pkg / "checkpoint.pt", _run(pkg), 0.5, 8, 10000, "cpu", params=SHORT)
    b = evaluate(pkg / "checkpoint.pt", _run(pkg), 0.5, 8, 10000, "cpu", params=SHORT)
    assert a == b
    assert a["difficulty"] == 0.5 and a["episodes"] == 8
    assert set(a) >= {"success", "ends", "mean_return", "mean_length_s"}
    assert sum(a["ends"].values()) >= 8  # every episode ended on at least one term


def test_an_untrained_policy_fails_at_full_difficulty(packages):
    from mug_push.eval import evaluate

    pkg = packages["ppo"]
    assert evaluate(pkg / "checkpoint.pt", _run(pkg), 1.0, 16, 10000, "cpu", params=SHORT)["success"] <= 0.05


def test_sac_config_comes_from_the_run_record(packages):
    from mug_push.eval import agent_cfg_for

    cfg = agent_cfg_for(_run(packages["sac"]), num_envs=8)
    assert cfg["algorithm"]["class_name"] == "SAC"
    assert cfg["actor"]["network_cfg"] == {"class_name": "ResidualMLP"}
    assert cfg["algorithm"]["replay_buffer_capacity"] == 16 * 8
    assert agent_cfg_for(_run(packages["ppo"]), num_envs=8)["algorithm"]["class_name"] == "PPO"
```

- [ ] **Step 2: Run them, see them fail.** `uv run pytest -q tests/test_mug_eval.py` → FAIL: `ModuleNotFoundError: No module named 'mug_push.eval'`.

- [ ] **Step 3: Implement.** Create `mug_push/eval.py`:

```python
"""Judge a mug-push run: noise-free evals at fixed difficulties, an ONNX parity check, eval.json.

In a training job, mug_push.train calls evaluate_run() after the training clock stops. On an exported
package (Viam drops tmp/, so only the packaged checkpoint is there): uv run python -m mug_push.eval <dir>
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

EVAL_SEED = 10000  # eval starts come from here; training seeds are small integers


def agent_cfg_for(run: dict, num_envs: int) -> dict:
    """The agent config the run trained with, from its config.json run record."""
    from mug_push.task.runner import mug_push_ppo_cfg

    if run["algo"] != "sac":
        return asdict(mug_push_ppo_cfg())
    from mug_push.sac import mug_push_sac_cfg

    cfg = mug_push_sac_cfg(**run["sac"])
    # only the actor is loaded, but SAC allocates its replay buffer at construction: keep it tiny
    cfg["algorithm"].update(num_warmup_transitions=num_envs, replay_buffer_capacity=16 * num_envs)
    return cfg


def evaluate(checkpoint: Path, run: dict, difficulty: float, episodes: int, seed: int, device: str,
             params=None, onnx: Path | None = None) -> dict:
    """One episode per env in a fresh play env (curriculum and observation noise off) at `difficulty`,
    seeded with `seed`, acting with the noise-free policy. With `onnx`, also checks the ONNX file
    against the policy on observations recorded during this eval (result["onnx_parity"])."""
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper

    from mug_push.task import TaskParams, mug_push_env_cfg
    from mug_push.task.runner import MugPushRunner

    cfg = mug_push_env_cfg(params or TaskParams(), play=True, play_difficulty=difficulty)
    cfg.scene.num_envs, cfg.seed = episodes, seed
    agent = agent_cfg_for(run, episodes)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=device), clip_actions=agent.get("clip_actions"))
    try:
        runner = MugPushRunner(env, agent, log_dir=None, device=device)  # as mjlab's play.py
        runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device)
        policy = runner.get_inference_policy(device=device)
        tm = env.unwrapped.termination_manager
        ends = {name: 0 for name in tm.active_terms}
        done = torch.zeros(episodes, dtype=torch.bool, device=env.device)
        success = torch.zeros_like(done)
        ret = torch.zeros(episodes, device=env.device)
        length = torch.zeros(episodes, device=env.device)
        recorded, step = [], 0
        with torch.inference_mode():
            obs = env.get_observations()
            while not done.all():
                have = sum(len(r) for r in recorded)
                if onnx is not None and step % 10 == 0 and have < 1000:
                    recorded.append(obs["actor"][: min(100, 1000 - have)].clone())
                obs, rew, dones, _ = env.step(policy(obs))
                live = ~done
                ret += rew * live
                length += live
                new = dones.bool() & live
                for name in ends:
                    ends[name] += int((tm.get_term(name) & new).sum())
                success |= tm.get_term("success") & new
                done |= new
                step += 1
        result = {
            "difficulty": float(env.unwrapped.push_state.difficulty),
            "episodes": episodes,
            "success": round(float(success.float().mean()), 4),
            "ends": ends,  # one episode can end on two terms at once, so these can sum past `episodes`
            "mean_return": round(float(ret.mean()), 3),
            "mean_length_s": round(float(length.mean()) * env.unwrapped.step_dt, 3),
        }
        if onnx is not None:
            result["onnx_parity"] = onnx_parity(onnx, policy, torch.cat(recorded))
        return result
    finally:
        env.close()


def onnx_parity(onnx_path: Path, policy, obs, tol: float = 1e-4) -> dict:
    """Max |ONNX - PyTorch| over `obs` (actor observations). The export takes a batch of 1: one row per call."""
    import numpy as np
    import onnxruntime as ort
    import torch
    from tensordict import TensorDict

    sess = ort.InferenceSession(str(onnx_path))
    name = sess.get_inputs()[0].name
    x = obs.float().cpu()
    got = np.concatenate([sess.run(None, {name: x[i : i + 1].numpy()})[0] for i in range(len(x))])
    with torch.inference_mode():
        want = policy.cpu()(TensorDict({"actor": x}, batch_size=[len(x)])).numpy()
    diff = float(np.abs(got - want).max())
    return {"max_abs_diff": diff, "rows": len(x), "pass": diff <= tol}
```

Note on `onnx_parity`: `policy.cpu()` moves the inference model to the CPU in place; it's called only after the eval loop.

- [ ] **Step 4: Run tests.** `uv run pytest -q tests/test_mug_eval.py` → PASS (6). If a SAC load fails, read `rsl_rl/algorithms/sac.py` `load()` and the fixture's `config.json` before changing anything; don't loosen the tests.

- [ ] **Step 5: Commit.** `git add mug_push/eval.py tests/test_mug_eval.py && git commit -m "feat: noise-free eval of a checkpoint at a fixed difficulty"`

---

### Task 3: ONNX parity, training curve, sweep checkpoints

**Files:** Modify `mug_push/eval.py`. Test: `tests/test_mug_eval.py`.

- [ ] **Step 1: Write the failing tests.** Append:

```python
def test_parity_passes_on_the_real_export_and_catches_a_perturbed_one(packages, tmp_path):
    import onnx

    from mug_push.eval import evaluate

    pkg = packages["sac"]
    r = evaluate(pkg / "checkpoint.pt", _run(pkg), 1.0, 8, 10000, "cpu", params=SHORT, onnx=pkg / "policy.onnx")
    assert r["onnx_parity"]["pass"] and r["onnx_parity"]["rows"] > 0

    model = onnx.load(pkg / "policy.onnx")
    init = next(i for i in model.graph.initializer  # a float tensor (normalizer or weight), not a shape constant
                if i.data_type == onnx.TensorProto.FLOAT and len(i.dims) >= 1)
    arr = onnx.numpy_helper.to_array(init).copy() + 0.1
    init.CopyFrom(onnx.numpy_helper.from_array(arr, init.name))
    bad = tmp_path / "bad.onnx"
    onnx.save(model, bad)
    r = evaluate(pkg / "checkpoint.pt", _run(pkg), 1.0, 8, 10000, "cpu", params=SHORT, onnx=bad)
    assert not r["onnx_parity"]["pass"]


def test_training_curve_and_window(tmp_path):
    from torch.utils.tensorboard import SummaryWriter

    from mug_push.eval import train_point, training_curve

    w = SummaryWriter(str(tmp_path))
    for it in range(10):
        w.add_scalar("Episode_Termination/success", float(it), it)
        w.add_scalar("Episode_Termination/time_out", float(10 - it), it)
        w.add_scalar("Curriculum/difficulty", it / 10, it)
    w.close()
    curve = training_curve(tmp_path)
    assert curve[3] == (0.3, 0.3)
    assert train_point(curve, 9, window=2) == (0.85, 0.9)  # mean of iterations 8 and 9
    assert train_point(curve, 9, window=1) == (0.9, 0.9)


def test_sweep_checkpoints_snap_down_and_collapse(tmp_path):
    from mug_push.eval import sweep_checkpoints

    for n in (0, 50, 100, 150, 199):
        (tmp_path / f"model_{n}.pt").touch()
    assert sweep_checkpoints(tmp_path, 199) == [0, 50, 100, 199]  # 49.75 -> 0, 99.5 -> 50, 149.25 -> 100
    for n in (0, 5):
        (tmp_path.parent / "short").mkdir(exist_ok=True)
        (tmp_path.parent / "short" / f"model_{n}.pt").touch()
    assert sweep_checkpoints(tmp_path.parent / "short", 5) == [0, 5]
```

- [ ] **Step 2: Run them, see them fail.** `uv run pytest -q tests/test_mug_eval.py` → the two new helpers fail with `ImportError`; the parity test may already pass (it uses Task 2's code).

- [ ] **Step 3: Implement.** Append to `mug_push/eval.py`:

```python
def training_curve(event_dir: Path) -> dict[int, tuple[float | None, float | None]]:
    """iteration -> (training success rate, curriculum difficulty), from the run's TensorBoard event file.
    The success rate is that iteration's success ends over all ends (None when no episode ended)."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(str(event_dir), size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags()["scalars"]
    ends: dict[int, float] = {}
    succ: dict[int, float] = {}
    for tag in tags:
        if tag.startswith("Episode_Termination/"):
            for e in ea.Scalars(tag):
                ends[e.step] = ends.get(e.step, 0.0) + e.value
                if tag == "Episode_Termination/success":
                    succ[e.step] = e.value
    diff = ({e.step: round(e.value, 4) for e in ea.Scalars("Curriculum/difficulty")}  # TensorBoard stores float32
            if "Curriculum/difficulty" in tags else {})
    steps = sorted(set(ends) | set(diff))
    return {s: (round(succ.get(s, 0.0) / ends[s], 4) if ends.get(s) else None, diff.get(s)) for s in steps}


def train_point(curve: dict, iteration: int, window: int) -> tuple[float | None, float | None]:
    """(mean training success over the `window` iterations ending at `iteration`, the difficulty at it)."""
    rates = [curve[i][0] for i in curve if iteration - window < i <= iteration and curve[i][0] is not None]
    at = [i for i in curve if i <= iteration and curve[i][1] is not None]
    return (round(sum(rates) / len(rates), 4) if rates else None, curve[max(at)][1] if at else None)


def sweep_checkpoints(log_dir: Path, last_iteration: int) -> list[int]:
    """Saved iterations nearest at or below 25/50/75/100% of the run, without duplicates."""
    saved = sorted(int(f.stem.split("_")[1]) for f in Path(log_dir).glob("model_*.pt"))
    picks: list[int] = []
    for frac in (0.25, 0.5, 0.75, 1.0):
        below = [s for s in saved if s <= frac * last_iteration]
        if below and below[-1] not in picks:
            picks.append(below[-1])
    return picks
```

- [ ] **Step 4: Run tests.** `uv run pytest -q tests/test_mug_eval.py` → PASS (9).

- [ ] **Step 5: Commit.** `git add mug_push/eval.py tests/test_mug_eval.py && git commit -m "feat: ONNX parity, training curve and sweep checkpoints for eval"`

---

### Task 4: `evaluate_run` writes eval.json

**Files:** Modify `mug_push/eval.py`. Test: `tests/test_mug_eval.py`.

- [ ] **Step 1: Write the failing tests.** Append. The packaged runs keep their `log_dir` under `<pkg>/tmp/logs/<run_name>` (train.py copies it there), which is where these tests find checkpoints and the event file:

```python
def _log_dir(pkg):
    return next((pkg / "tmp" / "logs").iterdir())


def test_evaluate_run_writes_eval_json(packages):
    from mug_push.eval import evaluate_run

    pkg = packages["sac"]
    run = {**_run(pkg), "train_start_unix": 0.0}
    report = evaluate_run(pkg, _log_dir(pkg), run, "cpu", episodes_final=8, episodes_sweep=4, params=SHORT)
    assert json.loads((pkg / "eval.json").read_text()) == report
    assert report["final"]["difficulty"] == 1.0 and report["final"]["checkpoint"] == "checkpoint.pt"
    assert report["onnx_parity"]["pass"]
    assert report["meta"]["error"] is None and report["meta"]["skipped"] == []
    pts = report["sweep"]
    assert {p["difficulty"] for p in pts} >= {0.25, 0.5, 0.75, 1.0}
    # a tiny run may log no curriculum difficulty yet (no episode ended), so check the flag's rule, not a count
    assert all(p["at_train_difficulty"] == (p["train_difficulty"] is not None
                                            and p["difficulty"] == round(p["train_difficulty"], 2)) for p in pts)
    p = pts[0]
    assert p["env_steps"] == (p["iteration"] + 1) * run["steps_per_iteration"] * run["num_envs"]
    assert p["train_min"] > 0
    assert report["time_to_80"] is None  # a 6-iteration run doesn't get there


def test_eval_time_cap_keeps_the_final_and_lists_skipped_points(packages):
    from mug_push.eval import evaluate_run

    pkg = packages["ppo"]
    report = evaluate_run(pkg, _log_dir(pkg), _run(pkg), "cpu", episodes_final=8, episodes_sweep=4,
                          params=SHORT, cap_s=0)
    assert report["final"] is not None and report["sweep"] == []
    assert report["meta"]["skipped"] and all({"iteration", "difficulty"} <= set(s) for s in report["meta"]["skipped"])
```

- [ ] **Step 2: Run them, see them fail.** `uv run pytest -q tests/test_mug_eval.py` → FAIL: `ImportError: cannot import name 'evaluate_run'`.

- [ ] **Step 3: Implement.** Append to `mug_push/eval.py`:

```python
import json
import time

DIFFICULTIES = (0.25, 0.5, 0.75, 1.0)
TIME_TO = 0.8  # "time to 80%": first sweep checkpoint at or above this success at full difficulty


def evaluate_run(out: Path, log_dir: Path, run: dict, device: str, *, episodes_final: int = 1024,
                 episodes_sweep: int = 512, eval_seed: int = EVAL_SEED, cap_s: float = 900.0,
                 params=None) -> dict:
    """The final eval (packaged checkpoint, difficulty 1.0) and the ONNX parity check first, then the sweep
    (up to 4 checkpoints x the 4 difficulties + each checkpoint's training difficulty) until `cap_s`.
    Writes <out>/eval.json and returns it."""
    t0 = time.monotonic()
    meta = {"eval_seed": eval_seed, "episodes_final": episodes_final, "episodes_sweep": episodes_sweep,
            "device": device, "eval_s": None, "skipped": [], "error": None}
    final = evaluate(Path(out) / "checkpoint.pt", run, 1.0, episodes_final, eval_seed, device, params,
                     onnx=Path(out) / "policy.onnx")
    parity = final.pop("onnx_parity")
    curve = training_curve(log_dir)
    last = run["last_iteration"]
    window = max(1, round(0.05 * (last + 1)))  # 5% of the whole run's env steps
    per_iteration = run["steps_per_iteration"] * run["num_envs"]
    start = run.get("train_start_unix")
    sweep = []
    for it in sweep_checkpoints(log_dir, last):
        train_success, train_difficulty = train_point(curve, it, window)
        ckpt = Path(log_dir) / f"model_{it}.pt"
        at = round(train_difficulty, 2) if train_difficulty is not None else None
        base = {"iteration": it, "env_steps": (it + 1) * per_iteration,
                "train_min": round((ckpt.stat().st_mtime - start) / 60, 2) if start is not None else None,
                "train_success": train_success, "train_difficulty": train_difficulty}
        for d in [*DIFFICULTIES, *([at] if at is not None and at not in DIFFICULTIES else [])]:
            if time.monotonic() - t0 > cap_s:
                meta["skipped"].append({"iteration": it, "difficulty": d})
                continue
            r = evaluate(ckpt, run, d, episodes_sweep, eval_seed, device, params)
            sweep.append({**base, "difficulty": d, "success": r["success"], "at_train_difficulty": d == at})
    reached = sorted((p for p in sweep if p["difficulty"] == 1.0 and p["success"] >= TIME_TO), key=lambda p: p["iteration"])
    meta["eval_s"] = round(time.monotonic() - t0, 1)
    report = {"final": {"checkpoint": "checkpoint.pt", **final}, "sweep": sweep,
              "time_to_80": {k: reached[0][k] for k in ("iteration", "train_min", "env_steps")} if reached else None,
              "onnx_parity": parity, "meta": meta}
    (Path(out) / "eval.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
```

Move `import json` and `import time` up with the module's other imports.

- [ ] **Step 4: Run tests.** `uv run pytest -q tests/test_mug_eval.py` → PASS (11).

- [ ] **Step 5: Commit.** `git add mug_push/eval.py tests/test_mug_eval.py && git commit -m "feat: evaluate_run writes eval.json with the final eval, sweep and parity"`

---

### Task 5: Eval CLI replaces scripts/mug_eval.py

**Files:** Modify `mug_push/eval.py`; delete `scripts/mug_eval.py`. Test: `tests/test_mug_eval.py`.

- [ ] **Step 1: Write the failing test.** Append:

```python
def test_cli_evaluates_every_run_in_a_package(packages, tmp_path, capsys):
    import shutil

    from mug_push.eval import main

    pair = tmp_path / "pair"  # a paired job's package: ppo/ and sac/ under one dir
    for algo in ("ppo", "sac"):
        shutil.copytree(packages[algo], pair / algo, ignore=shutil.ignore_patterns("tmp"))
    main([str(pair), "--episodes=8", "--device=cpu", "--episode_s=1.0"])
    out = json.loads(capsys.readouterr().out)
    assert set(out) == {str(pair / "ppo"), str(pair / "sac")}
    assert all(r["final"]["episodes"] == 8 and r["onnx_parity"]["pass"] for r in out.values())
```

- [ ] **Step 2: Run it, see it fail.** → `ImportError: cannot import name 'main'`.

- [ ] **Step 3: Implement.** Append to `mug_push/eval.py`:

```python
def main(argv: list[str] | None = None) -> None:
    """Final eval + ONNX parity of every run (each dir holding config.json) under a package dir. Prints JSON."""
    import argparse
    import contextlib
    import sys

    import torch

    from mug_push.task import TaskParams

    p = argparse.ArgumentParser(prog="mug_push.eval")
    p.add_argument("package", type=Path)
    p.add_argument("--episodes", type=int, default=1024)
    p.add_argument("--seed", type=int, default=EVAL_SEED)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--episode_s", type=float, default=None, help="shorter episodes for quick checks")
    a = p.parse_args(argv)
    params = TaskParams(episode_s=a.episode_s) if a.episode_s else None
    results = {}
    for cfg in sorted(a.package.rglob("config.json")):
        run = json.loads(cfg.read_text())["run"]
        with contextlib.redirect_stdout(sys.stderr):  # mjlab prints env tables; stdout carries only the JSON
            final = evaluate(cfg.parent / "checkpoint.pt", run, 1.0, a.episodes, a.seed, a.device, params,
                             onnx=cfg.parent / "policy.onnx")
        results[str(cfg.parent)] = {"onnx_parity": final.pop("onnx_parity"), "final": final}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
```

Then `git rm scripts/mug_eval.py`, and replace any mention of `scripts/mug_eval.py` in README.md and docs (`grep -rn mug_eval README.md docs mug_push`) with `python -m mug_push.eval`, except inside dated specs/plans (leave history as written).

- [ ] **Step 4: Run tests.** `uv run pytest -q tests/test_mug_eval.py` → PASS (12).

- [ ] **Step 5: Commit.** `git add -A mug_push/eval.py tests/test_mug_eval.py scripts/mug_eval.py README.md && git commit -m "feat: python -m mug_push.eval replaces scripts/mug_eval.py"`

---

### Task 6: Training jobs write eval.json

**Files:** Modify `mug_push/train.py` (`train`, new `_write_eval`). Test: `tests/test_mug_train_cli.py`.

- [ ] **Step 1: Write the failing tests.** In `tests/test_mug_train_cli.py`, make the existing `_train` helper also stub the eval, so the stubbed runs stay fast and the eval call is observable. Add before `T.train(a)`:

```python
    import mug_push.eval as E

    def fake_eval(out, log_dir, run, device, **kw):
        seen["eval"] = run
        if raises_eval:
            raise RuntimeError("eval broke")

    monkeypatch.setattr(E, "evaluate_run", fake_eval)
```

and give `_train` a `raises_eval=False` parameter. Then append:

```python
def test_train_evaluates_after_writing_the_package(tmp_path, monkeypatch):
    seen = _train(tmp_path, monkeypatch, ["--algo=sac"])
    assert seen["eval"] is seen["run"] and seen["run"]["train_start_unix"] > 0


def test_an_eval_error_keeps_the_package_and_is_recorded(tmp_path, monkeypatch):
    seen = _train(tmp_path, monkeypatch, [], raises_eval=True)
    assert "run" in seen  # the package was written
    err = json.loads((tmp_path / "eval.json").read_text())["meta"]["error"]
    assert "eval broke" in err
```

(Add `import json` at the top if missing.)

- [ ] **Step 2: Run them, see them fail.** `uv run pytest -q tests/test_mug_train_cli.py` → the two new tests fail (`KeyError: 'eval'`, no eval.json).

- [ ] **Step 3: Implement.** In `train()`:
1. Add `"train_start_unix": round(t0, 1),` to the `run` dict.
2. Right after `write_package(out, log_dir, p, a.run_name, run)`, add `if not probe: _write_eval(out, log_dir, run)` (probe jobs stay a cheap smoke test).
3. Add at module level:

```python
def _write_eval(out: Path, log_dir: Path, run: dict) -> None:
    """Judge the run after the training clock stopped (mug_push.eval). The package is already written;
    an eval error is recorded in eval.json, never raised."""
    import gc

    try:
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # training's env and replay buffer are gone; give eval the memory
        from mug_push import eval as E

        E.evaluate_run(out, log_dir, run, device())
    except Exception:
        err = traceback.format_exc()[-4000:]
        logger.error("eval failed:\n%s", err)
        (out / "eval.json").write_text(json.dumps({"meta": {"error": err}}, indent=2) + "\n")
```

Call it as `E.evaluate_run` (module attribute), so the test's monkeypatch takes effect.

- [ ] **Step 4: Run tests.** `uv run pytest -q` → all pass (recount). Don't run a full training CLI job locally here: it would evaluate 1,024 + up to 20 × 512 thirty-second episodes on CPU. The real path through `train()` → `evaluate_run` on GPU is Task 8's job; Task 4's tests already run `evaluate_run` on real checkpoints.

- [ ] **Step 5: Commit.** `git add mug_push/train.py tests/test_mug_train_cli.py && git commit -m "feat: training jobs judge their run and write eval.json"`

---

### Task 7: compare.py

**Files:** Create `scripts/compare.py`. Test: `tests/test_compare.py`.

- [ ] **Step 1: Write the failing tests.** Create `tests/test_compare.py`:

```python
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pkg(root, algo, seed, success, *, time_to_80=None, error=None, parity=True, num_envs=4096, eval_json=True):
    d = root / f"{algo}-{seed}"
    d.mkdir(parents=True)
    run = {"algo": algo, "seed": seed, "num_envs": num_envs, "steps_per_iteration": 24 if algo == "ppo" else 8,
           "time_limit_min": 110, "stopped": "time_limit"}
    (d / "config.json").write_text(json.dumps({"task": "MugPush-SO101", "run": run}))
    if eval_json:
        ev = {"final": {"success": success, "episodes": 1024, "mean_length_s": 6.0,
                        "ends": {"success": int(success * 1024), "time_out": 1024 - int(success * 1024)}},
              "sweep": [{"iteration": 100, "difficulty": 0.5, "success": success, "train_success": success - 0.1,
                         "at_train_difficulty": True}],
              "time_to_80": time_to_80, "onnx_parity": {"pass": parity},
              "meta": {"eval_seed": 10000, "episodes_final": 1024, "episodes_sweep": 512, "error": error}}
        (d / "eval.json").write_text(json.dumps(ev))
    return d


def compare(*dirs):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "compare.py"), *map(str, dirs), "--json", "-"],
                       capture_output=True, text=True, check=True)
    return json.loads(r.stdout.split("\n=== JSON ===\n", 1)[1])


def test_ppo_better_when_ranges_do_not_overlap(tmp_path):
    for s, (p, q) in enumerate([(0.95, 0.6), (0.9, 0.7), (0.92, 0.65)], start=1):
        pkg(tmp_path, "ppo", s, p, time_to_80={"train_min": 50, "env_steps": 5e7})
        pkg(tmp_path, "sac", s, q)
    out = compare(tmp_path)
    assert out["verdict"] == "PPO better" and out["refused"] == []
    assert out["algos"]["ppo"]["success"]["median"] == 0.92
    assert out["algos"]["sac"]["time_to_80"]["reached"] == 0
    assert out["algos"]["sac"]["noise_gap"] == 0.1


def test_overlap_is_no_clear_difference(tmp_path):
    for s, (p, q) in enumerate([(0.9, 0.85), (0.7, 0.8), (0.8, 0.75)], start=1):
        pkg(tmp_path, "ppo", s, p)
        pkg(tmp_path, "sac", s, q)
    assert compare(tmp_path)["verdict"] == "no clear difference"


def test_fewer_than_three_seeds_gives_a_table_without_a_verdict(tmp_path):
    pkg(tmp_path, "ppo", 1, 0.9)
    pkg(tmp_path, "sac", 1, 0.5)
    out = compare(tmp_path)
    assert out["verdict"] == "not enough seeds (3 per algorithm needed)" and out["algos"]["ppo"]["n"] == 1


def test_refuses_with_reasons(tmp_path):
    pkg(tmp_path, "ppo", 1, 0.9)
    pkg(tmp_path, "sac", 2, 0.5, num_envs=2048)
    pkg(tmp_path, "sac", 3, 0.5, error="Traceback: boom")
    pkg(tmp_path, "ppo", 4, 0.5, parity=False)
    pkg(tmp_path, "ppo", 5, 0.5, eval_json=False)
    out = compare(tmp_path)
    assert out["verdict"].startswith("no verdict")
    reasons = " ".join(out["refused"])
    assert "num_envs" in reasons and "training seeds" in reasons
    problems = {r["path"].rsplit("/", 1)[1]: r["problem"] for r in out["runs"] if r["problem"]}
    assert problems == {"sac-3": "eval failed: Traceback: boom", "ppo-4": "ONNX parity failed", "ppo-5": "no eval.json"}
```

- [ ] **Step 2: Run them, see them fail.** `uv run pytest -q tests/test_compare.py` → FAIL (no such file).

- [ ] **Step 3: Implement.** Create `scripts/compare.py`:

```python
"""Judge a pilot session: PPO vs SAC from model packages' config.json and eval.json. Standard library only.

uv run python scripts/compare.py <package dir>... [--json out.json | --json -]
Every dir holding a config.json (a paired job's ppo/ and sac/ too) is one run. The verdict is on final
success at full difficulty, median and range across seeds. See
docs/superpowers/specs/2026-11-29-sac-vs-ppo-eval-harness-design.md.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

MIN_SEEDS = 3


def load_runs(dirs: list[Path]) -> list[dict]:
    runs = []
    for d in dirs:
        for cfg in sorted(Path(d).rglob("config.json")):
            c = json.loads(cfg.read_text())
            ev = cfg.parent / "eval.json"
            runs.append({"path": str(cfg.parent), "task": c.get("task"), "run": c.get("run") or {},
                         "eval": json.loads(ev.read_text()) if ev.exists() else None})
    for r in runs:
        r["problem"] = problem(r)
    return runs


def problem(r: dict) -> str | None:
    e = r["eval"]
    if not r["run"].get("algo"):
        return "config.json has no run record"
    if e is None:
        return "no eval.json"
    if (e.get("meta") or {}).get("error"):
        return "eval failed: " + e["meta"]["error"].strip().splitlines()[-1]  # a traceback's last line names the error
    if not (e.get("onnx_parity") or {}).get("pass"):
        return "ONNX parity failed"
    return None


def fairness(runs: list[dict]) -> list[str]:
    reasons = []

    def same(label, key):
        vals = sorted({json.dumps(key(r)) for r in runs})
        if len(vals) > 1:
            reasons.append(f"{label} differs across runs: {', '.join(vals)}")

    same("task", lambda r: r["task"])
    same("num_envs", lambda r: r["run"].get("num_envs"))
    same("time_limit_min", lambda r: r["run"].get("time_limit_min"))
    same("stop reason", lambda r: r["run"].get("stopped"))
    same("eval seed and episodes", lambda r: [(r["eval"] or {}).get("meta", {}).get(k)
                                              for k in ("eval_seed", "episodes_final", "episodes_sweep")])
    seeds = {a: sorted(r["run"]["seed"] for r in runs if r["run"].get("algo") == a) for a in ("ppo", "sac")}
    if seeds["ppo"] != seeds["sac"]:
        reasons.append(f"training seeds don't pair up: ppo {seeds['ppo']}, sac {seeds['sac']}")
    return reasons


def spread(xs: list[float]) -> dict | None:
    return {"median": round(statistics.median(xs), 4), "min": min(xs), "max": max(xs)} if xs else None


def summarize(runs: list[dict]) -> dict:
    out = {}
    for algo in ("ppo", "sac"):
        rs = [r for r in runs if r["run"].get("algo") == algo and not r["problem"]]
        finals = [r["eval"]["final"] for r in rs]
        reached = [r["eval"]["time_to_80"] for r in rs if r["eval"].get("time_to_80")]
        terms = sorted({t for f in finals for t in f["ends"]})
        gaps = [p["success"] - p["train_success"] for r in rs for p in r["eval"]["sweep"]
                if p.get("at_train_difficulty") and p.get("train_success") is not None]
        out[algo] = {
            "n": len(rs), "seeds": sorted(r["run"]["seed"] for r in rs),
            "success": spread([f["success"] for f in finals]),
            "time_to_80": {"reached": len(reached), "of": len(rs),
                           "train_min": spread([t["train_min"] for t in reached if t.get("train_min") is not None]),
                           "env_steps": spread([t["env_steps"] for t in reached])},
            "ends": {t: spread([f["ends"].get(t, 0) / f["episodes"] for f in finals]) for t in terms},
            "mean_length_s": spread([f["mean_length_s"] for f in finals]),
            "noise_gap": round(sum(gaps) / len(gaps), 4) if gaps else None,
        }
    return out


def verdict(algos: dict, refused: list[str]) -> str:
    if refused:
        return "no verdict: " + "; ".join(refused)
    if min(algos[a]["n"] for a in algos) < MIN_SEEDS:
        return f"not enough seeds ({MIN_SEEDS} per algorithm needed)"
    p, s = algos["ppo"]["success"], algos["sac"]["success"]
    if p["min"] > s["max"]:
        return "PPO better"
    if s["min"] > p["max"]:
        return "SAC better"
    return "no clear difference"


def markdown(result: dict) -> str:
    def rng(x, pct=True):
        if not x:
            return "n/a"
        f = (lambda v: f"{v:.0%}") if pct else (lambda v: f"{v:.3g}")
        return f"{f(x['median'])} ({f(x['min'])}-{f(x['max'])})"

    lines = [f"**Verdict:** {result['verdict']}", "",
             "| | PPO | SAC |", "| --- | --- | --- |"]
    a = result["algos"]
    rows = [("Runs (seeds)", lambda x: f"{x['n']} {x['seeds']}"),
            ("Final success, full difficulty: median (range)", lambda x: rng(x["success"])),
            ("Time to 80%, GPU min", lambda x: (f"{rng(x['time_to_80']['train_min'], False)}, reached {x['time_to_80']['reached']}/{x['time_to_80']['of']}"
                                                if x["time_to_80"]["reached"] else "not reached")),
            ("Time to 80%, env steps", lambda x: rng(x["time_to_80"]["env_steps"], False)),
            ("Episode length, s", lambda x: rng(x["mean_length_s"], False)),
            ("Noise in training (noise-free minus training success)", lambda x: "n/a" if x["noise_gap"] is None else f"{x['noise_gap']:+.0%}")]
    for t in sorted(set(a["ppo"]["ends"]) | set(a["sac"]["ends"])):
        rows.append((f"Ends: {t}", lambda x, t=t: rng(x["ends"].get(t))))
    lines += [f"| {name} | {fn(a['ppo'])} | {fn(a['sac'])} |" for name, fn in rows]
    bad = [r for r in result["runs"] if r["problem"]]
    if bad:
        lines += ["", "Runs left out:"] + [f"- {r['path']}: {r['problem']}" for r in bad]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="compare.py")
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--json", help="also write the result as JSON to this path ('-': stdout, after the table)")
    a = ap.parse_args(argv)
    runs = load_runs(a.dirs)
    ok = [r for r in runs if not r["problem"]]
    refused = fairness(ok) + [f"{r['path']}: {r['problem']}" for r in runs if r["problem"]]  # any failure: no verdict
    algos = summarize(runs)
    result = {"verdict": verdict(algos, refused), "refused": refused, "algos": algos,
              "runs": [{"path": r["path"], "algo": r["run"].get("algo"), "seed": r["run"].get("seed"),
                        "problem": r["problem"]} for r in runs]}
    print(markdown(result))
    if a.json == "-":
        print("\n=== JSON ===\n" + json.dumps(result, indent=2))
    elif a.json:
        Path(a.json).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
```

Note: the consistency checks run on the valid runs only (`fairness(ok)`), and every run with a problem adds its own refusal reason, so a session with any failed or missing run gets no verdict (spec: "Every run has an eval.json with no error").

- [ ] **Step 4: Run tests.** `uv run pytest -q tests/test_compare.py` → PASS (4). If `test_refuses_with_reasons`'s seed message differs, check that both "num_envs" and the seed pairing are reported; don't weaken the assertion.

- [ ] **Step 5: Commit.** `git add scripts/compare.py tests/test_compare.py && git commit -m "feat: compare.py judges a session from eval.json"`

---

### Task 8: Phase 2 gate (attended)

The user has pre-authorized uploading training scripts and submitting jobs in the DevRelDemos org (`16518049-9dd3-479f-9644-c5d112aa42d8`). Never re-upload a script version.

- [ ] **Step 1: Free local check.** Phase 1's 110-min packages are exported under `/private/tmp/claude-501/-Users-nick-hehr-src-viam-rslrl-policy-training/6ad05aef-6465-4f4c-bf34-2f8e197c100d/scratchpad/pair-110min-residual/` (re-export with `viam packages export --org-id=... --name=mug-push-sac-pilot --version=pair-110min-residual --type=ml_model --destination=<dir>` and untar if missing). Run twice:

```bash
uv run python -m mug_push.eval <that dir> --episodes=256 --device=cpu > <scratchpad>/gate-a.json
uv run python -m mug_push.eval <that dir> --episodes=256 --device=cpu > <scratchpad>/gate-b.json
cmp <scratchpad>/gate-a.json <scratchpad>/gate-b.json && echo identical
```

Expected: identical; both runs' `onnx_parity.pass` true; PPO's `final.success` near its training EMA of 0.953 (256 episodes on CPU, so allow a few points); SAC's below PPO's. Record both numbers.

- [ ] **Step 2: Upload v14.** `./build_mug.sh`, check the sdist contains `mug_push/eval.py`, then `viam training-script upload --path=dist/mug-push-train.tar.gz --org-id=16518049-9dd3-479f-9644-c5d112aa42d8 --script-name=mug-push-train --version=14 --framework=onnx --type=robot_policy --visibility=private`.

- [ ] **Step 3: One paired 110-min job with eval.** `viam train submit custom from-registry --org-id=16518049-9dd3-479f-9644-c5d112aa42d8 --dataset-id=6581c38d39e1f5ebd5bc0e0f --model-name=mug-push-sac-pilot --model-version=pair-110min-eval-1 --script-name=16518049-9dd3-479f-9644-c5d112aa42d8:mug-push-train --version=14 --container-id=e30ec691-a333-4d65-a8df-e3e7b18dc316 --args=algo=pair,time_limit_min=110,seed=1,sac_network=residual`. Wait for it (poll `viam train get --job-id=...` once a minute in the background). Pass: job time ≤ 130 min (`training_ended - training_started`), both runs' `eval.json` complete (`meta.error` null, `meta.skipped` empty or explained, parity passed), and `meta.eval_s` recorded.

- [ ] **Step 4: compare.py on it.** Export and untar the package, then `uv run python scripts/compare.py <dir>` → a table and "not enough seeds (3 per algorithm needed)". Then `uv run python scripts/compare.py <dir> <a Phase 1 package without eval.json, e.g. scratchpad/sac30>` → a "no verdict" line naming the Phase 1 run and "no eval.json", and that run listed under "Runs left out".

- [ ] **Step 5: Log and commit.** Append the gate results to `PILOT_LOG.md`: the local check (identical, PPO and SAC success), the job ID, job time, eval seconds, each run's final success, time to 80% and noise gap, and the note that the guard plan uses a 130-min job cap and a 13 A100-hour session cap. `git add PILOT_LOG.md && git commit -m "docs: Phase 2 gate results (pilot log)"`.

## Done when (Phase 2 gate)

- `uv run pytest -q` passes on the branch.
- Two local evals of the same checkpoint agree exactly, and PPO's noise-free success is near its training EMA.
- A paired 110-min job finishes inside 130 min with a complete `eval.json` for both runs.
- compare.py prints the table with "not enough seeds", and refuses a mismatched package with a clear reason.
