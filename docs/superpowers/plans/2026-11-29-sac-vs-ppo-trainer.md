# SAC vs PPO pilot: branch setup and SAC trainer — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A `sac-vs-ppo` branch whose mug-push training script can train PPO, SAC, or both side by side in one Viam job (one per GPU), on RSL-RL 6.0, with a wall-clock limit, producing the same model package for each.

**Architecture:** Branch from `mug-push` (it holds the mug-push task; main doesn't). Override mjlab's `rsl-rl-lib==5.5.2` pin with 6.0.0 on this branch only. SAC reuses `MugPushRunner`, which only gains a TensorBoard flush and a wall-clock limit (RSL-RL picks the algorithm from `cfg["algorithm"]["class_name"]`); the only new runtime piece is an env wrapper that runs mjlab with `auto_reset=False` and hands SAC each finished episode's real last observation. A small launcher runs `--algo=ppo` and `--algo=sac` as two child processes, one GPU and 10 vCPUs each.

**Tech Stack:** mjlab @ 6ab9846 (MuJoCo Warp), rsl-rl-lib 6.0.0 (`SAC`, `QMLPModel`, `SquashedGaussianDistribution`), PyTorch, onnxruntime, uv, pytest, Viam custom training jobs.

**Scope:** This plan covers the repo side of pilot Phase 0 and all of Phase 1 from the pilot doc ([Pilot plan: overnight SAC vs PPO agent loop](https://claude.ai/artifact/XAVZZjen7WnavTGpcJVvVf)). Not here: the eval harness and `compare.py` (Phase 2), the guard `bin/exp`, `budget.toml`, the watchdog and device setup (their own plan).

**Facts this plan relies on (checked 2026-11-29):**
- mjlab 6ab9846 has `ManagerBasedRlEnvCfg.auto_reset`. With it `False`, `step()` returns the terminal observation and marks done envs as pending; `step()` raises until `reset(env_ids=...)` is called for them. `reset()` replaces `extras["log"]` with the reset's termination/curriculum logs.
- mjlab's `RslRlVecEnvWrapper.step` sets `extras["time_outs"]`; it never resets envs itself.
- RSL-RL 6.0 `SAC.process_env_step` raises `ValueError` if a step has a done but no `extras["final_obs"]`.
- RSL-RL 6.0 `OffPolicyRunner` is `OnPolicyRunner` with a type hint; any `OnPolicyRunner` subclass (so `MjlabOnPolicyRunner`, `MugPushRunner`) runs SAC when `cfg["algorithm"]["class_name"] == "SAC"`.
- SAC's actor must use `SquashedGaussianDistribution`; critics must be `QMLPModel`, at least 2. The ONNX export (`get_policy().as_onnx()`) outputs the squashed mean, scaled to `action_range` (default `(-1, 1)`), with obs normalization inside.
- Mug push clips the *scaled* joint delta to ±`action_scale`, so a raw action of ±1 is the full range: SAC's default `action_range=(-1, 1)` matches what PPO can reach.
- RSL-RL 6.0 renamed TensorBoard tags: `Train/mean_reward` → `Training/mean_reward`, `Train/mean_episode_length` → `Training/mean_episode_length`, `Perf/total_fps` → `Performance/steps_per_second`. `Episode_Termination/*` keys are unchanged.
- The training image pins mjlab, which pins rsl-rl-lib 5.5.2; jobs need a new image.

## File structure

| File | Change | Responsibility |
| --- | --- | --- |
| `pyproject.toml` | modify | `[tool.uv] override-dependencies` for rsl-rl-lib 6.0.0 |
| `container/Dockerfile.train` | modify | install rsl-rl-lib 6.0.0 after mjlab |
| `mug_push/sac.py` | create | `FinalObsWrapper`, `mug_push_sac_cfg()`, `run_sac()` |
| `mug_push/pair.py` | create | the two-runs-per-job launcher |
| `mug_push/task/runner.py` | modify | TensorBoard flush in `learn`; `--time_limit_min` stop (`TimeLimitReached`) |
| `mug_push/train.py` | modify | `--algo`, `--time_limit_min`, metric tags, SAC/pair dispatch |
| `tests/test_mug_sac.py` | create | wrapper, config and CPU smoke + ONNX parity tests |
| `tests/test_mug_pair.py` | create | launcher tests |
| `tests/test_mug_runner.py`, `tests/test_mug_train_cli.py` | modify | time limit, new args, metric tags |
| `PILOT_LOG.md` | create | the pilot's running log |

All commands run from the worktree root. `uv run pytest` runs on CPU; mjlab env tests take tens of seconds each.

---

### Task 1: Branch, worktree and pilot log

**Files:**
- Create: `PILOT_LOG.md`
- Move: `docs/superpowers/plans/2026-11-29-sac-vs-ppo-trainer.md` (this file, untracked on main) into the worktree

- [ ] **Step 1: Create the worktree on a new branch from mug-push**

Use @superpowers:using-git-worktrees. The base is `mug-push`, not main: main lacks `mug_push/`. Don't merge main in; its only newer commit is the Isaac duck work.

```bash
git worktree add ../viam-rslrl-policy-training-sac -b sac-vs-ppo mug-push
mkdir -p ../viam-rslrl-policy-training-sac/docs/superpowers/plans
mv docs/superpowers/plans/2026-11-29-sac-vs-ppo-trainer.md ../viam-rslrl-policy-training-sac/docs/superpowers/plans/
cd ../viam-rslrl-policy-training-sac
uv sync
```

- [ ] **Step 2: Baseline the mug-push tests on rsl-rl 5.5.2**

Run: `uv run pytest -q tests/test_mug*.py 2>&1 | tail -5`
Expected: all pass. Write the pass/fail count down; Task 2 compares against it.

- [ ] **Step 3: Start the pilot log**

Create `PILOT_LOG.md`:

```markdown
# Pilot log: SAC vs PPO agent loop

Append only. Each entry: date, phase, kind (Worked well / Needed fixing / Lesson), evidence (commit, job ID, log line, link).
"Needed fixing" entries tag the cause: false assumption, inaccurate source, platform issue, or code bug.

## Unchecked assumptions

- [ ] A PPO and a SAC run fit side by side in one job (memory, CPU, and both under 120 min).
- [ ] Mug-push run times hold for SAC.
- [ ] Viam's per-hour training rate makes a 12 A100-hour session cap affordable.
- [x] mjlab 6ab9846 has auto_reset=False. Confirmed 2026-11-29 (mjlab/envs/manager_based_rl_env.py:144).

## Entries

### 2026-11-29 · Phase 0 · Worked well
Branched sac-vs-ppo from mug-push rather than main: main has no mug_push package. Evidence: `git log --oneline main..mug-push` (57 commits).
```

- [ ] **Step 4: Commit**

```bash
git add PILOT_LOG.md docs/superpowers/plans/2026-11-29-sac-vs-ppo-trainer.md
git commit -m "chore: start the SAC vs PPO pilot branch and log"
```

---

### Task 2: rsl-rl-lib 6.0.0 on this branch

**Files:**
- Modify: `pyproject.toml`
- Test: `tests/test_mug_sac.py` (create)

- [ ] **Step 1: Write the failing test**

Create `tests/test_mug_sac.py`:

```python
from importlib.metadata import version


def test_rsl_rl_6_with_sac():
    assert version("rsl-rl-lib") == "6.0.0"
    from rsl_rl.algorithms import SAC  # noqa: F401
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest -q tests/test_mug_sac.py`
Expected: FAIL, `assert '5.5.2' == '6.0.0'`.

- [ ] **Step 3: Override mjlab's pin**

Append to `pyproject.toml`:

```toml
[tool.uv]
# The pilot needs RSL-RL 6.0's SAC; mjlab 6ab9846 pins 5.5.2. This branch only: main stays on 5.5.2.
override-dependencies = ["rsl-rl-lib==6.0.0"]
```

Run: `uv lock && uv sync`

- [ ] **Step 4: Run the new test and the mug-push suite**

Run: `uv run pytest -q tests/test_mug*.py 2>&1 | tail -5`
Expected: `test_rsl_rl_6_with_sac` passes; the rest match Task 1 Step 2's count. These tests cover the env, not PPO's `learn()` on 6.0; the first PPO training run on 6.0 is Task 7 Step 6's CLI check. A new failure here is an RSL-RL 6.0 incompatibility: fix it in the mug-push code if small, otherwise stop and log it in `PILOT_LOG.md` (Needed fixing, platform issue) and switch to fallback path B or C from the pilot doc. Don't fix `rl_insert/` or duck tests on this branch.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml uv.lock tests/test_mug_sac.py
git commit -m "build: rsl-rl-lib 6.0.0 on the pilot branch for SAC"
```

---

### Task 3: Metric tags renamed in RSL-RL 6.0

**Files:**
- Modify: `mug_push/train.py` (`METRIC_TAGS`)
- Test: `tests/test_mug_train_cli.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_mug_train_cli.py`:

```python
def test_metrics_read_rsl_rl_6_tags(tmp_path):
    from torch.utils.tensorboard import SummaryWriter

    from mug_push.train import build_metrics

    w = SummaryWriter(str(tmp_path))
    for it in range(3):
        w.add_scalar("Training/mean_reward", float(it), it)
        w.add_scalar("Training/mean_episode_length", 50.0, it)
        w.add_scalar("Performance/steps_per_second", 100.0, it)
        w.add_scalar("Episode_Termination/success", 1.0, it)
        w.add_scalar("Episode_Termination/time_out", 3.0, it)
    w.close()
    m = build_metrics(tmp_path)
    assert m["mean_reward"] == [0.0, 1.0, 2.0]
    assert m["mean_episode_length"] == [50.0] * 3
    assert m["steps_per_s"] == [100.0] * 3
    assert m["success_rate"] == [0.25] * 3
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest -q tests/test_mug_train_cli.py::test_metrics_read_rsl_rl_6_tags`
Expected: FAIL with `KeyError: 'mean_reward'`.

- [ ] **Step 3: Rename the tags**

In `mug_push/train.py`, in `METRIC_TAGS`, change three values:

```python
    "mean_reward": "Training/mean_reward",
    "mean_episode_length": "Training/mean_episode_length",
    "steps_per_s": "Performance/steps_per_second",
```

- [ ] **Step 4: Run it to see it pass**

Run: `uv run pytest -q tests/test_mug_train_cli.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add mug_push/train.py tests/test_mug_train_cli.py
git commit -m "fix: read RSL-RL 6.0's renamed TensorBoard tags into model_metrics.json"
```

---

### Task 4: Final-observation env wrapper

**Files:**
- Create: `mug_push/sac.py`
- Test: `tests/test_mug_sac.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_mug_sac.py` (move the new imports up to the file's top):

```python
import pytest
import torch

from mug_push.task import mug_push_env_cfg


def _env(num_envs=4, auto_reset=False, episode_s=0.15):  # 0.15 s = 3 policy steps at 20 Hz
    from mjlab.envs import ManagerBasedRlEnv

    cfg = mug_push_env_cfg()
    cfg.scene.num_envs, cfg.auto_reset, cfg.episode_length_s = num_envs, auto_reset, episode_s
    return ManagerBasedRlEnv(cfg, device="cpu")


@pytest.fixture(scope="module")
def wrapped():
    from mug_push.sac import FinalObsWrapper

    w = FinalObsWrapper(_env())
    yield w
    w.close()


def test_refuses_an_auto_resetting_env():
    from mug_push.sac import FinalObsWrapper

    env = _env(auto_reset=True)
    try:
        with pytest.raises(AssertionError, match="auto_reset=False"):
            FinalObsWrapper(env)
    finally:
        env.close()


def test_time_out_hands_over_the_last_obs_and_resets(wrapped):
    zeros = torch.zeros(wrapped.num_envs, wrapped.num_actions)
    wrapped.unwrapped.reset()
    _, _, dones, extras = wrapped.step(zeros)
    assert not dones.any() and "final_obs" not in extras
    wrapped.step(zeros)
    obs, _, dones, extras = wrapped.step(zeros)  # 3rd step: every env times out
    assert dones.all() and extras["time_outs"].all()
    final = extras["final_obs"]
    assert not torch.equal(final["actor"], obs["actor"])  # terminal state vs post-reset state
    assert (wrapped.unwrapped.episode_length_buf == 0).all()
    assert "Episode_Termination/time_out" in extras["log"]  # the reset's log reaches this step
    wrapped.step(zeros)  # no "must be reset" error: the wrapper reset them
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest -q tests/test_mug_sac.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'mug_push.sac'`.

- [ ] **Step 3: Write the wrapper**

Create `mug_push/sac.py`:

```python
"""SAC for MugPush-SO101 on RSL-RL 6.0: the env wrapper, the agent config and the training run."""

from __future__ import annotations

from mjlab.rl import RslRlVecEnvWrapper


class FinalObsWrapper(RslRlVecEnvWrapper):
    """mjlab's RSL-RL wrapper for off-policy training.

    SAC needs each finished episode's real last observation (extras["final_obs"]), which an
    auto-resetting env has already overwritten. So the env runs with auto_reset=False: step()
    returns the terminal observation, this wrapper keeps it as final_obs, resets the finished envs,
    and returns the post-reset observation. reset() replaces extras["log"] with the episode's
    termination and curriculum logs; they're merged into this step's log, as auto-reset does.
    """

    def __init__(self, env, clip_actions: float | None = None):
        assert not env.unwrapped.cfg.auto_reset, "build the env with auto_reset=False"
        super().__init__(env, clip_actions)

    def step(self, actions):
        obs, rew, dones, extras = super().step(actions)
        done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
        if len(done_ids) == 0:
            return obs, rew, dones, extras
        final, step_log = obs.clone(), dict(extras.get("log", {}))
        obs_dict, reset_extras = self.unwrapped.reset(env_ids=done_ids)
        log = {**step_log, **reset_extras.get("log", {})}
        return self._to_tensordict(obs_dict), rew, dones, {**extras, "log": log, "final_obs": final}
```

- [ ] **Step 4: Run them to see them pass**

Run: `uv run pytest -q tests/test_mug_sac.py`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add mug_push/sac.py tests/test_mug_sac.py
git commit -m "feat: env wrapper that gives SAC each episode's final observation"
```

---

### Task 5: SAC agent config and training run

**Files:**
- Modify: `mug_push/sac.py`, `mug_push/task/runner.py`
- Test: `tests/test_mug_sac.py`

- [ ] **Step 1: Write the failing smoke test**

This one test covers the config, the run and the Phase 1 ONNX parity requirement (1e-4). Append to `tests/test_mug_sac.py`:

```python
def test_sac_trains_two_iterations_and_exports_a_matching_onnx(tmp_path):
    import numpy as np
    import onnxruntime as ort
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from tensordict import TensorDict

    from mug_push.sac import mug_push_sac_cfg, run_sac
    from rsl_rl.algorithms import SAC

    env_cfg = mug_push_env_cfg()
    env_cfg.scene.num_envs = 16
    agent = mug_push_sac_cfg()
    agent["algorithm"].update(num_warmup_transitions=16, batch_size=64, num_updates=2, replay_buffer_capacity=10_000)
    agent.update(max_iterations=2, save_interval=1, run_name="smoke")
    log_dir = tmp_path / "smoke"
    runner = run_sac(env_cfg, agent, log_dir, seed=1, device="cpu")
    assert isinstance(runner.alg, SAC)

    ea = EventAccumulator(str(log_dir))
    ea.Reload()
    losses = [e.value for t in ea.Tags()["scalars"] if t.startswith("Loss/") for e in ea.Scalars(t)]
    assert losses and np.isfinite(losses).all()

    sess = ort.InferenceSession(str(log_dir / "smoke.onnx"))
    name, n = sess.get_inputs()[0].name, sess.get_inputs()[0].shape[1]
    x = torch.randn(64, n)  # mjlab exports a fixed batch of 1 (no dynamic axes): one row per call
    got = np.concatenate([sess.run(None, {name: x[i : i + 1].numpy()})[0] for i in range(64)])
    policy = runner.alg.get_policy().cpu().eval()
    with torch.no_grad():
        want = policy(TensorDict({"actor": x}, batch_size=[64])).numpy()
    assert np.abs(got - want).max() < 1e-4
    assert np.abs(got).max() <= 1.0 + 1e-6  # squashed: inside the action range
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest -q tests/test_mug_sac.py::test_sac_trains_two_iterations_and_exports_a_matching_onnx`
Expected: FAIL with `ImportError: cannot import name 'mug_push_sac_cfg'`.

- [ ] **Step 3: Write the config and the run**

First, in `mug_push/task/runner.py`, give `MugPushRunner` a `learn` override that flushes TensorBoard however training ends (normal, fail-fast, or Task 6's time limit). It's `PegInsertRunner.learn` from `rl_insert/task/runner.py`: RSL-RL writes TensorBoard from a background thread and never closes the writer, so `model_metrics.json` and this smoke test could read a stale event file.

```python
    def learn(self, *args, **kwargs) -> None:
        try:
            super().learn(*args, **kwargs)
        finally:
            writer = getattr(self.logger, "writer", None)
            if writer is not None and hasattr(writer, "flush"):
                writer.flush()
```

Then append to `mug_push/sac.py`:

```python
import os
from dataclasses import asdict
from pathlib import Path

from mug_push.task.env_cfg import PPO_GAMMA
from mug_push.task.runner import MugPushRunner, mug_push_ppo_cfg

HIDDEN = (256, 128, 64)  # the PPO networks' size: the comparison is the algorithm, not capacity
SAC_STEPS_PER_ENV = 8


def sac_iterations(ppo_iterations: int) -> int:
    """SAC iterations that collect as many env steps as `ppo_iterations` PPO iterations (24 steps each),
    so --max_iterations and --fail_fast_iters mean the same amount of experience for both."""
    return ppo_iterations * mug_push_ppo_cfg().num_steps_per_env // SAC_STEPS_PER_ENV


def mug_push_sac_cfg() -> dict:
    """RSL-RL 6.0 SAC on the PPO run's settings (gamma, save interval, logging).

    Same gamma as PPO: the success reward is sized from it (env_cfg). Squashed actions in (-1, 1)
    cover the task's whole clipped action range. Everything else is RSL-RL's SAC default.
    ponytail: num_steps_per_env, num_updates and batch_size are starting values; Phase 4 tunes the
    allow-listed ones within budget.toml's ranges.
    """
    cfg = asdict(mug_push_ppo_cfg())
    cfg.update(experiment_name="mug_push_so101_sac", num_steps_per_env=SAC_STEPS_PER_ENV)
    # Lists, not mjlab's tuples: SAC.__init__ does `obs_groups + []` (rsl_rl/algorithms/sac.py:226).
    cfg["obs_groups"] = {"actor": ["actor"], "critic": ["critic"]}
    cfg["actor"] = {
        "class_name": "MLPModel",
        "hidden_dims": HIDDEN,
        "activation": "elu",
        "obs_normalization": True,  # exported into the ONNX graph
        "distribution_cfg": {"class_name": "SquashedGaussianDistribution"},
    }
    cfg["critic"] = {"class_name": "QMLPModel", "hidden_dims": HIDDEN, "activation": "elu", "obs_normalization": True}
    cfg["algorithm"] = {
        "class_name": "SAC",
        "gamma": PPO_GAMMA,
        "num_critics": 2,
        "num_updates": 8,
        "batch_size": 4096,
        "actor_learning_rate": 3e-4,
        "critic_learning_rate": 3e-4,
        # RSL-RL's default is 10M transitions, allocated up front: several GB of the A100. 2M is ~490
        # steps of history per env at the default 4,096 envs. ponytail: raise it if Phase 1 shows SAC forgetting.
        "replay_buffer_capacity": 2_000_000,
    }
    return cfg


def run_sac(env_cfg, agent_cfg: dict, log_dir: Path, seed: int, device: str | None = None) -> MugPushRunner:
    """mjlab's run_train, for SAC: same seeding and runner, but the env runs with auto_reset=False
    behind FinalObsWrapper. No training video. Returns the runner (its env is closed)."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.utils.torch import configure_torch_backends

    if device is None:
        device = "cpu" if os.environ.get("CUDA_VISIBLE_DEVICES", "") == "" else "cuda:0"
    configure_torch_backends()
    env_cfg.auto_reset = False
    env_cfg.seed = agent_cfg["seed"] = seed
    env = FinalObsWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device), clip_actions=agent_cfg.get("clip_actions"))
    try:
        runner = MugPushRunner(env, agent_cfg, str(log_dir), device)
        runner.learn(num_learning_iterations=agent_cfg["max_iterations"], init_at_random_ep_len=True)
    finally:
        env.close()
    return runner
```

- [ ] **Step 4: Run it to see it pass**

Run: `uv run pytest -q tests/test_mug_sac.py`
Expected: PASS (4 tests). If SAC rejects an argument, read its `__init__` in `.venv/lib/python3.12/site-packages/rsl_rl/algorithms/sac.py` and fix the config there, not the test.

- [ ] **Step 5: Commit**

```bash
git add mug_push/sac.py mug_push/task/runner.py tests/test_mug_sac.py
git commit -m "feat: RSL-RL 6.0 SAC config and training run for mug push"
```

---

### Task 6: Wall-clock limit

The guard passes each job a wall-clock limit, and the wall-clock budget is half of the fair comparison. A run that hits it saves a final checkpoint and ends as a success, not a failure.

**Files:**
- Modify: `mug_push/task/runner.py`
- Test: `tests/test_mug_runner.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_mug_runner.py`:

```python
from types import SimpleNamespace


def _timed(limit_s, started_s_ago, tmp_path, monkeypatch):
    import time

    saved = []
    monkeypatch.setattr(MugPushRunner, "save", lambda self, path, infos=None: saved.append(path))
    r = object.__new__(MugPushRunner)
    r.time_limit_s, r._t0 = limit_s, time.monotonic() - started_s_ago
    r.logger = SimpleNamespace(log_dir=str(tmp_path))
    return r, saved


def test_time_limit_saves_then_stops(tmp_path, monkeypatch):
    from mug_push.task.runner import TimeLimitReached

    r, saved = _timed(60, 61, tmp_path, monkeypatch)
    with pytest.raises(TimeLimitReached):
        r._check_time(12)
    assert saved == [str(tmp_path / "model_12.pt")]


def test_time_limit_off_or_not_reached(tmp_path, monkeypatch):
    for limit, ago in ((0, 10_000), (60, 30)):
        r, saved = _timed(limit, ago, tmp_path, monkeypatch)
        r._check_time(12)
        assert saved == []
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest -q tests/test_mug_runner.py`
Expected: FAIL with `AttributeError: ... '_check_time'`.

- [ ] **Step 3: Add the limit to MugPushRunner**

In `mug_push/task/runner.py`, add `import os` and `import time` at the top, then add above `class MugPushRunner`:

```python
class TimeLimitReached(Exception):
    """Training stopped at its wall-clock limit (--time_limit_min). The run is complete, not failed."""
```

In `MugPushRunner`, add a class attribute next to `fail_fast_iters`:

```python
    time_limit_s = 0.0  # set from mug_push.train's --time_limit_min (0: none); single-GPU runs only
```

In `__init__`, after `super().__init__(...)`, add `self._t0 = time.monotonic()`. In `watched_log`, after `log(**kw)`, add `self._check_time(kw["it"])`. (A time-limit stop raises inside `learn`, so Task 5's `learn` override still flushes TensorBoard.) Then add the method:

```python
    def _check_time(self, it: int) -> None:
        """Past the limit: save this iteration's checkpoint (and ONNX) and stop.
        ponytail: each rank reads its own clock, so a multi-GPU run could stop on one rank and hang the other;
        train.py refuses the limit with more than one GPU."""
        if self.time_limit_s and time.monotonic() - self._t0 >= self.time_limit_s:
            self.save(os.path.join(self.logger.log_dir, f"model_{it}.pt"))
            raise TimeLimitReached(f"wall-clock limit reached at iteration {it}")
```

- [ ] **Step 4: Run them to see them pass**

Run: `uv run pytest -q tests/test_mug_runner.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add mug_push/task/runner.py tests/test_mug_runner.py
git commit -m "feat: wall-clock limit that saves and ends a run cleanly"
```

---

### Task 7: `--algo` and `--time_limit_min` in the training script

**Files:**
- Modify: `mug_push/train.py` (`parse_args`, `train`, `_run`)
- Test: `tests/test_mug_train_cli.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_mug_train_cli.py`:

```python
def test_algo_and_time_limit_args():
    a = parse_args(["--model_output_directory=/o"])
    assert a.algo == "ppo" and a.time_limit_min == 0
    a = parse_args(["--model_output_directory=/o", "--algo='sac'", "--time_limit_min=90"])
    assert a.algo == "sac" and a.time_limit_min == 90


@pytest.mark.parametrize("bad", [["--algo=sac", "--resume_from=viam:o/m@1"], ["--algo=pair", "--resume_from=viam:o/m@1"],
                                 ["--algo=sac", "--gpus=2"], ["--time_limit_min=90", "--gpus=2"], ["--algo=dqn"]])
def test_invalid_combinations_exit_2(bad):
    with pytest.raises(SystemExit) as e:
        parse_args(["--model_output_directory=/o", *bad])
    assert e.value.code == 2
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest -q tests/test_mug_train_cli.py`
Expected: FAIL with `AttributeError: 'Namespace' object has no attribute 'algo'`.

- [ ] **Step 3: Add the args**

In `parse_args`, before `a = p.parse_args(argv)`:

```python
    p.add_argument("--algo", type=unquote, choices=("ppo", "sac", "pair"), default="ppo",
                   help="pair: one PPO and one SAC run side by side, one GPU each (mug_push.pair)")
    p.add_argument("--time_limit_min", type=lambda s: float(unquote(s)), default=0,
                   help="stop and package the run after this many minutes of training (0: no limit)")
```

After `a = p.parse_args(argv)`, before the `run_name` line:

```python
    if a.algo != "ppo" and a.resume_from:
        p.error("--resume_from is PPO only (it loads a PPO teacher checkpoint)")
    if (a.algo == "sac" or a.time_limit_min) and a.gpus > 1:
        p.error("SAC and --time_limit_min run on one GPU: pass --gpus=1")
```

(`--gpus=0`, "all", is allowed: SAC never uses torchrunx, and the pair launcher drops `--gpus` and shows each child one GPU.)

- [ ] **Step 4: Run them to see them pass**

Run: `uv run pytest -q tests/test_mug_train_cli.py`
Expected: PASS.

- [ ] **Step 5: Dispatch SAC and apply the limit in `train()`**

In `train()`:

1. Change the video line to `video = not probe and a.algo == "ppo" and a.gl["backend"] is not None and a.video_every_iters > 0`.
2. After `MugPushRunner.fail_fast_iters = ...`, add `MugPushRunner.time_limit_s = 0 if probe else a.time_limit_min * 60`.
3. After computing `gpus`, add `if a.algo == "ppo" and a.time_limit_min and gpus > 1: raise RuntimeError("--time_limit_min runs on one GPU: pass --gpus=1")` (a 2-GPU host with `--gpus=0` lands here; SAC is always single-GPU, so it's exempt). `RuntimeError`, not `SystemExit`: probe mode's `except Exception` must still write `probe.json`.
3a. In the SAC branch below, `--max_iterations` and `--fail_fast_iters` keep their PPO meaning (amounts of experience): PPO collects 24 steps per env per iteration and SAC 8, so both go through `sac_iterations()` (0 stays 0).
4. Replace the `if gpus <= 1: _run(...)` branch with:

```python
        if a.algo == "sac":
            from mug_push.sac import mug_push_sac_cfg, run_sac, sac_iterations

            sac = mug_push_sac_cfg()
            sac.update(run_name=a.run_name, max_iterations=sac_iterations(agent.max_iterations))
            MugPushRunner.fail_fast_iters = sac_iterations(MugPushRunner.fail_fast_iters)
            _stop_at_limit(lambda: run_sac(env_cfg, sac, log_dir, a.seed))
        elif gpus <= 1:
            _stop_at_limit(lambda: _run(TASK_ID, cfg, log_dir, MugPushRunner.fail_fast_iters, MugPushRunner.time_limit_s))
```

5. `_run` sets the runner's class settings because torchrunx workers are fresh processes; give it the limit too: add a `time_limit_s: float = 0.0` parameter and `MugPushRunner.time_limit_s = time_limit_s` next to its `fail_fast_iters` line. The multi-GPU call keeps passing no limit (step 3 refuses one).
6. Add at module level:

```python
def _stop_at_limit(run) -> None:
    """A run that hits --time_limit_min has saved its last checkpoint: package it like a finished run."""
    from mug_push.task.runner import TimeLimitReached

    try:
        run()
    except TimeLimitReached as e:
        logger.info("%s", e)
```

- [ ] **Step 6: CPU check of both algorithms through `main`**

Run:

```bash
uv run python -m mug_push.train --model_output_directory=/tmp/sac-cli --dataset_file=x --algo=sac \
  --num_envs=16 --max_iterations=2 --video_every_iters=0 && ls /tmp/sac-cli
uv run python -m mug_push.train --model_output_directory=/tmp/ppo-cli --dataset_file=x --algo=ppo \
  --num_envs=16 --max_iterations=2 --video_every_iters=0 && ls /tmp/ppo-cli
```

Expected: both list `checkpoint.pt config.json model_metrics.json policy.onnx tmp`. SAC on 16 envs never leaves its 100,000-transition warm-up in 6 iterations (`--max_iterations=2` scales to 6 for SAC); that's fine here, the smoke test in Task 5 covers updates. Then run `uv run pytest -q tests/test_mug*.py` (all pass).

- [ ] **Step 7: Commit**

```bash
git add mug_push/train.py tests/test_mug_train_cli.py
git commit -m "feat: --algo=sac and --time_limit_min in the mug-push training script"
```

---

### Task 8: Two runs per job

**Files:**
- Create: `mug_push/pair.py`
- Modify: `mug_push/train.py` (`main`)
- Test: `tests/test_mug_pair.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_mug_pair.py`:

```python
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from mug_push.pair import child_cmd, child_env, run_pair

ARGV = ["--model_output_directory=/o", "--dataset_file=/d", "--algo=pair", "--seed=3", "--run_name=r",
        "--video_every_iters=250", "--time_limit_min=100"]


def test_child_cmd_swaps_algo_output_name_and_video():
    cmd = child_cmd(ARGV, "sac", Path("/o"), "r")
    assert cmd[:3] == [sys.executable, "-m", "mug_push.train"]
    assert "--dataset_file=/d" in cmd and "--seed=3" in cmd and "--time_limit_min=100" in cmd
    assert "--algo=pair" not in cmd and "--video_every_iters=250" not in cmd
    assert cmd[-4:] == ["--algo=sac", "--model_output_directory=/o/sac", "--run_name=r-sac", "--video_every_iters=0"]


def test_child_env_pins_one_gpu_and_ten_cpus():
    env = child_env(1)
    assert env["CUDA_VISIBLE_DEVICES"] == "1" and env["OMP_NUM_THREADS"] == "10"


class FakeProc:
    def __init__(self, rc):
        self.rc, self.terminated = rc, False

    def poll(self):
        return self.rc

    def terminate(self):
        self.terminated = True
        self.rc = -15


def _run(tmp_path, codes):
    launched = []

    def popen(cmd, env):
        launched.append((cmd, env["CUDA_VISIBLE_DEVICES"]))
        return FakeProc(codes[len(launched) - 1])

    a = SimpleNamespace(model_output_directory=tmp_path, run_name="r")
    rc = run_pair(a, ARGV, popen=popen, poll_s=0, gpus=2)
    return rc, launched, json.loads((tmp_path / "pair.json").read_text())


def test_pair_needs_two_gpus(tmp_path):
    import pytest

    a = SimpleNamespace(model_output_directory=tmp_path, run_name="r")
    with pytest.raises(SystemExit, match="2 GPUs"):
        run_pair(a, ARGV, popen=None, gpus=1)


def test_pair_runs_ppo_on_gpu0_and_sac_on_gpu1(tmp_path):
    rc, launched, result = _run(tmp_path, [0, 0])
    assert rc == 0
    assert [(c[-4], gpu) for c, gpu in launched] == [("--algo=ppo", "0"), ("--algo=sac", "1")]
    assert result["ppo"]["returncode"] == 0 and "wall_s" in result["sac"]


def test_pair_fails_when_either_run_fails(tmp_path):
    rc, _, result = _run(tmp_path, [0, 1])
    assert rc == 1 and result["sac"]["returncode"] == 1


def test_a_failed_run_stops_the_other(tmp_path):
    rc, _, result = _run(tmp_path, [None, 1])  # PPO still running when SAC fails
    assert rc == 1 and result["ppo"]["returncode"] == -15


def test_child_cmd_rejects_space_separated_args():
    import pytest

    with pytest.raises(AssertionError, match="--key=value"):
        child_cmd(["--algo", "pair"], "sac", Path("/o"), "r")
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest -q tests/test_mug_pair.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'mug_push.pair'`.

- [ ] **Step 3: Write the launcher**

Create `mug_push/pair.py`:

```python
"""One Viam job, two runs side by side: PPO on GPU 0 and SAC on GPU 1, same seed and settings.

mug_push.train --algo=pair runs this. A Viam job has 2 A100s and 21 vCPUs: each run gets one GPU
and 10 threads, the launcher the last vCPU. Each child writes its own package to <out>/ppo and
<out>/sac; <out>/pair.json records both exit codes and wall times. Training videos are off: there's
no hardware encoder, and encoding would compete with training for the CPUs.
ponytail: both children print to the job log interleaved; prefix lines if the logs get unreadable.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ALGOS = ("ppo", "sac")  # index = GPU
CPUS_PER_RUN = 10
DROP = ("--algo", "--model_output_directory", "--run_name", "--video_every_iters", "--gpus")


def child_cmd(argv: list[str], algo: str, out: Path, run_name: str) -> list[str]:
    # Viam passes every argument as --key=value; a bare "--key value" would leave a stray value here.
    assert all(x.startswith("--") and "=" in x for x in argv), f"expected --key=value args: {argv}"
    keep = [x for x in argv if x.split("=", 1)[0] not in DROP]
    return [sys.executable, "-m", "mug_push.train", *keep, f"--algo={algo}",
            f"--model_output_directory={out / algo}", f"--run_name={run_name}-{algo}", "--video_every_iters=0"]


def child_env(gpu: int) -> dict[str, str]:
    n = str(CPUS_PER_RUN)
    return {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "OMP_NUM_THREADS": n, "MKL_NUM_THREADS": n}


def run_pair(a, argv: list[str], popen=subprocess.Popen, poll_s: float = 10.0, gpus: int | None = None) -> int:
    """A failed run stops the other: a SAC fail-fast also ends that job's PPO baseline, and the
    pair is retried or reported as one failed job."""
    if gpus is None:
        import torch

        gpus = torch.cuda.device_count()
    if gpus < len(ALGOS):
        raise SystemExit(f"--algo=pair needs {len(ALGOS)} GPUs, this host has {gpus}")
    out = a.model_output_directory
    t0 = time.monotonic()
    procs = {algo: popen(child_cmd(argv, algo, out, a.run_name), env=child_env(gpu)) for gpu, algo in enumerate(ALGOS)}
    result: dict[str, dict] = {}
    while len(result) < len(procs):
        for algo, p in procs.items():
            if algo not in result and (rc := p.poll()) is not None:
                result[algo] = {"returncode": rc, "wall_s": round(time.monotonic() - t0, 1)}
                if rc != 0:  # a failed pair is a failed job: don't keep billing the other GPU
                    for other, q in procs.items():
                        if other not in result:
                            q.terminate()
        time.sleep(poll_s)
    (out / "pair.json").write_text(json.dumps(result, indent=2) + "\n")
    return 0 if all(r["returncode"] == 0 for r in result.values()) else 1
```

- [ ] **Step 4: Run them to see them pass**

Run: `uv run pytest -q tests/test_mug_pair.py`
Expected: PASS (7 tests). ponytail: the launcher doesn't forward signals; if Viam cancels a job, the container dies with both children anyway.

- [ ] **Step 5: Route `--algo=pair` in `main`**

In `mug_push/train.py` `main()`, right after `a.model_output_directory.mkdir(...)` (before `select_gl`: each child picks its own GL):

```python
    if a.algo == "pair":
        from mug_push.pair import run_pair

        raise SystemExit(run_pair(a, argv if argv is not None else sys.argv[1:]))
```

Add `import sys` at the top. Pair is train-only: in `parse_args`, add `if a.algo == "pair" and a.mode != "train": p.error("--algo=pair trains; probe each algorithm on its own")`, with a test case `["--algo=pair", "--mode=probe"]` added to `test_invalid_combinations_exit_2`.

- [ ] **Step 6: Run the suite**

Run: `uv run pytest -q tests/test_mug*.py`
Expected: all pass.

- [ ] **Step 7: Commit**

```bash
git add mug_push/pair.py mug_push/train.py tests/test_mug_pair.py tests/test_mug_train_cli.py
git commit -m "feat: --algo=pair runs PPO and SAC side by side, one GPU each"
```

---

### Task 9: Training image with rsl-rl-lib 6.0.0

**Files:**
- Modify: `container/Dockerfile.train`

- [ ] **Step 1: Install rsl-rl-lib 6.0.0 after mjlab**

In `container/Dockerfile.train`, add `ARG RSL_RL_VERSION=6.0.0` under the other ARGs. The main `RUN pip install` block installs mjlab inside one multi-line package list; insert a new line `    && pip install "rsl-rl-lib==${RSL_RL_VERSION}" \` after the list's last line (`"viam-sdk>=0.85" onnxruntime tensorboard \`) and before `&& python3 -c ...`. pip will warn that mjlab wants 5.5.2; that's expected. Extend the check to `python3 -c "import torch, mjlab, mujoco_warp, onnxruntime, viam; from rsl_rl.algorithms import SAC; print('torch', torch.__version__, torch.version.cuda)"`.

- [ ] **Step 2: Build and check**

```bash
docker build --platform linux/amd64 -f container/Dockerfile.train -t hipsterbrown/viam-rl-insert-train:0.2.0-1 .
docker run --rm --platform linux/amd64 hipsterbrown/viam-rl-insert-train:0.2.0-1 \
  python3 -c "import importlib.metadata as m; print(m.version('rsl-rl-lib'))"
```

Expected: `6.0.0`. Never re-push a tag: if the image changes again, bump to `0.2.0-2`.

- [ ] **Step 3: Commit**

```bash
git add container/Dockerfile.train
git commit -m "build: training image with rsl-rl-lib 6.0.0 for the pilot"
```

- [ ] **Step 4: Push and register the image**

Push `hipsterbrown/viam-rl-insert-train:0.2.0-1` and register it as a training container in DevRelDemos, the same way as `0.1.0-1`.

---

### Task 10: First jobs on Viam (attended)

You (or Claude, in an attended session) launch these. Check each command's exact flags with `viam training-script upload --help` and `viam train submit custom from-registry --help`, and copy the org ID and the dataset placeholder from the mug-push v11 job.

- [ ] **Step 1: Build and upload the script as a new version**

```bash
./build_mug.sh   # dist/mug-push-train.tar.gz
viam training-script upload --path=dist/mug-push-train.tar.gz --script-name=mug-push-train --version=12 ...
```

- [ ] **Step 2: Probe both algorithms on the new image**

Submit `mug-push-train` v12 on container `0.2.0-1` twice, with `mode=probe algo=ppo` and `mode=probe algo=sac`. Expected: each package's `probe.json` has `seconds` and no `error`.

- [ ] **Step 3: One 30-minute SAC run**

Submit with `algo=sac gpus=1 time_limit_min=30 seed=1`. Phase 1 passes when:
- `model_metrics.json`'s `success_rate` is above zero by the end and rising;
- the package's `policy.onnx` has the same input and output names and shapes as a PPO mug-push package's (open both with `onnxruntime.InferenceSession` and compare `get_inputs()` / `get_outputs()`), so `devrel:rl-policy` runs it unchanged. ONNX-vs-PyTorch parity to 1e-4 is covered by Task 5's test, which exercises the same export code.

If SAC hasn't succeeded once in 30 minutes, log it (Needed fixing) and try one change at a time from `mug_push_sac_cfg()`: `num_updates`, `batch_size`, then the learning rates. Record each try's job ID.

- [ ] **Step 4: One paired job, to time it**

Submit with `algo=pair time_limit_min=110 seed=1` (110 leaves 10 of the 120-minute job cap for startup and packaging). From `pair.json` and the two `model_metrics.json` files, record in `PILOT_LOG.md`: each run's wall time, iterations reached, steps per second and peak GPU memory if logged. Mark the "fit side by side" and "mug-push run times hold for SAC" assumptions confirmed or wrong.

- [ ] **Step 5: Task decision**

If the paired job fits in 120 minutes with SAC learning, mug push is the pilot's task for every phase. If it doesn't, the pilot doc's fallback is Lift-Cube-Yam; that needs its own training entry and is a new plan, not a change to this one.

- [ ] **Step 6: Log and commit**

```bash
git add PILOT_LOG.md
git commit -m "docs: Phase 1 results in the pilot log"
```

---

### Task 11: SAC settings as training-script arguments

Phase 1's first SAC runs didn't learn mug push (curriculum stuck at 0.15 while PPO reached 0.85 in the same 30 minutes, job 6b0c7310a4f2626a3f372ae1). Tuning needs SAC settings as job arguments; Phase 4 needs them too (budget.toml allow-lists arguments). Defaults must reproduce today's runs exactly.

**Files:**
- Modify: `mug_push/sac.py` (`mug_push_sac_cfg`), `mug_push/train.py` (`parse_args`, `train`)
- Test: `tests/test_mug_sac.py`, `tests/test_mug_train_cli.py`

**Arguments** (SAC only; ignored by PPO; the pair launcher passes them through to both children unchanged, which is fine because PPO ignores them):

| Argument | Type | Default (today's value) | Accepted |
| --- | --- | --- | --- |
| `--sac_network` | str | `pposize` | `pposize`: plain MLP (256, 128, 64), as today · `mlp`: plain MLP (256, 256, 256), RSL-RL's default · `residual`: RSL-RL's `ResidualMLP` with its defaults (FlashSAC's network) |
| `--sac_num_updates` | int | 8 | 1–64 |
| `--sac_batch_size` | int | 4096 | 256–65536 |
| `--sac_lr` | float | 3e-4 | 1e-5–1e-2; sets both actor and critic learning rates |

Out-of-range or unknown values exit 2 via `p.error` / argparse `choices`, like the other args. Parse with `unquote` like the other args (Viam may pass quoted values).

- [ ] **Step 1: Write the failing tests**

In `tests/test_mug_sac.py`:
1. `test_sac_cfg_defaults_unchanged`: `mug_push_sac_cfg()` with no arguments gives actor/critic `hidden_dims == (256, 128, 64)`, no `network_cfg` key, `num_updates == 8`, `batch_size == 4096`, both learning rates `3e-4`.
2. `test_sac_cfg_networks`: `mug_push_sac_cfg(network="mlp")` gives `hidden_dims == (256, 256, 256)` for actor and critic; `network="residual"` gives `network_cfg == {"class_name": "ResidualMLP"}` on both actor and critic.
3. `test_sac_cfg_overrides`: `mug_push_sac_cfg(num_updates=16, batch_size=2048, lr=1e-3)` sets those values (both learning rates).
4. Parametrize the existing smoke test `test_sac_trains_two_iterations_and_exports_a_matching_onnx` over `network` in `("pposize", "residual")`, passing it to `mug_push_sac_cfg(network=...)`. The residual network must train and export an ONNX file that matches PyTorch to 1e-4, exactly as the plain one does. Its id gets a suffix; keep the rest of the test unchanged.

In `tests/test_mug_train_cli.py`:
5. `test_sac_args_defaults_and_values`: defaults are `pposize`, 8, 4096, 3e-4; `--sac_network='residual' --sac_num_updates=16 --sac_batch_size=2048 --sac_lr=1e-3` parse to those values.
6. Add cases to `test_invalid_combinations_exit_2`: `["--sac_network=big"]`, `["--sac_num_updates=0"]`, `["--sac_batch_size=100"]`, `["--sac_lr=0.1"]`.

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest -q tests/test_mug_sac.py tests/test_mug_train_cli.py`
Expected: the new tests fail (TypeError on `mug_push_sac_cfg(network=...)`, AttributeError on `a.sac_network`, and the new invalid cases don't exit 2).

- [ ] **Step 3: Implement**

`mug_push/sac.py`: `mug_push_sac_cfg(network: str = "pposize", num_updates: int = 8, batch_size: int = 4096, lr: float = 3e-4) -> dict`. Keep everything else in it unchanged. Networks:

```python
NETWORKS = {  # actor and critic both
    "pposize": {"hidden_dims": (256, 128, 64)},  # the PPO networks' size
    "mlp": {"hidden_dims": (256, 256, 256)},  # RSL-RL's MLPModel default
    "residual": {"network_cfg": {"class_name": "ResidualMLP"}},  # FlashSAC's network, RSL-RL defaults
}
```

Build each of the actor and critic dicts from the common keys (`class_name`, `activation`, `obs_normalization`, and the actor's `distribution_cfg`) plus `NETWORKS[network]`. Replace the `HIDDEN` constant with `NETWORKS` (update the module's comments to match). Raise `ValueError` for an unknown network name.

`mug_push/train.py`: the four arguments with the ranges above. In `train()`'s SAC branch, pass them to `mug_push_sac_cfg(network=a.sac_network, num_updates=a.sac_num_updates, batch_size=a.sac_batch_size, lr=a.sac_lr)`. Add them to the `run` dict written into config.json when the algo is SAC: `"sac": {"network": ..., "num_updates": ..., "batch_size": ..., "lr": ...}` (omit the key for PPO).

- [ ] **Step 4: Run the tests**

Run: `uv run pytest -q tests/test_mug*.py`
Expected: all pass (98 before this task; recount and report). Then one CPU CLI run: `uv run python -m mug_push.train --model_output_directory=<scratchpad>/sac-residual --dataset_file=x --algo=sac --sac_network=residual --num_envs=16 --max_iterations=2 --video_every_iters=0`, exit 0, and its config.json `run.sac` block shows `residual`.

- [ ] **Step 5: Commit**

```bash
git add mug_push/sac.py mug_push/train.py tests/test_mug_sac.py tests/test_mug_train_cli.py docs/superpowers/plans/2026-11-29-sac-vs-ppo-trainer.md
git commit -m "feat: SAC network, updates, batch size and learning rate as job arguments"
```

---

## Done when (Phase 1 gate)

- `uv run pytest -q tests/test_mug*.py` passes on the `sac-vs-ppo` branch.
- A 30-minute SAC job's success rate is above zero and rising, and its ONNX matches PyTorch to within 1e-4.
- One paired job's timings are in `PILOT_LOG.md`, and the task for Phases 3–4 is decided.
