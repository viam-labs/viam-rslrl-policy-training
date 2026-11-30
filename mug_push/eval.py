"""Judge a mug-push run: noise-free evals at fixed difficulties, an ONNX parity check, eval.json.

In a training job, mug_push.train calls evaluate_run() after the training clock stops. On an exported
package (Viam drops tmp/, so only the packaged checkpoint is there): uv run python -m mug_push.eval <dir>
"""

from __future__ import annotations

import copy
import gc
import json
import time
from dataclasses import asdict
from pathlib import Path

EVAL_SEED = 10000  # eval starts come from here; training seeds are small integers


def agent_cfg_for(run: dict, num_envs: int) -> dict:
    """The agent config the run trained with, from its config.json run record."""
    from mug_push.task.runner import mug_push_ppo_cfg

    assert run["algo"] in ("ppo", "sac"), f"unknown algo {run['algo']!r} in the run record"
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
    against the policy on observations recorded during this eval (result["onnx_parity"]).
    Side effect: building the env reseeds the global torch, numpy, random and warp RNGs."""
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper

    from mug_push.task import TaskParams, mug_push_env_cfg
    from mug_push.task.runner import MugPushRunner

    cfg = mug_push_env_cfg(params or TaskParams(), play=True, play_difficulty=difficulty)
    cfg.scene.num_envs, cfg.seed = episodes, seed
    agent = agent_cfg_for(run, episodes)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=device), clip_actions=agent.get("clip_actions"))
    runner = policy = tm = obs = None  # so the finally can drop them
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
        # close() frees only the renderer: release the sim buffers now, a job runs ~21 evals at 1,024 envs
        runner = policy = tm = obs = env = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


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
        want = copy.deepcopy(policy).cpu()(TensorDict({"actor": x}, batch_size=[len(x)])).numpy()
    diff = float(np.abs(got - want).max())
    return {"max_abs_diff": diff, "rows": len(x), "pass": diff <= tol}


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
    """Saved iterations nearest at or below 25/50/75/100% of the run (measured from its first saved
    checkpoint, so a resumed run counts only its own iterations), without duplicates."""
    saved = sorted(int(f.stem.split("_")[1]) for f in Path(log_dir).glob("model_*.pt"))
    if not saved:
        return []
    first = saved[0]
    picks: list[int] = []
    for frac in (0.25, 0.5, 0.75, 1.0):
        below = [s for s in saved if s <= first + frac * (last_iteration - first)]
        if below and below[-1] not in picks:
            picks.append(below[-1])
    return picks


DIFFICULTIES = (0.25, 0.5, 0.75, 1.0)
EVAL_CAP_S = 900.0  # s of sweep evals at most
TIME_TO = 0.8  # "time to 80%": first sweep checkpoint at or above this success at full difficulty


def evaluate_run(out: Path, log_dir: Path, run: dict, device: str, *, episodes_final: int = 1024,
                 episodes_sweep: int = 512, eval_seed: int = EVAL_SEED, cap_s: float = EVAL_CAP_S,
                 params=None) -> dict:
    """The final eval (packaged checkpoint, difficulty 1.0) and the ONNX parity check first, then the sweep
    (up to 4 checkpoints x the 4 difficulties + each checkpoint's training difficulty) until `cap_s`.
    The cap is checked before each eval, so one long eval can run past it.
    Writes <out>/eval.json and returns it."""
    t0 = time.monotonic()
    meta = {"eval_seed": eval_seed, "episodes_final": episodes_final, "episodes_sweep": episodes_sweep,
            "device": device, "eval_s": None, "skipped": [], "error": None}
    final = evaluate(Path(out) / "checkpoint.pt", run, 1.0, episodes_final, eval_seed, device, params,
                     onnx=Path(out) / "policy.onnx")
    parity = final.pop("onnx_parity")
    meta["final_s"] = round(time.monotonic() - t0, 1)
    last = run["last_iteration"]
    if last is None:  # train.py saved no checkpoint: nothing to sweep
        meta["error"] = "no saved checkpoints: sweep skipped"
    curve = training_curve(log_dir) if last is not None else {}
    saved = [int(f.stem.split("_")[1]) for f in Path(log_dir).glob("model_*.pt")]
    first = min(saved, default=0)  # a resumed run continues the teacher's iteration count
    window = max(1, round(0.05 * (last - first + 1))) if last is not None else 1  # 5% of the run's env steps
    per_iteration = run["steps_per_iteration"] * run["num_envs"]
    start = run.get("train_start_unix")
    points = []  # (iteration, difficulty, base, training difficulty, checkpoint)
    for it in sweep_checkpoints(log_dir, last) if last is not None else []:
        train_success, train_difficulty = train_point(curve, it, window)
        ckpt = Path(log_dir) / f"model_{it}.pt"
        at = round(train_difficulty, 2) if train_difficulty is not None else None
        base = {"iteration": it, "env_steps": (it - first + 1) * per_iteration,
                "train_min": round((ckpt.stat().st_mtime - start) / 60, 2) if start is not None else None,
                "train_success": train_success, "train_difficulty": train_difficulty}
        points += [(it, d, base, at, ckpt) for d in [*DIFFICULTIES, *([at] if at is not None and at not in DIFFICULTIES else [])]]
    # full difficulty first (time to 80% needs it), then the curriculum check, then the rest
    # curriculum points by iteration, the rest lowest difficulty first
    def order(p):
        it, d, _, at, _ = p
        k = 0 if d == 1.0 else 1 if d == at else 2
        return (k, it, d) if k == 1 else (k, d, it)
    points.sort(key=order)
    sweep = []
    for it, d, base, at, ckpt in points:
        if time.monotonic() - t0 > cap_s:
            meta["skipped"].append({"iteration": it, "difficulty": d})
            continue
        t1 = time.monotonic()
        r = evaluate(ckpt, run, d, episodes_sweep, eval_seed, device, params)
        sweep.append({**base, "difficulty": d, "success": r["success"], "at_train_difficulty": d == at,
                      "eval_s": round(time.monotonic() - t1, 1)})
    sweep.sort(key=lambda p: (p["iteration"], p["difficulty"]))
    reached = [p for p in sweep if p["difficulty"] == 1.0 and p["success"] >= TIME_TO]
    # a skipped full-difficulty point decides the answer if nothing reached 80% or it is before the first that did
    meta["time_to_80_measured"] = not any(s["difficulty"] == 1.0 and (not reached or s["iteration"] < reached[0]["iteration"])
                                          for s in meta["skipped"])
    if not meta["time_to_80_measured"]:
        reached = []
    meta["eval_s"] = round(time.monotonic() - t0, 1)
    report = {"final": {"checkpoint": "checkpoint.pt", **final}, "sweep": sweep,
              "time_to_80": {k: reached[0][k] for k in ("iteration", "train_min", "env_steps")} if reached else None,
              "onnx_parity": parity, "meta": meta}
    (Path(out) / "eval.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv: list[str] | None = None) -> None:
    """Final eval + ONNX parity of every run (each dir holding config.json) under a package dir. Prints JSON."""
    import argparse
    import contextlib
    import sys
    import traceback

    from model.harness import device
    from mug_push.task import TaskParams

    p = argparse.ArgumentParser(prog="mug_push.eval")
    p.add_argument("package", type=Path)
    p.add_argument("--episodes", type=int, default=1024)
    p.add_argument("--seed", type=int, default=EVAL_SEED)
    p.add_argument("--device", default=device())
    p.add_argument("--episode_s", type=float, default=None, help="shorter episodes for quick checks")
    a = p.parse_args(argv)
    params = TaskParams(episode_s=a.episode_s) if a.episode_s else None
    results = {}
    for cfg in sorted(a.package.rglob("config.json")):
        if "tmp" in cfg.relative_to(a.package).parts:  # training's logs copy, not a package
            continue
        try:
            run = json.loads(cfg.read_text())["run"]
            with contextlib.redirect_stdout(sys.stderr):  # mjlab prints env tables; stdout carries only the JSON
                final = evaluate(cfg.parent / "checkpoint.pt", run, 1.0, a.episodes, a.seed, a.device, params,
                                 onnx=cfg.parent / "policy.onnx")
            results[str(cfg.parent)] = {"onnx_parity": final.pop("onnx_parity"), "final": final}
        except Exception:
            results[str(cfg.parent)] = {"error": traceback.format_exc().strip().splitlines()[-1]}
    print(json.dumps(results, indent=2))
    if not results:
        print(f"no config.json found under {a.package}", file=sys.stderr)
    if not results or any("error" in r or not r["onnx_parity"]["pass"] for r in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
