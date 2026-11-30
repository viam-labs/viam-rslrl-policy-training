"""Viam custom training script for MugPush-SO101 (mjlab + RSL-RL PPO on MuJoCo Warp).

Viam runs `python3 -m model.training`; this sdist's model/training.py calls main() here.
Modes: train (default) and probe (2 iterations at 64 envs, writes probe.json with timings; always exits 0).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
import time
import traceback
from dataclasses import asdict
from pathlib import Path

from model.harness import VideoUploader, select_gl, device, unquote

logger = logging.getLogger("mug-push")
TAGS = ["mug-push"]
PACKAGING_MARGIN_S = 300  # s kept free after eval for the platform to collect and upload the package
UPLOAD_JOIN_TIMEOUT = 60.0  # s to wait for the uploader thread at the end of training


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="model.training", allow_abbrev=False)
    p.add_argument("--model_output_directory", type=lambda s: Path(unquote(s)), required=True)
    for name in ("dataset_file", "binary_data_file", "tabular_data_file", "sequences_file"):
        p.add_argument(f"--{name}", type=unquote, default=None, help="ignored (placeholder dataset)")
    p.add_argument("--mode", type=unquote, choices=("train", "probe"), default="train")
    p.add_argument("--max_iterations", type=lambda s: int(unquote(s)), default=None)
    p.add_argument("--num_envs", type=lambda s: int(unquote(s)), default=4096)
    p.add_argument("--seed", type=lambda s: int(unquote(s)), default=42)
    p.add_argument("--fail_fast_iters", type=lambda s: int(unquote(s)), default=500)
    p.add_argument("--run_name", type=unquote, default=None)
    p.add_argument("--gpus", type=lambda s: int(unquote(s)), default=0, help="GPUs to train on (0: all)")
    p.add_argument("--video_every_iters", type=lambda s: int(unquote(s)), default=250)
    p.add_argument("--video_length", type=lambda s: int(unquote(s)), default=200)
    p.add_argument("--upload_part_id", type=unquote, default=None, help="no video upload without it")
    p.add_argument("--upload_dataset_id", type=unquote, default=None)
    p.add_argument("--resume_from", type=unquote, default=None,
                   help="viam:<org>/<model>@<version>: continue a teacher package's checkpoint for max_iterations more")
    p.add_argument("--algo", type=unquote, choices=("ppo", "sac", "pair"), default="ppo",
                   help="pair: one PPO and one SAC run side by side, one GPU each (mug_push.pair)")
    p.add_argument("--time_limit_min", type=lambda s: float(unquote(s)), default=0,
                   help="stop and package the run after this many minutes of training (0: no limit)")
    p.add_argument("--job_limit_min", type=lambda s: float(unquote(s)), default=130,
                   help="the Viam job's time limit in minutes; eval stops in time to package (0: unknown)")
    p.add_argument("--sac_network", type=unquote, choices=("pposize", "mlp", "residual"), default="pposize",
                   help="SAC only. pposize: MLP (256,128,64); mlp: MLP (256,256,256); residual: RSL-RL's ResidualMLP")
    p.add_argument("--sac_num_updates", type=lambda s: int(unquote(s)), default=8, help="SAC only: 1-64")
    p.add_argument("--sac_batch_size", type=lambda s: int(unquote(s)), default=4096, help="SAC only: 256-65536")
    p.add_argument("--sac_lr", type=lambda s: float(unquote(s)), default=3e-4,
                   help="SAC only: actor and critic learning rate, 1e-5-1e-2")
    a = p.parse_args(argv)
    a.job_start = time.time()  # the job's clock starts here, before imports, env build and training
    if a.job_limit_min < 0:
        p.error("--job_limit_min must be >= 0")
    if a.algo == "pair" and a.mode != "train":
        p.error("--algo=pair trains; probe each algorithm on its own")
    if a.algo != "ppo" and a.resume_from:
        p.error("--resume_from is PPO only (it loads a PPO teacher checkpoint)")
    if a.algo != "pair" and (a.algo == "sac" or a.time_limit_min) and a.gpus > 1:  # pair drops --gpus
        p.error("SAC and --time_limit_min run on one GPU: pass --gpus=1")
    if not 1 <= a.sac_num_updates <= 64:
        p.error("--sac_num_updates must be 1-64")
    if not 256 <= a.sac_batch_size <= 65536:
        p.error("--sac_batch_size must be 256-65536")
    if not 1e-5 <= a.sac_lr <= 1e-2:
        p.error("--sac_lr must be 1e-5-1e-2")
    a.run_name = a.run_name or time.strftime("mug-push-%Y%m%d-%H%M%S")
    return a


def write_package(out: Path, log_dir: Path, p, run_name: str, run: dict) -> None:
    from mug_push.rig import RIG_JSON
    from mug_push.robot import JOINT_MAP_JSON
    from mug_push.task.env_cfg import JOINTS

    best = log_dir / "best.json"
    if best.exists():
        ckpt, onnx_path, picked = log_dir / "best.pt", log_dir / "best.onnx", json.loads(best.read_text())
    else:
        ckpt = max(log_dir.glob("model_*.pt"), key=lambda f: int(f.stem.split("_")[1]))
        onnx_path, picked = log_dir / f"{log_dir.name}.onnx", {"iteration": int(ckpt.stem.split("_")[1])}
    shutil.copy(onnx_path, out / "policy.onnx")
    shutil.copy(ckpt, out / "checkpoint.pt")
    config = {
        "task": "MugPush-SO101",
        "run_name": run_name,
        "joints": list(JOINTS),
        "params": asdict(p),
        "rig": json.loads(RIG_JSON.read_text()),
        "joint_map": json.loads(JOINT_MAP_JSON.read_text()),
        "checkpoint": picked,
        "run": run,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (out / "model_metrics.json").write_text(json.dumps(build_metrics(log_dir), indent=2) + "\n")


# Copied from model/package.py, which imports rl_insert at module level and so can't ship in this sdist.
METRIC_TAGS = {
    "success_rate": "Episode_Termination/success",
    "tipped_rate": "Episode_Termination/tipped",
    "out_of_workspace_rate": "Episode_Termination/out_of_workspace",
    "timeout_rate": "Episode_Termination/time_out",
    "mean_reward": "Training/mean_reward",
    "mean_episode_length": "Training/mean_episode_length",
    "steps_per_s": "Performance/steps_per_second",
    "curriculum_difficulty": "Curriculum/difficulty",
}
MAX_METRIC_POINTS = 100


def build_metrics(event_dir: Path) -> dict[str, list[float]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(str(event_dir), size_guidance={"scalars": 0})
    ea.Reload()
    have = set(ea.Tags()["scalars"])
    tags = {**METRIC_TAGS, **{"reward/" + t.split("/", 1)[1]: t for t in sorted(have) if t.startswith("Episode_Reward/")}}
    series = {tag: {e.step: e.value for e in ea.Scalars(tag)} for tag in tags.values() if tag in have}
    ends = [v for tag, v in series.items() if tag.startswith("Episode_Termination/")]
    total = {step: sum(e.get(step, 0.0) for e in ends) for step in set().union(*ends)}
    metrics = {}
    for name, tag in tags.items():
        if tag in series:
            points = sorted(series[tag].items())
            if tag.startswith("Episode_Termination/"):  # count -> rate; skip iterations where none ended
                values = [v / total[step] for step, v in points if total[step] > 0]
            else:
                values = [v for _, v in points]
            stride = max(1, -(-len(values) // MAX_METRIC_POINTS))
            kept = values[::stride]
            if (len(values) - 1) % stride:
                kept.append(values[-1])
            metrics[name] = kept
    return metrics


RESUME_RUN, RESUME_CKPT = "resumed", "checkpoint.pt"


def prepare_resume(ref: str, log_root: Path, download=None) -> tuple[str, str]:
    """Put a registry teacher package's checkpoint.pt where mjlab's resume looks (<log_root>/<run>/<checkpoint>);
    returns (run, checkpoint) for agent.load_run / load_checkpoint."""
    if download is None:
        from model.viam_package import download_package as download
    pkg = download(ref, Path(tempfile.mkdtemp(prefix="mug-push-resume-")))
    ckpt = next(pkg.rglob(RESUME_CKPT), None)
    if ckpt is None:
        raise SystemExit(f"{ref} has no {RESUME_CKPT}: resume needs a mug-push-train package")
    (log_root / RESUME_RUN).mkdir(parents=True, exist_ok=True)
    shutil.copy(ckpt, log_root / RESUME_RUN / RESUME_CKPT)
    logger.info("resuming from %s", ref)
    return RESUME_RUN, RESUME_CKPT


def _gpus_to_use(requested: int, available: int, algo: str, time_limit_min: float) -> int:
    """SAC and timed runs are single-GPU: a default --gpus (0, all) on a multi-GPU host uses one."""
    gpus = min(requested or available, available)
    return min(gpus, 1) if algo == "sac" or time_limit_min else gpus


def train(a: argparse.Namespace, probe: bool = False) -> dict:
    from mjlab.scripts.train import TrainConfig, run_train

    from mug_push.task import TASK_ID, TaskParams, mug_push_env_cfg, mug_push_ppo_cfg
    from mug_push.task.runner import MugPushRunner

    out = a.model_output_directory
    log_dir = Path(tempfile.mkdtemp(prefix="mug-push-")) / "logs" / a.run_name
    # the curriculum's difficulty isn't in the checkpoint: a resumed run continues the full task (it can still ease)
    p = TaskParams(difficulty_init=1.0) if a.resume_from and not probe else TaskParams()
    env_cfg = mug_push_env_cfg(p)
    env_cfg.scene.num_envs = 64 if probe else a.num_envs
    agent = mug_push_ppo_cfg()
    agent.seed, agent.run_name = a.seed, a.run_name
    agent.max_iterations = 2 if probe else (a.max_iterations or agent.max_iterations)
    if a.resume_from and not probe:  # rsl_rl continues the checkpoint's iteration count for max_iterations more
        agent.resume = True
        agent.load_run, agent.load_checkpoint = (f"^{x}$" for x in prepare_resume(a.resume_from, log_dir.parent))
    MugPushRunner.fail_fast_iters = 0 if probe else a.fail_fast_iters
    MugPushRunner.time_limit_s = 0 if probe else a.time_limit_min * 60
    import torch

    count = torch.cuda.device_count() if device().startswith("cuda") else 0
    gpus = _gpus_to_use(a.gpus, count, a.algo, a.time_limit_min)
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, range(gpus)))
    logger.info("GPUs on this host: %d, training on %d (%d envs each)", count, max(gpus, 1), env_cfg.scene.num_envs)
    video = not probe and a.algo == "ppo" and a.gl["backend"] is not None and a.video_every_iters > 0
    cfg = TrainConfig(env=env_cfg, agent=agent, video=video, video_length=a.video_length,
                      # VideoRecorder counts env.step() calls; one PPO iteration is num_steps_per_env of them
                      video_interval=max(1, a.video_every_iters) * agent.num_steps_per_env,
                      log_root=str(log_dir.parent), gpu_ids=None)
    uploader = VideoUploader(log_dir / "videos" / "train", agent.num_steps_per_env, tags=TAGS, run_name=a.run_name,
                             upload_part_id=a.upload_part_id, upload_dataset_id=a.upload_dataset_id)
    if video:
        uploader.folder.mkdir(parents=True, exist_ok=True)
        uploader.start()
    t0 = time.time()
    stopped = False
    iterations, steps = agent.max_iterations, agent.num_steps_per_env
    try:
        if a.algo == "sac":
            from mug_push.sac import SAC_STEPS_PER_ENV, mug_push_sac_cfg, run_sac, sac_iterations

            sac = mug_push_sac_cfg(network=a.sac_network, num_updates=a.sac_num_updates,
                                   batch_size=a.sac_batch_size, lr=a.sac_lr)
            sac.update(run_name=a.run_name, max_iterations=sac_iterations(agent.max_iterations))
            MugPushRunner.fail_fast_iters = sac_iterations(MugPushRunner.fail_fast_iters)
            iterations, steps = sac["max_iterations"], SAC_STEPS_PER_ENV
            stopped = _stop_at_limit(lambda: run_sac(env_cfg, sac, log_dir, a.seed))
        elif gpus <= 1:
            stopped = _stop_at_limit(lambda: _run(TASK_ID, cfg, log_dir, MugPushRunner.fail_fast_iters, MugPushRunner.time_limit_s))
        else:  # as mjlab's train.py: one worker per GPU, rsl_rl averages gradients; rank 0 logs, saves, records
            import torchrunx

            os.environ.setdefault("TORCHRUNX_LOG_DIR", str(log_dir / "torchrunx"))
            torchrunx.Launcher(hostnames=["localhost"], workers_per_host=gpus, backend=None,
                               copy_env_vars=torchrunx.DEFAULT_ENV_VARS_FOR_COPY + ("MUJOCO*",),
                               ).run(_run, TASK_ID, cfg, log_dir, MugPushRunner.fail_fast_iters)
        train_s = round(time.time() - t0, 1)
        saved = [int(f.stem.split("_")[1]) for f in log_dir.glob("model_*.pt")]
        run = {"algo": a.algo, "seed": a.seed, "num_envs": env_cfg.scene.num_envs,
               "steps_per_iteration": steps, "max_iterations": iterations,
               "last_iteration": max(saved, default=None), "train_s": train_s,
               "train_start_unix": round(t0, 1),
               "time_limit_min": 0 if probe else a.time_limit_min,
               "stopped": "time_limit" if stopped else "max_iterations"}
        if a.algo == "sac":
            run["sac"] = {"network": a.sac_network, "num_updates": a.sac_num_updates,
                          "batch_size": a.sac_batch_size, "lr": a.sac_lr}
        write_package(out, log_dir, p, a.run_name, run)
        if not probe:
            _write_eval(out, log_dir, run, a.job_start, a.job_limit_min)
    finally:
        uploader.stop.set()
        if video:
            uploader.join(timeout=UPLOAD_JOIN_TIMEOUT)
            uploader.sweep(final=True)
        logger.info("videos: %s", uploader.done)
        shutil.copytree(log_dir.parent, out / "tmp" / "logs", dirs_exist_ok=True)
    return {"seconds": round(time.time() - t0, 1), "iterations": iterations,
            "num_envs": env_cfg.scene.num_envs}


def _write_eval(out: Path, log_dir: Path, run: dict, job_start: float, job_limit_min: float) -> None:
    """Judge the run after the training clock stopped (mug_push.eval). The package is already written;
    an eval error is recorded in eval.json, never raised."""
    import gc

    try:
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # training's env and replay buffer are gone; give eval the memory
        from mug_push import eval as E

        cap_s = E.EVAL_CAP_S
        if job_limit_min > 0:  # a job killed at its limit uploads nothing: stop the sweep in time to package
            cap_s = min(cap_s, job_start + job_limit_min * 60 - PACKAGING_MARGIN_S - time.time())
        cap_s = max(cap_s, 0.0)  # the final eval always runs; cap 0 skips and lists the whole sweep
        E.evaluate_run(out, log_dir, run, device(), cap_s=cap_s)
    except Exception:
        err = traceback.format_exc()[-4000:]
        logger.error("eval failed:\n%s", err)
        (out / "eval.json").write_text(json.dumps({"meta": {"error": err}}, indent=2) + "\n")


def _stop_at_limit(run) -> bool:
    """A run that hits --time_limit_min has saved its last checkpoint: package it like a finished run."""
    from mug_push.task.runner import TimeLimitReached

    try:
        run()
    except TimeLimitReached as e:
        logger.info("%s", e)
        return True
    return False


def _run(task_id: str, cfg, log_dir: Path, fail_fast_iters: int, time_limit_s: float = 0.0) -> None:
    """One training worker. Module-level so torchrunx can pickle it; a fresh worker process needs the
    task registered and the runner's class settings again."""
    from mjlab.scripts.train import run_train

    from mug_push.task.runner import MugPushRunner

    MugPushRunner.fail_fast_iters = fail_fast_iters
    MugPushRunner.time_limit_s = time_limit_s
    run_train(task_id, cfg, log_dir)


def warn_unmeasured() -> None:
    from mug_push.rig import RIG_JSON
    from mug_push.robot import JOINT_MAP_JSON

    for f in (RIG_JSON, JOINT_MAP_JSON):
        if not json.loads(f.read_text())["measured"]:
            logger.warning("%s is not measured: this run trains on estimates", f.name)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    a = parse_args(argv)
    a.model_output_directory.mkdir(parents=True, exist_ok=True)
    if a.algo == "pair":
        from mug_push.pair import run_pair

        raise SystemExit(run_pair(a, argv if argv is not None else sys.argv[1:]))
    a.gl = select_gl()
    if a.mode == "train":
        warn_unmeasured()
        train(a)
        return
    result: dict = {}
    try:
        result = train(a, probe=True)
    except Exception:
        result = {"error": traceback.format_exc()}
    (a.model_output_directory / "probe.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
