"""PPO config and runner for MugPush-SO101: ONNX on every save, best checkpoint by success-rate EMA."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import torch
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.rl.runner import MjlabOnPolicyRunner

from .env_cfg import JOINTS, PPO_GAMMA


def mug_push_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(hidden_dims=(256, 128, 64), obs_normalization=True,
                            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0,
                                              "std_type": "scalar"}),
        critic=RslRlModelCfg(hidden_dims=(256, 128, 64), obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(entropy_coef=0.005, learning_rate=3e-4, gamma=PPO_GAMMA),
        experiment_name="mug_push_so101",
        logger="tensorboard",
        num_steps_per_env=24,
        save_interval=50,
        max_iterations=3000,
    )


def success_rate(ep_extras: list[dict]) -> float | None:
    """Share of episode ends that were successes (copied from rl_insert.task.runner: importing that
    package registers the peg task and pulls its env config)."""
    sums: dict[str, float] = {}
    for d in ep_extras:
        for k, v in d.items():
            if k.startswith("Episode_Termination/"):
                sums[k] = sums.get(k, 0.0) + float(torch.as_tensor(v, dtype=torch.float32).sum())
    total = sum(sums.values())
    return sums.get("Episode_Termination/success", 0.0) / total if total > 0 else None


class TimeLimitReached(Exception):
    """Training stopped at its wall-clock limit (--time_limit_min). The run is complete, not failed."""


class MugPushRunner(MjlabOnPolicyRunner):
    export_onnx_on_save = True
    fail_fast_iters = 500
    ema_alpha = 0.05
    time_limit_s = 0.0  # set from mug_push.train's --time_limit_min (0: none); single-GPU runs only
    best = 0.0  # success-rate EMA to beat: best.pt only once some episode has succeeded

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._t0 = time.monotonic()
        self.ema: float | None = None
        self.ever_succeeded = False
        log = self.logger.log

        def watched_log(**kw) -> None:
            rate = success_rate(self.logger.ep_extras)
            if rate is not None:
                self.ever_succeeded |= rate > 0
            if self.env.unwrapped.push_state.difficulty < 1.0:  # best.pt only counts the full task
                self.ema = None
            elif rate is not None:
                self.ema = rate if self.ema is None else self.ema + self.ema_alpha * (rate - self.ema)
            self._fail_fast(kw["it"])
            log(**kw)
            self._check_time(kw["it"])

        self.logger.log = watched_log

    def learn(self, *args, **kwargs) -> None:
        try:
            super().learn(*args, **kwargs)
        finally:
            writer = getattr(self.logger, "writer", None)
            if writer is not None and hasattr(writer, "flush"):
                writer.flush()

    def _check_time(self, it: int) -> None:
        """Past the limit: save this iteration's checkpoint (and ONNX) and stop.
        ponytail: each rank reads its own clock, so a multi-GPU run could stop on one rank and hang the other;
        train.py refuses the limit with more than one GPU."""
        if self.time_limit_s and time.monotonic() - self._t0 >= self.time_limit_s:
            self.save(os.path.join(self.logger.log_dir, f"model_{it}.pt"))
            raise TimeLimitReached(f"wall-clock limit reached at iteration {it}")

    def _fail_fast(self, it: int) -> None:
        """Stop a run that hasn't succeeded once by fail_fast_iters. Every rank decides together: only rank 0
        collects episode stats, so alone rank 1 would never see a success, raise, and leave rank 0 hung in the
        next all-reduce (v7's 1000-iteration run). One MAX all-reduce, at the check iteration only, on all ranks."""
        if not self.fail_fast_iters or it != self.fail_fast_iters:
            return
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            flag = torch.tensor(float(self.ever_succeeded), device=getattr(self, "device", "cpu"))
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            self.ever_succeeded = bool(flag.item())
        if not self.ever_succeeded:
            raise RuntimeError(f"fail fast: no successful episode in {it} iterations")

    def save(self, path: str, infos=None) -> None:
        _, _, onnx_path = self._get_export_paths(path)
        onnx_path.unlink(missing_ok=True)
        super().save(path, infos)
        if self.ema is None or self.ema <= self.best or not onnx_path.exists():
            return
        self.best = self.ema
        ckpt = Path(path)
        shutil.copy(ckpt, ckpt.parent / "best.pt")
        shutil.copy(onnx_path, ckpt.parent / "best.onnx")
        info = {"iteration": self.current_learning_iteration, "success_rate_ema": round(self.ema, 4)}
        (ckpt.parent / "best.json").write_text(json.dumps(info) + "\n")

    def get_export_metadata(self, run_name: str) -> dict[str, list | str | float]:
        env = self.env.unwrapped
        obs = env.observation_manager
        act = env.action_manager.get_term("joint_delta")
        return {
            "run_path": run_name,
            "action_type": "relative_joint_position",
            "action_scale": act.cfg.scale,
            "policy_dt": env.step_dt,
            "joint_names": list(JOINTS),
            # the actor's joint_pos obs is relative to these
            "default_joint_pos": env.scene["robot"].data.default_joint_pos[0, act._target_ids].tolist(),
            "observation_names": obs.active_terms["actor"],
            "observation_dims": [d[-1] for d in obs.group_obs_term_dim["actor"]],
        }
