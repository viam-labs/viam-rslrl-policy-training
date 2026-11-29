"""G1: success rate of a trained MugPush-SO101 checkpoint over N randomized episodes (one per env).

uv run python scripts/mug_eval.py --checkpoint <dir>/checkpoint.pt --episodes 200 [--device cuda]
"""

from __future__ import annotations

import argparse
from dataclasses import asdict

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

from mug_push.task import mug_push_env_cfg, mug_push_ppo_cfg
from mug_push.task.runner import MugPushRunner


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    cfg = mug_push_env_cfg(play=True)
    cfg.scene.num_envs = a.episodes
    agent = mug_push_ppo_cfg()
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=a.device), clip_actions=agent.clip_actions)
    runner = MugPushRunner(env, asdict(agent), log_dir=None, device=a.device)  # as mjlab's play.py
    runner.load(a.checkpoint, load_cfg={"actor": True}, strict=True, map_location=a.device)
    policy = runner.get_inference_policy(device=a.device)
    obs = env.get_observations()
    done = torch.zeros(a.episodes, dtype=torch.bool, device=a.device)
    success = torch.zeros_like(done)
    by_term: dict[str, int] = {}
    tm = env.unwrapped.termination_manager
    while not done.all():
        with torch.inference_mode():
            obs, _, dones, _ = env.step(policy(obs))
        new = dones.bool() & ~done
        for name in tm.active_terms:
            hit = tm.get_term(name) & new
            by_term[name] = by_term.get(name, 0) + int(hit.sum())
        success |= tm.get_term("success") & new
        done |= new
    # ends counts every termination that fired on an episode's last step, so it can sum past N
    print(f"success {int(success.sum())}/{a.episodes} = {success.float().mean():.3f}; ends {by_term}")


if __name__ == "__main__":
    main()
