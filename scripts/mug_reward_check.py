"""Reward sanity check without training: drive scripted motions through MugPush-SO101 and total each reward term.

A reward is wrong if hovering by the mug pays as much as pushing it to the square (v1's failure), or if
knocking the mug over pays as much as a clean push. Runs in about a minute on a laptop CPU:

uv run python scripts/mug_reward_check.py [--envs 8] [--seed 0] [--weight push_coarse=0 --weight reach=0.2]

Motions (the fixed jaw's tip follows a Cartesian target through damped-least-squares IK, one policy step
at a time, sent as the same joint-delta actions the policy sends):
  idle   no action
  hover  tip held just above the mug's rim
  push   tip goes behind the mug, lowers, and pushes its outside wall along the line to the target at about 6 cm/s
  hook   tip goes down into the mug 4 cm off the table and pushes its inside wall the same way (the course's grasp)
  fling  the same hook at about 0.4 m/s (v6's teacher flung the mug; its student could not follow)
  knock  tip hits the mug near the rim at full speed
Exits 1 if hook's discounted return (what PPO optimizes, gamma 0.99) does not beat hover and idle by 1.5x,
or does not beat the outside push or the fling, or if knock is not below hook. The scripted push is imperfect (it succeeds in about half the envs), so
treat totals as a comparison, not a ceiling.
"""

from __future__ import annotations

import argparse
import sys

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv

from mug_push.robot import ARM_JOINTS, TIP_SITE, load_so101
from mug_push.task import TaskParams, mug_push_env_cfg
from mug_push.task import mdp
from mug_push.task.env_cfg import PPO_GAMMA

MUG_R = 0.041  # outer radius (rig.json mug diameter 0.082)


class TipIK:
    """Standalone model of the arm (same spec and base offset as the env) for the tip's Jacobian."""

    def __init__(self, env: ManagerBasedRlEnv):
        self.m = load_so101().compile()
        self.d = mujoco.MjData(self.m)
        self.site = self.m.site(TIP_SITE).id
        self.qadr = np.array([self.m.joint(j).qposadr[0] for j in ARM_JOINTS])
        self.dadr = np.array([self.m.joint(j).dofadr[0] for j in ARM_JOINTS])
        robot = env.scene["robot"]
        self.env_ids = [list(robot.joint_names).index(j) for j in ARM_JOINTS]
        names = list(env.action_manager.get_term("joint_delta")._target_names)  # action order
        self.act_ids = [names.index(j) for j in ARM_JOINTS]
        self.n_act = env.action_manager.total_action_dim
        self.scale = env.action_manager.get_term("joint_delta").cfg.scale

    def action(self, q: np.ndarray, target: np.ndarray, max_step: float) -> np.ndarray:
        """One policy step's action moving the tip toward target (base frame) by at most max_step metres."""
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        dx = target - self.d.site_xpos[self.site]
        n = np.linalg.norm(dx)
        if n > max_step:
            dx *= max_step / n
        jac = np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, self.d, jac, None, self.site)
        j = jac[:, self.dadr]
        dq = j.T @ np.linalg.solve(j @ j.T + 1e-4 * np.eye(3), dx)
        a = np.zeros(self.n_act)
        a[self.act_ids] = np.clip(dq / self.scale, -1, 1)
        return a


def tip_target(name: str, t: int, tip: np.ndarray, mug: np.ndarray, goal: np.ndarray, p: dict) -> tuple[np.ndarray, float]:
    """Cartesian tip target (base frame) and the step size limit for one env at policy step t."""
    to_goal = goal - mug[:2]
    dist = np.linalg.norm(to_goal)
    u = to_goal / max(dist, 1e-6)
    rim = p["mug_height"]
    if name == "hover":
        return np.array([mug[0], mug[1], rim + 0.02]), 0.01
    if name == "knock":  # come in behind the mug just under the rim, then drive forward and up through it
        behind = mug[:2] - u * (MUG_R + 0.02)
        if t < 40:
            return np.array([behind[0], behind[1], rim + 0.04]), 0.01
        if t < 60:
            return np.array([behind[0], behind[1], rim - 0.01]), 0.01
        return np.array([*(mug[:2] + u * 0.10), rim + 0.03]), 0.02
    if name in ("hook", "fling"):  # above the mug, down its axis to 4 cm, then drive the inside wall toward the target
        if t < 40:
            return np.array([mug[0], mug[1], rim + 0.04]), 0.01
        if t < 60:
            return np.array([mug[0], mug[1], 0.04]), 0.01
        if dist < 0.005:
            return np.array([mug[0], mug[1], 0.04]), 0.003
        push = mug[:2] + u * 0.03
        return np.array([push[0], push[1], 0.04]), 0.02 if name == "fling" else 0.003
    # push: high above the pre-push point, lower, then push through the mug's centre until it is on target
    behind = mug[:2] - u * (MUG_R + 0.02)
    if t < 40:
        return np.array([behind[0], behind[1], rim + 0.04]), 0.01
    if t < 60:
        return np.array([behind[0], behind[1], 0.04]), 0.01
    if dist < 0.005:
        return np.array([*(mug[:2] - u * (MUG_R + 0.01)), 0.04]), 0.003  # back off and let it sit
    push = mug[:2] - u * (MUG_R - 0.01)  # a centimetre inside the mug's wall: contact pushes it
    return np.array([push[0], push[1], 0.04]), 0.003


def run(env: ManagerBasedRlEnv, ik: TipIK, name: str, seed: int) -> dict:
    torch.manual_seed(seed)
    env.reset()
    s, rm = mdp.state(env), env.reward_manager
    n, steps = env.num_envs, int(env.max_episode_length)
    origin = env.scene.env_origins.cpu().numpy()
    totals = {t: np.zeros(n) for t in rm.active_terms}
    live = np.ones(n, dtype=bool)
    disc, g = np.zeros(n), 1.0  # discounted return from step 0: what PPO's value estimates
    ends = {t: 0 for t in env.termination_manager.active_terms}
    robot = env.scene["robot"]
    for t in range(steps):
        acts = np.zeros((n, ik.n_act))
        if name != "idle":
            q = robot.data.joint_pos[:, ik.env_ids].cpu().numpy()
            tip = mdp.tip_pos(env).cpu().numpy() - origin
            mug = mdp.mug_pos(env).cpu().numpy() - origin
            goal = s.target_xy.cpu().numpy()
            for i in range(n):
                target, step = tip_target(name, t, tip[i], mug[i], goal[i], s.p)
                acts[i] = ik.action(q[i], target, step)
        _, _, terminated, truncated, _ = env.step(torch.as_tensor(acts, dtype=torch.float32, device=env.device))
        dones = terminated | truncated
        step_total = np.zeros(n)
        for k, term in enumerate(rm.active_terms):
            r = np.where(live, rm._step_reward[:, k].cpu().numpy() * env.step_dt, 0.0)
            totals[term] += r
            step_total += r
        disc += g * step_total
        g *= PPO_GAMMA
        d = dones.cpu().numpy().astype(bool) & live
        for term in ends:
            ends[term] += int((env.termination_manager.get_term(term).cpu().numpy() & d).sum())
        live &= ~d
        if not live.any():
            break
    return {"terms": {k: float(v.mean()) for k, v in totals.items()},
            "total": float(sum(v.mean() for v in totals.values())), "discounted": float(disc.mean()), "ends": ends}


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--envs", type=int, default=8)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--weight", action="append", default=[], help="term=weight: try a reward weight without editing")
    args = a.parse_args()
    cfg = mug_push_env_cfg(TaskParams(), play=True)
    for kv in args.weight:
        term, w = kv.split("=")
        cfg.rewards[term].weight = float(w)
    cfg.scene.num_envs = args.envs
    env = ManagerBasedRlEnv(cfg, device="cpu")
    ik = TipIK(env)
    res = {m: run(env, ik, m, args.seed) for m in ("idle", "hover", "push", "hook", "fling", "knock")}
    terms = list(res["idle"]["terms"])
    print(f"{'term':<18}" + "".join(f"{m:>10}" for m in res))
    for term in terms:
        print(f"{term:<18}" + "".join(f"{r['terms'][term]:>10.2f}" for r in res.values()))
    print(f"{'TOTAL':<18}" + "".join(f"{r['total']:>10.2f}" for r in res.values()))
    print(f"{'discounted':<18}" + "".join(f"{r['discounted']:>10.2f}" for r in res.values()))
    for m, r in res.items():
        print(f"{m:<6} ends: {r['ends']}")
    tot = {m: r["discounted"] for m, r in res.items()}
    problems = []
    if tot["hook"] < 1.5 * max(tot["hover"], tot["idle"], 1e-6):
        problems.append("hook's discounted return does not clearly beat hover/idle: little reason to push")
    if tot["hook"] <= tot["push"]:
        problems.append("pushing the outside wall pays as much as hooking: the teacher won't match the demos")
    if tot["fling"] >= tot["hook"]:
        problems.append("flinging the mug pays as much as a steady hooked push")
    if tot["knock"] >= tot["hook"]:
        problems.append("knocking the mug over pays as much as pushing it")
    if res["hook"]["ends"].get("success", 0) == 0:
        problems.append("the scripted hook never succeeded: fix the script before trusting the comparison")
    for msg in problems:
        print("FAIL:", msg)
    env.close()
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
