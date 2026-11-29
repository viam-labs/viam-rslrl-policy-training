"""MDP terms for MugPush-SO101.

Frames: each env's robot base sits at its env origin (mjlab's grid); every position here is taken
relative to env_origins, so terms read in the robot base frame.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.event_manager import EventTermCfg
from mjlab.utils.lab_api.math import matrix_from_quat

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def _uniform(n: int, lo: float, hi: float, device) -> torch.Tensor:
    return torch.rand(n, device=device) * (hi - lo) + lo


class PushState:
    """Per-env episode state: target square, success hold counter. Owned by ResetMugTask (env.push_state)."""

    def __init__(self, env: ManagerBasedRlEnv, p: dict):
        self.p = p
        n, dev = env.num_envs, env.device
        self.target_xy = torch.zeros(n, 2, device=dev)  # robot base frame
        self.instruction = torch.zeros(n, dtype=torch.long, device=dev)  # 0 blue, 1 pink
        self.hold = torch.zeros(n, dtype=torch.long, device=dev)  # consecutive steps on target
        self.hold_step = -1  # env.common_step_counter the hold was last updated at
        self.prev_dist = torch.zeros(n, device=dev)  # mug-to-target distance at the last progress update
        self.anchor_xy = torch.zeros(n, 2, device=dev)  # mug position when the current hold began (stillness)
        self.speed_xy = torch.zeros(n, 2, device=dev)  # mug position at the last overspeed update
        self.vel_q: torch.Tensor | None = None  # joint positions at the last joint_vel_step update
        self.vel: torch.Tensor | None = None  # its output
        self.vel_step = -1
        self.difficulty = p["difficulty_init"]  # 0..1: start distance, square size, hold time (widen_on_success)
        self.succ = torch.zeros((), device=dev)  # successes among resets in the current curriculum window
        self.done = 0
        self.rate = 0.0
        robot = env.scene["robot"]
        self.tip_gid = int(robot.indexing.site_ids[robot.find_sites(p["tip_site"])[0][0]])


def state(env: ManagerBasedRlEnv) -> PushState:
    return env.push_state  # ty: ignore[unresolved-attribute]


def mug_pos(env: ManagerBasedRlEnv) -> torch.Tensor:
    return env.scene["mug"].data.root_link_pose_w[:, :3]


def mug_rot(env: ManagerBasedRlEnv) -> torch.Tensor:
    return matrix_from_quat(env.scene["mug"].data.root_link_pose_w[:, 3:7])


def mug_xy_local(env: ManagerBasedRlEnv) -> torch.Tensor:
    return mug_pos(env)[:, :2] - env.scene.env_origins[:, :2]


def tip_pos(env: ManagerBasedRlEnv) -> torch.Tensor:
    return env.sim.data.site_xpos[:, state(env).tip_gid]


# Reset.


class ResetMugTask:
    """Pick the instruction, jitter its square's center, place the mug in the start region at any yaw."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
        env.push_state = PushState(env, cfg.params["p"])  # ty: ignore[unresolved-attribute]

    def __call__(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, p: dict) -> None:
        s = state(env)
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        n, dev = len(env_ids), env.device
        s.instruction[env_ids] = torch.randint(0, 2, (n,), device=dev)
        squares = torch.tensor([p["blue_xy"], p["pink_xy"]], device=dev)
        j = p["square_jitter"]
        s.target_xy[env_ids] = squares[s.instruction[env_ids]] + (torch.rand(n, 2, device=dev) * 2 - 1) * j
        s.hold[env_ids] = 0
        x = _uniform(n, *p["start_x"], dev)
        y = _uniform(n, *p["start_y"], dev)
        # Curriculum: pull the start toward the target, from `easy_start` short of it (difficulty 0) to the
        # full start region (1), along the line between them.
        v = torch.stack([x, y], -1) - s.target_xy[env_ids]
        d = v.norm(dim=-1, keepdim=True)
        e = p["easy_start"]
        x, y = (s.target_xy[env_ids] + v * torch.where(d > e, (e + s.difficulty * (d - e)) / d, 1.0)).unbind(-1)
        yaw = _uniform(n, -torch.pi, torch.pi, dev)
        origin = env.scene.env_origins[env_ids]
        pos = torch.stack([x, y, torch.full_like(x, 0.0005)], dim=-1) + origin
        quat = torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], -1)
        env.scene["mug"].write_root_state_to_sim(torch.cat([pos, quat, torch.zeros(n, 6, device=dev)], -1),
                                                 env_ids=env_ids)
        s.prev_dist[env_ids] = (torch.stack([x, y], -1) - s.target_xy[env_ids]).norm(dim=-1)
        s.anchor_xy[env_ids] = s.speed_xy[env_ids] = torch.stack([x, y], -1)
        if s.vel_q is not None:  # a fresh episode has no previous step: joint_vel_step reads 0
            s.vel_q[env_ids] = env.scene["robot"].data.joint_pos[env_ids][:, s.vel_ids]
            s.vel[env_ids] = 0.0


# Observations (actor).


def mug_pos_obs(env: ManagerBasedRlEnv) -> torch.Tensor:
    return mug_pos(env) - env.scene.env_origins


def mug_yaw_obs(env: ManagerBasedRlEnv) -> torch.Tensor:
    """cos and sin of the mug's yaw (its x axis in the table plane): continuous, and the handle is +y."""
    x = mug_rot(env)[:, :, 0]
    return torch.nn.functional.normalize(x[:, :2], dim=-1)


def joint_vel_step(env: ManagerBasedRlEnv, asset_cfg) -> torch.Tensor:
    """(q - q_prev) / step_dt over the policy step: what the cell runner and the real arm (positions only) can
    compute. v7 saw the instantaneous velocity, near 0 once the servo settles inside the 50 ms step."""
    s, q = state(env), env.scene["robot"].data.joint_pos[:, asset_cfg.joint_ids]
    if s.vel_q is None:
        s.vel_ids, s.vel_q, s.vel, s.vel_step = asset_cfg.joint_ids, q.clone(), torch.zeros_like(q), env.common_step_counter
    if s.vel_step != env.common_step_counter:  # once per env step, however many groups read it
        s.vel = (q - s.vel_q) / env.step_dt
        s.vel_q, s.vel_step = q.clone(), env.common_step_counter
    return s.vel


def target_xy_obs(env: ManagerBasedRlEnv) -> torch.Tensor:
    return state(env).target_xy


# Observations (critic only).


def mug_lin_vel(env: ManagerBasedRlEnv) -> torch.Tensor:
    return env.scene["mug"].data.root_link_lin_vel_w


def mug_friction(env: ManagerBasedRlEnv) -> torch.Tensor:
    ids = env.scene["mug"].indexing.geom_ids
    return env.sim.model.geom_friction[:, ids, 0].mean(dim=-1, keepdim=True)


def mug_mass(env: ManagerBasedRlEnv) -> torch.Tensor:
    ids = env.scene["mug"].indexing.body_ids
    return env.sim.model.body_mass[:, ids].sum(dim=-1, keepdim=True)


def gripper_mug_force(env: ManagerBasedRlEnv, sensor_name: str = "gripper_mug_contact") -> torch.Tensor:
    return env.scene[sensor_name].data.force[:, 0, :]


# Rewards.


def reach_rim(env: ManagerBasedRlEnv, std: float) -> torch.Tensor:
    """Fixed-jaw tip toward a point on the mug's axis, hook_depth below the rim (the course's hook grasp), tanh-shaped."""
    p = state(env).p
    inside = mug_pos(env) + mug_rot(env)[:, :, 2] * (p["mug_height"] - p["hook_depth"])
    return 1 - torch.tanh((tip_pos(env) - inside).norm(dim=-1) / std)


def mug_to_target(env: ManagerBasedRlEnv, std: float) -> torch.Tensor:
    return 1 - torch.tanh((mug_xy_local(env) - state(env).target_xy).norm(dim=-1) / std)


def tip_in_mug(env: ManagerBasedRlEnv) -> torch.Tensor:
    """1 while the fixed jaw's tip is inside the mug's opening (within the inner wall, below the rim): hooked."""
    p = state(env).p
    local = (mug_rot(env).transpose(1, 2) @ (tip_pos(env) - mug_pos(env)).unsqueeze(-1)).squeeze(-1)
    return ((local[:, :2].norm(dim=-1) < p["mug_inner_r"]) & (local[:, 2] < p["mug_height"])).float()


def mug_progress(env: ManagerBasedRlEnv, max_speed: float, hooked_only: bool = False) -> torch.Tensor:
    """Speed (m/s) the mug closed on its target since the last step: potential-based shaping, so it pays for
    any push in the right direction at any distance without changing the optimal policy. Clamped so a
    reset or a knock can't spike it."""
    s = state(env)
    d = (mug_xy_local(env) - s.target_xy).norm(dim=-1)
    v = ((s.prev_dist - d) / env.step_dt).clamp(-max_speed, max_speed)
    s.prev_dist = d
    return v * tip_in_mug(env) if hooked_only else v  # v6: only a hooked push pays (v5 pushed the outside wall)


def mug_overspeed(env: ManagerBasedRlEnv, max_speed: float) -> torch.Tensor:
    """m/s the mug slides faster than max_speed: v7's cost for flinging it (v6 hit ~0.34 m/s, which the
    student could not follow)."""
    s, xy = state(env), mug_xy_local(env)
    v = (xy - s.speed_xy).norm(dim=-1) / env.step_dt  # over the step, as progress: contact chatter averages out
    s.speed_xy = xy.clone()
    return (v - max_speed).clamp(min=0)


def mug_tilt(env: ManagerBasedRlEnv, max_tilt_deg: float) -> torch.Tensor:
    """(tilt / max_tilt)^2: a steady cost for leaning the mug, 1 at the tip-over threshold."""
    tilt = torch.acos(mug_rot(env)[:, 2, 2].clamp(-1, 1))
    return (tilt / torch.deg2rad(torch.tensor(max_tilt_deg))) ** 2


def _on_target(env: ManagerBasedRlEnv) -> torch.Tensor:
    s = state(env)
    half = s.p["square_size"] / 2 * (1 + 0.5 * (1 - s.difficulty))  # curriculum: 1.5x the square at difficulty 0
    return ((mug_xy_local(env) - s.target_xy).abs() <= half).all(dim=-1)


def success_held(env: ManagerBasedRlEnv, hold_s: float, still_m: float | None = None) -> torch.Tensor:
    """Mug center inside the target square for hold_s and, with still_m, never more than still_m from where it
    was when the hold began (G2's bar: < 1 mm per 0.3 s poll for 1 s). Updates the hold once per env step."""
    s = state(env)
    if s.hold_step != env.common_step_counter:
        s.hold_step = env.common_step_counter
        xy = mug_xy_local(env)
        ok = _on_target(env)
        if still_m is not None:
            ok &= (s.hold == 0) | ((xy - s.anchor_xy).norm(dim=-1) < still_m)
            s.anchor_xy = torch.where((ok & (s.hold > 0)).unsqueeze(-1), s.anchor_xy, xy)
        s.hold = torch.where(ok, s.hold + 1, torch.zeros_like(s.hold))
    return s.hold >= max(1, round(hold_s * (1 - 0.7 * (1 - s.difficulty)) / env.step_dt))  # curriculum: 0.3x at 0


def mug_tipped(env: ManagerBasedRlEnv, max_tilt_deg: float) -> torch.Tensor:
    return mug_rot(env)[:, 2, 2] < torch.cos(torch.deg2rad(torch.tensor(max_tilt_deg)))


def mug_out_of_workspace(env: ManagerBasedRlEnv) -> torch.Tensor:
    p, xy = state(env).p, mug_xy_local(env)
    out_x = (xy[:, 0] < p["workspace_x"][0]) | (xy[:, 0] > p["workspace_x"][1])
    out_y = (xy[:, 1] < p["workspace_y"][0]) | (xy[:, 1] > p["workspace_y"][1])
    return out_x | out_y | (mug_pos_obs(env)[:, 2] < -0.05)


# Curriculum (rl_insert's widen_on_success).


def widen_on_success(env: ManagerBasedRlEnv, env_ids, up: float, down: float, step: float) -> torch.Tensor:
    """Raise difficulty (0..1) by `step` when a window of num_envs resets succeeded more than `up`, lower it
    below `down`. Runs before the reset events, while the termination manager still holds why envs ended."""
    s = state(env)
    if isinstance(env_ids, torch.Tensor) and len(env_ids) > 0 and env.common_step_counter > 0:
        s.succ += env.termination_manager.get_term("success")[env_ids].float().sum()
        s.done += len(env_ids)
        if s.done >= env.num_envs:
            rate = s.rate = s.succ.item() / s.done
            if rate > up:
                s.difficulty = min(1.0, s.difficulty + step)
            elif rate < down:
                s.difficulty = max(s.p["difficulty_init"], s.difficulty - step)
            s.succ.zero_()
            s.done = 0
    return torch.tensor(s.difficulty, device=env.device)
