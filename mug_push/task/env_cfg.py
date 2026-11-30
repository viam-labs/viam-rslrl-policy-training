"""MugPush-SO101: the mjlab env config.

Entities: robot (SO-101, its MJCF position actuators kept via XmlActuatorCfg, joints in the real
follower's convention) and mug (free body). The table is the terrain plane at z = 0. The squares are
not in the physics: their centers are task state (mdp.PushState).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import mujoco
import numpy as np
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.viewer import ViewerConfig
from mjlab.envs.mdp import dr
from mjlab.envs.mdp import events as mj_events
from mjlab.envs.mdp import observations as mj_obs
from mjlab.envs.mdp import rewards as mj_rew
from mjlab.envs.mdp import terminations as mj_term
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from mug_push.mug import add_mug
from mug_push.rig import load_rig
from mug_push.robot import ARM_JOINTS, GRIPPER, TIP_SITE, load_so101

from . import mdp
from .actions import HeldJointDeltaActionCfg

JOINTS = (*ARM_JOINTS, GRIPPER)
PPO_GAMMA = 0.99


@dataclass(frozen=True)
class TaskParams:
    """Everything a run varies. Rig geometry comes from mug_push/assets/rig.json."""

    square_jitter: float = 0.02  # m, ± per axis
    action_scale: float = float(np.deg2rad(3.0))  # rad per unit action per policy step (60°/s at 20 Hz)
    hook_depth: float = 0.055  # m below the rim the reach reward aims at: 4 cm up, below the mug's CoM (v4's
    # 2 cm hooked the rim and dragged the mug over by its top)
    difficulty_init: float = 0.0  # curriculum start (play defaults to 1.0; eval sets it with play_difficulty)
    easy_start: float = 0.05  # m from the target center the mug starts at difficulty 0
    hold_s: float = 1.0
    still_m: float = 0.003  # success: the mug drifts less than this over the hold (G2: < 1 mm per 0.3 s poll)
    push_speed: float = 0.08  # m/s: progress pays up to this; overspeed costs above 0.1 (v6 flung at ~0.34)
    max_tilt_deg: float = 30.0
    mass_scale: tuple[float, float] = (0.6, 1.4)
    friction: tuple[float, float] = (0.2, 0.8)
    pd_gain_scale: tuple[float, float] = (0.8, 1.2)
    action_delay_steps: tuple[int, int] = (0, 2)
    encoder_bias_deg: float = 2.0
    start_joint_offset_deg: float = 3.0
    episode_s: float = 30.0
    timestep: float = 0.002
    decimation: int = 25  # 2 ms physics, 20 Hz policy (the course records at 20 Hz)


def _robot_spec() -> mujoco.MjSpec:
    return load_so101()


def _mug_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    add_mug(spec, spec.worldbody, load_rig().mug, free=True)  # without a freejoint mjlab makes it a fixed mocap body
    return spec


def mug_push_env_cfg(p: TaskParams = TaskParams(), play: bool = False, play_difficulty: float = 1.0) -> ManagerBasedRlEnvCfg:
    rig = load_rig()
    home = dict(zip(ARM_JOINTS, np.deg2rad(rig.home_deg).tolist()))
    pd = asdict(p) | {
        "blue_xy": rig.squares.blue_xy, "pink_xy": rig.squares.pink_xy, "square_size": rig.squares.size,
        "start_x": rig.start_x, "start_y": rig.start_y, "workspace_x": rig.workspace_x,
        "workspace_y": rig.workspace_y, "mug_height": rig.mug.height, "tip_site": TIP_SITE,
        "mug_inner_r": rig.mug.outer_diameter / 2 - rig.mug.wall,
    }
    if play:
        pd["difficulty_init"] = play_difficulty  # eval runs at a fixed difficulty (curriculum off)
    lag = (p.action_delay_steps[0] * p.decimation, p.action_delay_steps[1] * p.decimation)
    robot = EntityCfg(
        spec_fn=_robot_spec,
        init_state=EntityCfg.InitialStateCfg(joint_pos={**home, GRIPPER: 0.0}),
        articulation=EntityArticulationInfoCfg(
            actuators=(XmlActuatorCfg(target_names_expr=JOINTS, delay_min_lag=lag[0], delay_max_lag=lag[1],
                                      delay_hold_prob=1.0),),
        ),
    )
    scene = SceneCfg(
        num_envs=4,
        env_spacing=1.0,
        terrain=TerrainEntityCfg(terrain_type="plane"),
        entities={"robot": robot, "mug": EntityCfg(spec_fn=_mug_spec)},
        sensors=(
            ContactSensorCfg(
                name="gripper_mug_contact",
                primary=ContactMatch(mode="subtree", pattern="gripper", entity="robot"),
                secondary=ContactMatch(mode="body", pattern="mug", entity="mug"),
                fields=("found", "force"),
                reduce="netforce",
            ),
        ),
    )

    joints = SceneEntityCfg("robot", joint_names=JOINTS)
    actor = {
        "joint_pos": ObservationTermCfg(func=mj_obs.joint_pos_rel, params={"asset_cfg": joints, "biased": True},
                                        noise=Unoise(n_min=-0.002, n_max=0.002)),
        "joint_vel": ObservationTermCfg(func=mdp.joint_vel_step, params={"asset_cfg": joints},  # v8: as deployed
                                        noise=Unoise(n_min=-0.05, n_max=0.05)),
        "mug_pos": ObservationTermCfg(func=mdp.mug_pos_obs, noise=Unoise(n_min=-0.005, n_max=0.005)),
        "mug_yaw": ObservationTermCfg(func=mdp.mug_yaw_obs, noise=Unoise(n_min=-0.05, n_max=0.05)),
        "target_xy": ObservationTermCfg(func=mdp.target_xy_obs),
        "last_action": ObservationTermCfg(func=mj_obs.last_action),
    }
    critic = {
        **actor,
        "mug_lin_vel": ObservationTermCfg(func=mdp.mug_lin_vel),
        "mug_friction": ObservationTermCfg(func=mdp.mug_friction),
        "mug_mass": ObservationTermCfg(func=mdp.mug_mass),
        "gripper_mug_force": ObservationTermCfg(func=mdp.gripper_mug_force, scale=0.1),
    }

    # v2: v1 hovered by the mug (reach paid more than pushing, tipping cost more than a whole episode).
    # v5: push_coarse dropped (it paid idling ~38 per episode); progress carries the far-field push.
    # v6: v5 never hooked (reach ~1% of its max); reach weighs more and progress pays only while hooked.
    dense = {"reach": 2.0, "push_fine": 2.0}
    success_weight = 2 * sum(dense.values()) / (1 - PPO_GAMMA)  # same bound as rl_insert: beats hovering
    offset = float(np.deg2rad(p.start_joint_offset_deg))
    cfg = ManagerBasedRlEnvCfg(
        scene=scene,
        viewer=ViewerConfig(  # training clips follow the mug (ASSET_ROOT ignores lookat), low from the side:
            origin_type=ViewerConfig.OriginType.ASSET_BODY, entity_name="mug", body_name="mug",  # shows tips
            distance=0.45, elevation=-12.0, azimuth=90.0,
            max_extra_envs=0, width=640, height=480,
        ),
        observations={
            "actor": ObservationGroupCfg(actor, enable_corruption=not play),
            "critic": ObservationGroupCfg(critic, enable_corruption=False),
        },
        actions={
            "joint_delta": HeldJointDeltaActionCfg(
                entity_name="robot", actuator_names=JOINTS, scale=p.action_scale,
                clip={".*": (-p.action_scale, p.action_scale)},  # clip applies to the scaled delta
            ),
        },
        events={
            "reset_scene": EventTermCfg(func=mj_events.reset_scene_to_default, mode="reset"),
            "start_pose": EventTermCfg(
                func=mj_events.reset_joints_by_offset, mode="reset",
                params={"position_range": (-offset, offset), "velocity_range": (0.0, 0.0),
                        "asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINTS)},
            ),
            "reset_mug": EventTermCfg(func=mdp.ResetMugTask, mode="reset", params={"p": pd}),
            "pd_gains": EventTermCfg(
                func=dr.pd_gains, mode="reset",
                params={"asset_cfg": SceneEntityCfg("robot", actuator_ids=[0]),
                        "kp_range": p.pd_gain_scale, "kd_range": p.pd_gain_scale},
            ),
            "encoder_bias": EventTermCfg(
                func=dr.encoder_bias, mode="reset",
                params={"asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINTS),
                        "bias_range": (-np.deg2rad(p.encoder_bias_deg), np.deg2rad(p.encoder_bias_deg))},
            ),
            "mug_friction": EventTermCfg(
                func=dr.geom_friction, mode="reset",
                params={"asset_cfg": SceneEntityCfg("mug", geom_names=(".*",)), "ranges": p.friction,
                        "shared_random": True},
            ),
            "mug_mass": EventTermCfg(
                func=dr.pseudo_inertia, mode="reset",
                params={"asset_cfg": SceneEntityCfg("mug", body_names=("mug",)), "alpha_range": _alpha(p.mass_scale)},
            ),
        },
        rewards={
            "reach": RewardTermCfg(func=mdp.reach_rim, weight=dense["reach"], params={"std": 0.05}),
            "progress": RewardTermCfg(func=mdp.mug_progress, weight=50.0, params={"max_speed": p.push_speed, "hooked_only": True}),
            "overspeed": RewardTermCfg(func=mdp.mug_overspeed, weight=-success_weight / 4,
                                       params={"max_speed": p.push_speed + 0.02}),
            # v2 check tipped ~13% and a speed cap didn't help: cost the lean itself (-0.5/s at 15 deg)
            "tilt": RewardTermCfg(func=mdp.mug_tilt, weight=-2.0, params={"max_tilt_deg": p.max_tilt_deg}),
            "push_fine": RewardTermCfg(func=mdp.mug_to_target, weight=dense["push_fine"], params={"std": 0.02}),
            "success": RewardTermCfg(func=mdp.success_held, weight=success_weight,
                                     params={"hold_s": p.hold_s, "still_m": p.still_m}),
            "action_rate": RewardTermCfg(func=mj_rew.action_rate_l2, weight=-0.01),
            "joint_limits": RewardTermCfg(func=mj_rew.joint_pos_limits, weight=-1.0,
                                          params={"asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINTS)}),
            "tipped": RewardTermCfg(func=mdp.mug_tipped, weight=-success_weight / 10,
                                    params={"max_tilt_deg": p.max_tilt_deg}),
            "out_of_workspace": RewardTermCfg(func=mdp.mug_out_of_workspace, weight=-success_weight / 2),
        },
        terminations={
            "time_out": TerminationTermCfg(func=mj_term.time_out, time_out=True),
            "success": TerminationTermCfg(func=mdp.success_held,
                                          params={"hold_s": p.hold_s, "still_m": p.still_m}),
            "tipped": TerminationTermCfg(func=mdp.mug_tipped, params={"max_tilt_deg": p.max_tilt_deg}),
            "out_of_workspace": TerminationTermCfg(func=mdp.mug_out_of_workspace),
        },
        curriculum={} if play else {
            "difficulty": CurriculumTermCfg(func=mdp.widen_on_success, params={"up": 0.7, "down": 0.3, "step": 0.05}),
        },
        sim=SimulationCfg(nconmax=64, njmax=300, mujoco=MujocoCfg(timestep=p.timestep, cone="elliptic",
                                                                     impratio=10.0)),  # v8: mujoco-sim's, with a jaw gripper
        decimation=p.decimation,
        episode_length_s=p.episode_s,
    )
    return cfg


def _alpha(mass_scale: tuple[float, float]) -> tuple[float, float]:
    """pseudo_inertia scales mass by exp(2 * alpha): alpha = ln(scale) / 2."""
    return (float(np.log(mass_scale[0]) / 2), float(np.log(mass_scale[1]) / 2))
