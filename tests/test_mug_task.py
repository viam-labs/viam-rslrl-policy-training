import pytest
import torch

pytest.importorskip("mjlab")

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

from mug_push.rig import load_rig  # noqa: E402
from mug_push.task.env_cfg import TaskParams, mug_push_env_cfg  # noqa: E402
from mug_push.task import mdp  # noqa: E402


@pytest.fixture(scope="module")
def env():
    cfg = mug_push_env_cfg(TaskParams(difficulty_init=1.0))  # the full task; the curriculum test eases it
    cfg.scene.num_envs = 4
    e = ManagerBasedRlEnv(cfg, device="cpu")
    e.reset()
    yield e
    e.close()


def test_curriculum_eases_start_square_and_hold(env):
    s = mdp.state(env)
    try:
        s.difficulty = 0.0
        env.reset()
        d = (mdp.mug_xy_local(env) - s.target_xy).norm(dim=-1)
        assert torch.allclose(d, torch.full_like(d, s.p["easy_start"]), atol=1e-3)
        # 1.3x half the square off center, held 0.3 s: a success only at difficulty 0
        pose = env.scene["mug"].data.root_link_pose_w.clone()
        pose[:, :2] = s.target_xy + env.scene.env_origins[:, :2]
        pose[:, 0] += 1.3 * s.p["square_size"] / 2
        pose[:, 2] = env.scene.env_origins[:, 2] + 0.0005
        pose[:, 3:] = torch.tensor([1.0, 0, 0, 0])
        state = torch.cat([pose, torch.zeros(4, 6)], dim=-1)
        succeeded = torch.zeros(4, dtype=torch.bool)
        for _ in range(int(0.3 / env.step_dt) + 2):
            env.scene["mug"].write_root_state_to_sim(state)
            env.step(torch.zeros(4, env.action_manager.total_action_dim))
            succeeded |= env.termination_manager.get_term("success")
        assert succeeded.all()
    finally:
        s.difficulty = 1.0
        env.reset()
    d = (mdp.mug_xy_local(env) - s.target_xy).norm(dim=-1)
    assert (d > s.p["easy_start"]).all()


def test_reset_puts_mug_in_start_region(env):
    rig = load_rig()
    xy = mdp.mug_pos(env)[:, :2] - env.scene.env_origins[:, :2]
    assert ((xy[:, 0] >= rig.start_x[0] - 1e-6) & (xy[:, 0] <= rig.start_x[1] + 1e-6)).all()
    assert ((xy[:, 1] >= rig.start_y[0] - 1e-6) & (xy[:, 1] <= rig.start_y[1] + 1e-6)).all()


def test_observation_sizes(env):
    obs = env.observation_manager.compute()
    assert obs["actor"].shape == (4, 6 + 6 + 3 + 2 + 2 + 6)  # joints, vel, mug pos, mug yaw cos/sin, target xy, last action
    assert obs["critic"].shape[1] > obs["actor"].shape[1]


def test_step_runs(env):
    env.step(torch.zeros(4, env.action_manager.total_action_dim))


def test_success_after_one_second_on_target(env):
    s = mdp.state(env)
    target = s.target_xy + env.scene.env_origins[:, :2]
    pose = env.scene["mug"].data.root_link_pose_w.clone()
    pose[:, :2] = target
    pose[:, 2] = env.scene.env_origins[:, 2] + 0.0005
    pose[:, 3:] = torch.tensor([1.0, 0, 0, 0])
    state = torch.cat([pose, torch.zeros(4, 6)], dim=-1)
    succeeded = torch.zeros(4, dtype=torch.bool)
    for _ in range(int(1.0 / env.step_dt) + 2):
        env.scene["mug"].write_root_state_to_sim(state)
        env.step(torch.zeros(4, env.action_manager.total_action_dim))
        succeeded |= env.termination_manager.get_term("success")
    assert succeeded.all()


def test_no_success_while_the_mug_slides_on_target(env):
    """v7: success needs the mug still (G2's bar), not just inside the square: a mug nudged 5 mm every step
    (0.1 m/s) back and forth across the target's center never succeeds."""
    env.reset()
    s = mdp.state(env)
    target = s.target_xy + env.scene.env_origins[:, :2]
    pose = env.scene["mug"].data.root_link_pose_w.clone()
    pose[:, 2] = env.scene.env_origins[:, 2] + 0.0005
    pose[:, 3:] = torch.tensor([1.0, 0, 0, 0])
    succeeded = torch.zeros(4, dtype=torch.bool)
    for k in range(int(2.0 / env.step_dt)):
        pose[:, :2] = target
        pose[:, 0] += 0.0025 * (1 if k % 2 else -1)
        env.scene["mug"].write_root_state_to_sim(torch.cat([pose, torch.zeros(4, 6)], dim=-1))
        env.step(torch.zeros(4, env.action_manager.total_action_dim))
        succeeded |= env.termination_manager.get_term("success")
    assert not succeeded.any()
    env.reset()


def test_overspeed_costs_only_above_the_cap(env):
    env.reset()
    mug = env.scene["mug"]
    mdp.mug_overspeed(env, max_speed=0.1)  # seed the last position
    pose = mug.data.root_link_pose_w.clone()
    pose[:, 0] += torch.tensor([0.0, 0.05, 0.3, -0.3]) * env.step_dt  # one step at these speeds
    mug.write_root_state_to_sim(torch.cat([pose, torch.zeros(4, 6)], dim=-1))
    env.sim.forward()
    torch.testing.assert_close(mdp.mug_overspeed(env, max_speed=0.1), torch.tensor([0.0, 0.0, 0.2, 0.2]), atol=1e-4, rtol=0)
    env.reset()


def test_joint_vel_is_the_step_difference_and_zero_after_reset(env):
    """v8: joint_vel is (q - q_prev) / step_dt over the policy step, what the cell runner and the real arm can
    compute, not the instantaneous velocity (near 0 once the servo settles inside the 50 ms step)."""
    env.reset()
    obs = env.observation_manager.compute()["actor"]
    noise = 0.05 + 1e-4  # the term's training noise, +-0.05
    torch.testing.assert_close(obs[:, 6:12], torch.zeros(4, 6), atol=noise, rtol=0)  # reset: no previous step
    robot, ids = env.scene["robot"], env.action_manager.get_term("joint_delta")._target_ids
    for _ in range(3):  # past the actuator delay (up to 2 steps), so every env's arm is moving
        q0 = robot.data.joint_pos[:, ids].clone()
        env.step(torch.ones(4, env.action_manager.total_action_dim))
    q1 = robot.data.joint_pos[:, ids].clone()
    vel = env.observation_manager.compute()["actor"][:, 6:12]
    assert ((q1 - q0) / env.step_dt).abs().max() > 0.5  # a full 3 degree step reads ~1 rad/s: well above the noise
    torch.testing.assert_close(vel, (q1 - q0) / env.step_dt, atol=noise, rtol=0)
    env.reset()


def test_impratio_matches_the_cell(env):
    assert float(env.sim.mj_model.opt.impratio) == 10.0  # mujoco-sim's setting with a jaw gripper attached


def test_action_target_is_held_over_substeps(env):
    term = env.action_manager.get_term("joint_delta")
    a = torch.ones(4, env.action_manager.total_action_dim)
    env.action_manager.process_action(a)
    first = term._target.clone()
    robot = env.scene["robot"]
    ids = term._target_ids
    # past the actuator delay (up to 2 policy steps of substeps), so every env's joints get to move
    for _ in range(2 * env.cfg.decimation + 3):
        env.action_manager.apply_action()
        env.scene.write_data_to_sim()
        env.sim.step()
        # what reaches the actuators each substep: the same target, though the joints have moved
        torch.testing.assert_close(robot.data.joint_pos_target[:, ids], first)
    assert not torch.allclose(robot.data.joint_pos[:, ids], first - term._processed_actions)  # joints did move
    env.reset()  # leave the shared fixture at a fresh episode


@pytest.mark.parametrize("difficulty", [0.0, 1.0])  # the curriculum's easy starts sit near the squares
def test_home_pose_clears_the_mug(difficulty):
    """At home (plus the start jitter) the gripper must not touch a freshly spawned mug. Guards rig.json's
    home_deg, including the measured one when it lands."""
    cfg = mug_push_env_cfg(TaskParams(difficulty_init=difficulty))
    cfg.scene.num_envs = 64
    e = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        e.reset()
        start = mdp.mug_pos(e).clone()
        found = torch.zeros(64, dtype=torch.bool)
        for _ in range(5):
            e.step(torch.zeros(64, e.action_manager.total_action_dim))
            found |= e.scene["gripper_mug_contact"].data.found[:, 0] > 0
        assert not found.any()
        assert ((mdp.mug_pos(e) - start).norm(dim=-1) < 0.002).all()
    finally:
        e.close()


def test_progress_pays_for_moving_the_mug_toward_target(env):
    env.reset()
    s = mdp.state(env)
    xy = mdp.mug_xy_local(env)
    assert torch.allclose(s.prev_dist, (xy - s.target_xy).norm(dim=-1), atol=1e-4)  # reset seeds it: no spike
    pose = env.scene["mug"].data.root_link_pose_w.clone()
    pose[:, :2] += (s.target_xy - xy) / (s.target_xy - xy).norm(dim=-1, keepdim=True) * 0.01  # 1 cm closer
    env.scene["mug"].write_root_state_to_sim(torch.cat([pose, torch.zeros(4, 6)], dim=-1))
    env.sim.forward()
    v = mdp.mug_progress(env, max_speed=0.5)
    assert (v > 0.1).all() and (v <= 0.5).all()  # 1 cm in one 50 ms step = 0.2 m/s
    assert torch.allclose(mdp.mug_progress(env, max_speed=0.5), torch.zeros(4), atol=1e-3)  # no move, no pay


def test_tilt_is_zero_upright_and_one_at_threshold(env):
    env.reset()
    pose = env.scene["mug"].data.root_link_pose_w.clone()
    half = torch.deg2rad(torch.tensor([0.0, 0.0, 30.0, 30.0])) / 2
    pose[:, 3:] = torch.stack([half.cos(), half.sin(), torch.zeros(4), torch.zeros(4)], -1)  # roll about x
    env.scene["mug"].write_root_state_to_sim(torch.cat([pose, torch.zeros(4, 6)], dim=-1))
    env.sim.forward()
    assert torch.allclose(mdp.mug_tilt(env, max_tilt_deg=30.0), torch.tensor([0.0, 0.0, 1.0, 1.0]), atol=1e-3)
