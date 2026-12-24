"""Verify single-factor Run-Stop v3 alternating flight-phase reward on top of Run-Stop v2."""
import math
from types import SimpleNamespace as NS

import pytest
import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from mjlab_microduck.skill_contract import ACTION_SCALE, COMMANDS, CONTROL_DT, JOINTS, OBS, RUN_SPEED
from mjlab_microduck.tasks import mdp

TASK = "Mjlab-Run-Stop-V3-Flat-MicroDuck"
BASE_V2 = "Mjlab-Run-Stop-V2-Flat-MicroDuck"


def test_single_factor_diff_from_v2_and_contract():
    cfg, base = load_env_cfg(TASK), load_env_cfg(BASE_V2)
    play_cfg, base_play = load_env_cfg(TASK, play=True), load_env_cfg(BASE_V2, play=True)

    # Inherits v2 delay envelope verbatim.
    v3_act = cfg.scene.entities["robot"].articulation.actuators[0]
    v2_act = base.scene.entities["robot"].articulation.actuators[0]
    assert (v3_act.delay_min_lag, v3_act.delay_max_lag, v3_act.delay_update_period, v3_act.delay_per_env_phase) == (
        v2_act.delay_min_lag, v2_act.delay_max_lag, v2_act.delay_update_period, v2_act.delay_per_env_phase
    ) == (0, 6, 200, True)
    v3_jv = cfg.observations["actor"].terms["joint_vel"]
    v2_jv = base.observations["actor"].terms["joint_vel"]
    assert (v3_jv.delay_min_lag, v3_jv.delay_max_lag, v3_jv.delay_update_period) == (
        v2_jv.delay_min_lag, v2_jv.delay_max_lag, v2_jv.delay_update_period
    ) == (0, 1, 64)

    # Commands and all existing rewards are identical to v2; only adds running_flight_phase.
    assert type(cfg.commands["twist"]) is type(base.commands["twist"])
    assert vars(cfg.commands["twist"]) == vars(base.commands["twist"])
    assert set(cfg.rewards) - set(base.rewards) == {"running_flight_phase"}
    assert set(base.rewards) - set(cfg.rewards) == set()
    for key, term in base.rewards.items():
        assert cfg.rewards[key].func is term.func
        assert cfg.rewards[key].weight == term.weight
        assert cfg.rewards[key].params == term.params

    term = cfg.rewards["running_flight_phase"]
    assert term.func is mdp.running_flight_phase_reward
    assert term.weight == 1.5
    assert term.params["min_cmd_vx"] == 0.40
    assert term.params["min_alt_air_s"] == 0.02
    assert "running_flight_phase" not in play_cfg.rewards
    assert set(play_cfg.rewards) == set(base_play.rewards)

    # Exact 61 -> 14 contract & RL config parity.
    assert math.isclose(cfg.sim.mujoco.timestep * cfg.decimation, CONTROL_DT)
    for group in ("actor", "critic"):
        assert tuple(cfg.observations[group].terms) == tuple(base.observations[group].terms)
        assert tuple(play_cfg.observations[group].terms) == tuple(base_play.observations[group].terms)
    assert cfg.actions["joint_pos"].scale == base.actions["joint_pos"].scale == ACTION_SCALE
    assert len(JOINTS) == 14 and tuple(cfg.observations["actor"].terms) == OBS and len(COMMANDS) == 3

    rl_cfg, base_rl = load_rl_cfg(TASK), load_rl_cfg(BASE_V2)
    assert rl_cfg.experiment_name == rl_cfg.run_name == "microduck_run_stop_v3"
    assert rl_cfg.actor == base_rl.actor and rl_cfg.critic == base_rl.critic
    assert rl_cfg.max_iterations == 1500 and rl_cfg.num_steps_per_env == 24


class _Scene(dict):
    pass


def _head_quat_pitch(deg_tensor: torch.Tensor) -> torch.Tensor:
    angle = -math.pi / 2.0 + torch.deg2rad(deg_tensor)
    half = 0.5 * angle
    zeros = torch.zeros_like(half)
    return torch.stack((half.cos(), zeros, half.sin(), zeros), dim=-1)


def test_running_flight_phase_gates_anti_hop_head_coupling_and_nan_safety():
    n = 11
    twist = torch.tensor([[RUN_SPEED, 0.0, 0.0]]).repeat(n, 1)
    head_cmd = torch.zeros((n, 4))
    found = torch.zeros((n, 2))
    air_time = torch.tensor([[0.12, 0.02]]).repeat(n, 1)  # alternating stride
    data = NS(
        root_link_pos_w=torch.tensor([[0.0, 0.0, 0.115]]).repeat(n, 1),
        projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).repeat(n, 1),
        root_link_lin_vel_b=torch.tensor([[RUN_SPEED, 0.0, 0.0]]).repeat(n, 1),
        body_link_quat_w=_head_quat_pitch(torch.zeros(n)).unsqueeze(1),
    )
    robot = NS(data=data, find_bodies=lambda name: ([0], [name]))
    sensor = NS(data=NS(found=found, current_air_time=air_time))
    scene = _Scene(robot=robot)
    scene.terrain = NS(env_origins=torch.zeros((n, 3)))
    scene.sensors = {"feet_ground_contact": sensor}
    cmds = {"twist": twist, "head_pose": head_cmd}
    env = NS(num_envs=n, device="cpu", scene=scene, command_manager=NS(get_command=lambda k: cmds[k]))

    # 0: ideal alternating double-flight level running -> 1.0
    # 1: zero-speed stop command -> 0.0
    twist[1] = torch.tensor([0.0, 0.0, 0.0])
    # 2: walk command (0.35 < 0.40) -> 0.0
    twist[2] = torch.tensor([0.35, 0.0, 0.0])
    # 3: single-foot stance (not double-flight) -> 0.0
    found[3, 0] = 1.0
    # 4: two-footed kangaroo hop (|t_L - t_R| = 0.0 < 0.02) -> 0.0
    air_time[4] = torch.tensor([0.08, 0.08])
    # 5: hopping in place (vx = 0.15 < 0.30) -> 0.0
    data.root_link_lin_vel_b[5, 0] = 0.15
    # 6: fallen / tilted (30 deg > 20 deg) -> 0.0
    t30 = math.radians(30.0)
    data.projected_gravity_b[6] = torch.tensor([math.sin(t30), 0.0, -math.cos(t30)])
    # 7: low crouch (z = 0.08 < 0.095) -> 0.0
    data.root_link_pos_w[7, 2] = 0.08
    # 8: bouncy head pitch 35 deg -> strongly reduced vs env 0
    data.body_link_quat_w[8, 0] = _head_quat_pitch(torch.tensor(35.0))
    # 9: non-neutral head command with 35 deg pitch -> full score (no conflict with head_pose_tracking)
    data.body_link_quat_w[9, 0] = _head_quat_pitch(torch.tensor(35.0))
    head_cmd[9] = torch.tensor([0.3, 0.2, 0.0, 0.0])
    # 10: NaN velocity -> safe 0.0
    data.root_link_lin_vel_b[10, 0] = float("nan")

    score = mdp.running_flight_phase_reward(env)
    assert torch.isfinite(score).all()
    assert (score >= 0.0).all() and (score <= 1.0).all()
    assert score[0].item() == pytest.approx(1.0, abs=1e-5)
    assert not score[1:8].any()
    assert 0.0 < score[8].item() < 0.35 * score[0].item()
    assert score[9].item() == pytest.approx(1.0, abs=1e-5)
    assert score[10].item() == 0.0

    with pytest.raises(ValueError):
        mdp.running_flight_phase_reward(env, fine_width_deg=0.0)
