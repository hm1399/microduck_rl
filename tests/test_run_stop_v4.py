"""Verify single-factor Run-Stop v4 flight-phase weight & 80 ms burst cap on top of Run-Stop v3."""
import math
from types import SimpleNamespace as NS

import pytest
import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from mjlab_microduck.skill_contract import ACTION_SCALE, COMMANDS, CONTROL_DT, JOINTS, OBS, RUN_SPEED
from mjlab_microduck.tasks import mdp

TASK = "Mjlab-Run-Stop-V4-Flat-MicroDuck"
BASE_V3 = "Mjlab-Run-Stop-V3-Flat-MicroDuck"


def test_single_factor_diff_from_v3_and_contract():
    cfg, base = load_env_cfg(TASK), load_env_cfg(BASE_V3)
    play_cfg, base_play = load_env_cfg(TASK, play=True), load_env_cfg(BASE_V3, play=True)

    # Inherits v2/v3 delay envelope verbatim.
    v4_act = cfg.scene.entities["robot"].articulation.actuators[0]
    assert (v4_act.delay_min_lag, v4_act.delay_max_lag, v4_act.delay_update_period, v4_act.delay_per_env_phase) == (
        0, 6, 200, True
    )
    v4_jv = cfg.observations["actor"].terms["joint_vel"]
    assert (v4_jv.delay_min_lag, v4_jv.delay_max_lag, v4_jv.delay_update_period) == (0, 1, 64)

    # Identical commands and reward keys to v3; only scales running_flight_phase weight & adds max_flight_s cap.
    assert type(cfg.commands["twist"]) is type(base.commands["twist"])
    assert vars(cfg.commands["twist"]) == vars(base.commands["twist"])
    assert set(cfg.rewards) == set(base.rewards)
    for key, term in base.rewards.items():
        if key == "running_flight_phase":
            continue
        assert cfg.rewards[key].func is term.func
        assert cfg.rewards[key].weight == term.weight
        assert cfg.rewards[key].params == term.params

    rf_v3 = base.rewards["running_flight_phase"]
    rf_v4 = cfg.rewards["running_flight_phase"]
    assert rf_v3.weight == 1.5 and "max_flight_s" not in rf_v3.params
    assert rf_v4.func is mdp.running_flight_phase_reward
    assert rf_v4.weight == 12.0
    assert rf_v4.params["max_flight_s"] == 0.08
    assert rf_v4.params["min_cmd_vx"] == 0.40 and rf_v4.params["min_alt_air_s"] == 0.02
    assert "running_flight_phase" not in play_cfg.rewards
    assert set(play_cfg.rewards) == set(base_play.rewards)

    # Exact 61 -> 14 contract & RL config parity.
    assert math.isclose(cfg.sim.mujoco.timestep * cfg.decimation, CONTROL_DT)
    for group in ("actor", "critic"):
        assert tuple(cfg.observations[group].terms) == tuple(base.observations[group].terms)
        assert tuple(play_cfg.observations[group].terms) == tuple(base_play.observations[group].terms)
    assert cfg.actions["joint_pos"].scale == base.actions["joint_pos"].scale == ACTION_SCALE
    assert len(JOINTS) == 14 and tuple(cfg.observations["actor"].terms) == OBS and len(COMMANDS) == 3

    rl_cfg, base_rl = load_rl_cfg(TASK), load_rl_cfg(BASE_V3)
    assert rl_cfg.experiment_name == rl_cfg.run_name == "microduck_run_stop_v4"
    assert rl_cfg.actor == base_rl.actor and rl_cfg.critic == base_rl.critic
    assert rl_cfg.max_iterations == 1500 and rl_cfg.num_steps_per_env == 24


class _Scene(dict):
    pass


def _head_quat_pitch(deg_tensor: torch.Tensor) -> torch.Tensor:
    angle = -math.pi / 2.0 + torch.deg2rad(deg_tensor)
    half = 0.5 * angle
    zeros = torch.zeros_like(half)
    return torch.stack((half.cos(), zeros, half.sin(), zeros), dim=-1)


def test_max_flight_s_burst_cap_blocks_prolonged_leaps():
    n = 3
    twist = torch.tensor([[RUN_SPEED, 0.0, 0.0]]).repeat(n, 1)
    head_cmd = torch.zeros((n, 4))
    found = torch.zeros((n, 2))
    air_time = torch.tensor([
        [0.14, 0.04],  # crisp 40 ms double-flight -> allowed (<= 0.08)
        [0.16, 0.08],  # exact 80 ms boundary -> allowed
        [0.20, 0.10],  # prolonged 100 ms leap -> blocked (> 0.08)
    ])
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

    score = mdp.running_flight_phase_reward(env, max_flight_s=0.08)
    assert score[0].item() == pytest.approx(1.0, abs=1e-5)
    assert score[1].item() == pytest.approx(1.0, abs=1e-5)
    assert score[2].item() == 0.0

    with pytest.raises(ValueError):
        mdp.running_flight_phase_reward(env, max_flight_s=0.0)
