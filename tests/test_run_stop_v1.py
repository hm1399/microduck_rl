"""Verify single-factor Run-Stop v1 config, contract, mid-run stop scheduling, and braking reward."""
import math
from types import SimpleNamespace as NS

import pytest
import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from mjlab_microduck.skill_contract import ACTION_SCALE, COMMANDS, CONTROL_DT, JOINTS, OBS, RUN_SPEED
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks import microduck_handoff_env_cfg as handoff

TASK = "Mjlab-Run-Stop-Flat-MicroDuck"
BASE = "Mjlab-Run-Handoff-Flat-MicroDuck"


def test_single_factor_diff_and_61_to_14_contract():
    cfg, base = load_env_cfg(TASK), load_env_cfg(BASE)
    play_cfg, base_play = load_env_cfg(TASK, play=True), load_env_cfg(BASE, play=True)

    assert type(cfg.commands["twist"]) is handoff.RunStopCommandCfg
    assert type(base.commands["twist"]) is handoff.WalkHandoffCommandCfg
    base_vars = vars(base.commands["twist"])
    stop_vars = vars(cfg.commands["twist"])
    for k, v in base_vars.items():
        assert stop_vars[k] == v
    assert set(stop_vars) - set(base_vars) == {"stop_prob", "stop_run_s", "stop_hold_s"}
    assert cfg.commands["twist"].stop_prob == 0.5
    assert cfg.commands["twist"].stop_run_s == (1.0, 5.2)
    assert cfg.commands["twist"].stop_hold_s == (1.5, 3.0)

    assert set(cfg.rewards) - set(base.rewards) == {"run_stop_settle"}
    assert set(base.rewards) - set(cfg.rewards) == set()
    for key, term in base.rewards.items():
        assert cfg.rewards[key].func is term.func
        assert cfg.rewards[key].weight == term.weight
        assert cfg.rewards[key].params == term.params
    assert cfg.rewards["run_stop_settle"].func is mdp.run_stop_settle_reward
    assert cfg.rewards["run_stop_settle"].weight == 3.0
    assert cfg.rewards["run_stop_settle"].params == {"fine_width_deg": 10.0, "fine_weight": 0.65}

    neg_terms = [k for k, t in cfg.rewards.items() if t.weight < 0]
    assert len(neg_terms) >= 8
    assert "run_stop_settle" not in play_cfg.rewards
    assert set(play_cfg.rewards) == set(base_play.rewards)

    assert math.isclose(cfg.sim.mujoco.timestep * cfg.decimation, CONTROL_DT)
    for group in ("actor", "critic"):
        assert tuple(cfg.observations[group].terms) == tuple(base.observations[group].terms)
        assert tuple(play_cfg.observations[group].terms) == tuple(base_play.observations[group].terms)
    assert cfg.actions["joint_pos"].scale == base.actions["joint_pos"].scale == ACTION_SCALE
    assert len(JOINTS) == 14 and tuple(cfg.observations["actor"].terms) == OBS and len(COMMANDS) == 3

    rl_cfg, base_rl = load_rl_cfg(TASK), load_rl_cfg(BASE)
    assert rl_cfg.experiment_name == rl_cfg.run_name == "microduck_run_stop"
    assert base_rl.experiment_name == "microduck_run_handoff"
    assert rl_cfg.actor == base_rl.actor and rl_cfg.critic == base_rl.critic
    assert rl_cfg.max_iterations == 1500 and rl_cfg.num_steps_per_env == 24


class _Scene(dict):
    pass


def _head_quat_pitch(deg_tensor: torch.Tensor) -> torch.Tensor:
    angle = -math.pi / 2.0 + torch.deg2rad(deg_tensor)
    half = 0.5 * angle
    zeros = torch.zeros_like(half)
    return torch.stack((half.cos(), zeros, half.sin(), zeros), dim=-1)


def _mock_stop_env(n: int):
    twist = torch.zeros((n, 3))
    head_cmd = torch.zeros((n, 4))
    data = NS(
        root_link_pos_w=torch.tensor([[0.0, 0.0, 0.115]]).repeat(n, 1),
        projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).repeat(n, 1),
        root_link_lin_vel_b=torch.zeros((n, 3)),
        root_link_ang_vel_b=torch.zeros((n, 3)),
        body_link_quat_w=_head_quat_pitch(torch.zeros(n)).unsqueeze(1),
    )
    robot = NS(data=data, find_bodies=lambda name: ([0], [name]))
    scene = _Scene(robot=robot)
    scene.terrain = NS(env_origins=torch.zeros((n, 3)))
    cmds = {"twist": twist, "head_pose": head_cmd}
    env = NS(
        scene=scene,
        command_manager=NS(get_command=lambda k: cmds[k]),
    )
    return env, cmds, data


def test_run_stop_settle_reward_gates_monotonicity_and_nan_safety():
    env, cmds, data = _mock_stop_env(12)
    cmds["twist"][1] = torch.tensor([RUN_SPEED, 0.0, 0.0])
    cmds["twist"][2] = torch.tensor([0.42, 0.0, 0.85])
    cmds["twist"][3] = torch.tensor([0.0, 0.0, 0.60])
    data.root_link_pos_w[4, 2] = 0.04
    t45 = math.radians(45.0)
    data.projected_gravity_b[5] = torch.tensor([math.sin(t45), 0.0, -math.cos(t45)])
    for idx, vx in ((6, 0.48), (7, 0.20), (8, 0.10), (9, 0.03)):
        data.root_link_lin_vel_b[idx, 0] = vx
    data.root_link_lin_vel_b[10, 0] = 0.48
    data.body_link_quat_w[10, 0] = _head_quat_pitch(torch.tensor(45.0))
    data.root_link_lin_vel_b[11, 0] = float("nan")

    score = mdp.run_stop_settle_reward(env)
    assert torch.isfinite(score).all()
    assert (score >= 0.0).all() and (score <= 1.0).all()
    assert score[0].item() == pytest.approx(1.0, abs=1e-5)
    assert not score[1:6].any()
    assert score[11] == 0.0
    assert 0.30 < score[6] < score[7] < score[8] < score[9] < score[0]
    assert score[6] > 2.5 * score[10]

    cmds["head_pose"][10] = torch.tensor([0.3, 0.2, 0.0, 0.0])
    assert mdp.run_stop_settle_reward(env)[10] == pytest.approx(score[6].item(), abs=1e-6)

    with pytest.raises(ValueError):
        mdp.run_stop_settle_reward(env, fine_width_deg=0.0)


def test_run_stop_command_schedules_mid_run_stops_and_preserves_endurance(monkeypatch):
    template = dict(vars(load_env_cfg(TASK).commands["twist"]))
    for bad in (
        {"walk_fraction": 1.0},
        {"stop_prob": 0.0},
        {"stop_prob": 1.0},
        {"stop_run_s": (0.2, 1.0)},
        {"stop_hold_s": (2.0, 1.0)},
    ):
        with pytest.raises(ValueError):
            handoff.RunStopCommandCfg(**(template | bad)).build(None)

    n = 6
    cmd = handoff.RunStopCommand.__new__(handoff.RunStopCommand)
    cmd._env = NS(step_dt=0.5, device=torch.device("cpu"))
    cmd.cfg = handoff.RunStopCommandCfg(**(template | {"stop_prob": 0.5, "stop_run_s": (1.0, 1.0), "stop_hold_s": (2.0, 2.0)}))
    cmd.robot = NS(data=NS(heading_w=torch.zeros(n)))
    cmd.time_left = torch.full((n,), 10.0)
    cmd.is_standing_env = torch.tensor([False, False, False, True, False, False])
    cmd.is_heading_env = torch.zeros(n, dtype=torch.bool)
    cmd.is_world_env = torch.zeros(n, dtype=torch.bool)
    cmd._raw_vel_command_b = torch.tensor([
        [0.50, 0.0, 0.0],
        [0.50, 0.0, 0.0],
        [0.42, 0.0, 0.85],
        [0.50, 0.0, 0.0],
        [0.20, 0.0, 0.0],
        [0.50, 0.0, 0.0],
    ])
    cmd._raw_vel_command_w = torch.zeros((n, 3))
    cmd.vel_command_b = cmd._raw_vel_command_b.clone()
    cmd.vel_command_w = torch.zeros((n, 3))
    cmd.straight = torch.tensor([True, True, False, False, False, True])
    cmd.start_heading = torch.zeros(n)
    cmd.stop_countdown = torch.full((n,), -1.0)
    cmd.from_run_stop = torch.zeros(n, dtype=torch.bool)

    draws = torch.tensor([0.1, 0.9, 0.1, 0.1, 0.1, 0.2])
    monkeypatch.setattr(torch, "rand", lambda size, device=None: draws[:size])
    monkeypatch.setattr(
        mdp.LevelRunVelocityCommand,
        "_update_command",
        lambda self: self.vel_command_b.copy_(
            torch.where(self.is_standing_env.unsqueeze(1), torch.zeros_like(self._raw_vel_command_b), self._raw_vel_command_b)
        ),
    )

    cmd._schedule_stop(torch.arange(n))
    assert (cmd.stop_countdown > 0).tolist() == [True, False, False, False, False, True]

    cmd._update_command()
    assert cmd.vel_command_b[0, 0] == pytest.approx(0.50)
    assert not cmd.from_run_stop.any()

    cmd._update_command()
    assert cmd.from_run_stop.tolist() == [True, False, False, False, False, True]
    assert cmd.is_standing_env.tolist() == [True, False, False, True, False, True]
    assert not cmd.vel_command_b[[0, 5]].any()
    assert cmd.vel_command_b[1, 0] == pytest.approx(0.50)
    assert cmd.vel_command_b[2, 2] == pytest.approx(0.85)
    assert not cmd.straight[[0, 5]].any() and cmd.straight[1].item()
    assert torch.allclose(cmd.time_left[[0, 5]], torch.tensor([2.0, 2.0]))
