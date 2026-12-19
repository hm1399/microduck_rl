"""Run-Level must pay for real motion with a neutral gaze, never for parking."""

import math
from types import SimpleNamespace as NS

import torch
from mjlab.tasks.registry import list_tasks

from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    MicroduckRunLevelRlCfg,
    make_microduck_run_level_env_cfg,
    make_microduck_run_sym_env_cfg,
)


def test_run_level_preserves_source_and_interface():
    assert "Mjlab-Run-Level-Flat-MicroDuck" in list_tasks()
    assert MicroduckRunLevelRlCfg.experiment_name == "microduck_run_level"
    source = make_microduck_run_sym_env_cfg()
    for play in (False, True):
        cfg = make_microduck_run_level_env_cfg(play=play)
        for group in ("actor", "critic"):
            assert tuple(cfg.observations[group].terms) == tuple(source.observations[group].terms)
        assert "velocity_x_range" not in cfg.curriculum
        assert cfg.commands["twist"].ranges.lin_vel_x == (-0.30, 0.50)
        assert isinstance(cfg.commands["twist"], mdp.LevelRunVelocityCommandCfg) == (not play)
        assert cfg.commands["head_pose"].zero_command_prob == 0.8
        assert cfg.rewards["level_head_running"].weight == 2.0
        assert cfg.rewards["action_rate_l2"].weight == -0.45
        assert {"fell_over", "nan_state"} <= set(cfg.terminations)
    assert source.commands["twist"].ranges.lin_vel_x == (-0.30, 0.55)
    assert source.rewards["action_rate_l2"].weight == -0.25
    assert "level_head_running" not in source.rewards


def test_level_head_motion_and_command_gates():
    count = 14
    theta = torch.deg2rad(torch.tensor([0., 8., 30., 55., -55.] + [0.] * 9)) - math.pi / 2
    quat = torch.zeros(count, 1, 4)
    quat[:, 0, 0] = torch.cos(theta / 2)
    quat[:, 0, 2] = torch.sin(theta / 2)
    twist = torch.tensor([[0.5, 0., 0.]]).repeat(count, 1)
    head = torch.zeros(count, 4)
    data = NS(body_link_quat_w=quat, root_link_lin_vel_b=twist.clone(),
              root_link_pos_w=torch.tensor([[0., 0., .112]]).repeat(count, 1),
              projected_gravity_b=torch.tensor([[0., 0., -1.]]).repeat(count, 1))
    data.root_link_lin_vel_b[5:8, 0] = torch.tensor([0., -.5, .15])
    data.root_link_pos_w[8, 2] = .06
    data.projected_gravity_b[9, 2] = -.4
    head[10, 0] = .1
    twist[11, 0] = .3
    data.body_link_quat_w[12, 0, 0] = float("nan")
    data.root_link_lin_vel_b[13, 0] = float("nan")

    class Scene(dict):
        terrain = NS(env_origins=torch.zeros(count, 3))

    asset = NS(data=data, find_bodies=lambda name: ([0], [name]))
    env = NS(scene=Scene(robot=asset),
             command_manager=NS(get_command={"twist": twist, "head_pose": head}.__getitem__))
    score = mdp.level_head_running_reward(env)
    assert score.shape == (count,)
    assert torch.isfinite(score).all() and score.max() <= 1
    assert score[0] > score[1] > score[2] > score[3] > 0
    torch.testing.assert_close(score[3], score[4])
    assert not score[5:].any()


def test_pad_sampling_survives_ramp_and_keeps_stops_and_spin(monkeypatch):
    command = mdp.LevelRunVelocityCommand.__new__(mdp.LevelRunVelocityCommand)
    command._env = NS(device="cpu")
    command.vel_command_b = torch.tensor([[.1, .1, .1], [.1, .1, .1], [0., 0., .8], [.1, .1, .1]])
    command.vel_command_w = command.vel_command_b.clone()
    command._raw_vel_command_b = command.vel_command_b.clone()
    command._raw_vel_command_w = command.vel_command_w.clone()
    command.is_world_env = torch.ones(4, dtype=torch.bool)
    command.is_standing_env = torch.tensor([False, False, False, True])
    monkeypatch.setattr(mdp.VelocityCommandCommandOnly, "_resample_command", lambda self, ids: None)
    monkeypatch.setattr(torch, "rand", lambda *a, **kw: torch.tensor([.1, .6, .1, .1]))
    command._resample_command(torch.arange(4))
    torch.testing.assert_close(command._raw_vel_command_b.abs(), torch.tensor([
        [.5, 0., 0.], [.42, 0., .85], [0., 0., .8], [.1, .1, .1]
    ]))
