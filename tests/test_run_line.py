"""Verify bounded, phase-aware scoring without changing Run-Handoff."""
import math
from types import SimpleNamespace as NS

import pytest
import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks import microduck_handoff_env_cfg as handoff

TASK = "Mjlab-Run-Line-Flat-MicroDuck"
BASE = "Mjlab-Run-Handoff-Flat-MicroDuck"


def test_isolated_training_only():
    cfg, base = load_env_cfg(TASK), load_env_cfg(BASE)
    assert type(cfg.commands["twist"]) is handoff.RunLineCommandCfg
    assert type(base.commands["twist"]) is handoff.WalkHandoffCommandCfg
    assert vars(cfg.commands["twist"]) == vars(base.commands["twist"])
    assert set(cfg.rewards) - set(base.rewards) == {"straight_run_precision"}
    for key, term in base.rewards.items():
        assert cfg.rewards[key].func is term.func
        assert cfg.rewards[key].weight == term.weight
    assert cfg.rewards["straight_run_precision"].weight == 1.25
    assert cfg.rewards["straight_run_precision"].params == {"width_deg": 4.}
    assert "straight_run_precision" not in load_env_cfg(TASK, play=True).rewards
    assert load_rl_cfg(TASK).experiment_name == "microduck_run_line"
    assert load_rl_cfg(BASE).experiment_name == "microduck_run_handoff"
    for group in ("actor", "critic"):
        assert tuple(cfg.observations[group].terms) == tuple(base.observations[group].terms)
    assert cfg.actions["joint_pos"].scale == base.actions["joint_pos"].scale == 1.


class Scene(dict):
    pass


def mock_env(n):
    cmd = handoff.RunLineCommand.__new__(handoff.RunLineCommand)
    cmd.straight = torch.ones(n, dtype=torch.bool)
    cmd.start_heading = torch.zeros(n)
    cmd.heading_residual = torch.zeros((n, 2))
    cmd.vel_command_b = torch.tensor([[.5, 0., 0.]]).repeat(n, 1)
    data = NS(heading_w=torch.zeros(n), root_link_lin_vel_b=cmd.vel_command_b.clone(),
              root_link_pos_w=torch.tensor([[0., 0., .115]]).repeat(n, 1),
              projected_gravity_b=torch.tensor([[0., 0., -1.]]).repeat(n, 1))
    cmd.robot = NS(data=data)
    scene = Scene(robot=cmd.robot)
    scene.terrain = NS(env_origins=torch.zeros(n, 3))
    return NS(command_manager=NS(get_term=lambda _: cmd), scene=scene), cmd, data


def test_alignment_gates_stop_turn_sideways_fall_and_invalid():
    env, cmd, data = mock_env(10)
    data.root_link_lin_vel_b[1] = 0.
    data.root_link_lin_vel_b[2] = torch.tensor([0., .5, 0.])
    data.root_link_lin_vel_b[3, 0] = -.5
    cmd.straight[4] = False
    data.root_link_pos_w[5, 2] = .04
    data.projected_gravity_b[6, 2] = 0.
    data.heading_w[7] = math.pi
    data.heading_w[8] = float("nan")
    cmd.heading_residual[9, 0] = float("nan")
    score = mdp.straight_run_precision(env)
    assert score[0] == pytest.approx(1)
    assert not score[1:].any()
    with pytest.raises(ValueError):
        mdp.straight_run_precision(env, width_deg=0.)


def test_direction_history_is_symmetric_and_wrap_safe():
    env, cmd, data = mock_env(6)
    cmd.start_heading[-1] = math.radians(179.)
    data.heading_w[:] = torch.deg2rad(torch.tensor([4., -4., 2., -2., 4., -179.]))
    for i in range(80):
        data.heading_w[4] = math.radians(4. if i % 2 else -4.)
        cmd.heading_residual.copy_(cmd.next_residual(data.heading_w))
    before = cmd.heading_residual.clone()
    score = mdp.straight_run_precision(env)
    torch.testing.assert_close(score, mdp.straight_run_precision(env))
    torch.testing.assert_close(before, cmd.heading_residual)
    assert score[0] == pytest.approx(score[1].item())
    assert score[2] == pytest.approx(score[3].item())
    assert score[2] == pytest.approx(score[5].item(), abs=1e-5)
    assert 0 < score[0] < score[2] < score[4] <= 1.
    assert (score / mdp.straight_run_progress(env))[0] == pytest.approx(math.exp(-1), abs=.001)


def test_turn_and_partial_reset_drop_only_their_own_history(monkeypatch):
    _, cmd, data = mock_env(3)
    monkeypatch.setattr(handoff.WalkHandoffCommand, "reset", lambda self, ids: {})
    monkeypatch.setattr(mdp.LevelRunVelocityCommand, "_update_command", lambda self: None)
    cmd.heading_residual.fill_(.1)
    cmd.reset(torch.tensor([1]))
    assert not cmd.heading_residual[1].any()
    assert torch.all(cmd.heading_residual[[0, 2]] == .1)
    data.heading_w[:] = torch.tensor([.3, -.1, .5])
    cmd.vel_command_b[2, 2] = .85
    cmd._update_command()
    assert cmd.straight.tolist() == [True, True, False]
    assert not cmd.heading_residual[2].any()
    cmd.vel_command_b[2, 2] = 0.
    cmd._update_command()
    assert cmd.straight.all() and cmd.start_heading[2] == .5
    assert not cmd.heading_residual[2].any()
    assert cmd.heading_residual[0].abs().sum() > 0
