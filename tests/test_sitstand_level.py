"""Listening posture must stay level without blocking intentional head motions."""
import math
from types import SimpleNamespace as NS

import torch
from mjlab.tasks.registry import list_tasks

from mjlab_microduck.skill_contract import COMMANDS, OBS
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_sitstand_env_cfg import (
    MicroduckSitStandLevelRlCfg, MicroduckSitStandRlCfg, SIT_Z, STAND_Z,
    make_microduck_sitstand_env_cfg, make_microduck_sitstand_level_env_cfg,
)


def test_separate_task_preserves_sitstand_and_control_contract():
    assert "Mjlab-SitStand-Level-Flat-MicroDuck" in list_tasks()
    assert MicroduckSitStandLevelRlCfg.experiment_name == "microduck_sitstand_level"
    assert MicroduckSitStandLevelRlCfg.max_iterations == 3000
    assert MicroduckSitStandRlCfg.max_iterations == 15000
    for play in (False, True):
        base = make_microduck_sitstand_env_cfg(play=play)
        cfg = make_microduck_sitstand_level_env_cfg(play=play)
        assert set(cfg.rewards) - set(base.rewards) == {"level_head_listening"}
        assert cfg.rewards["level_head_listening"].weight == 1.0
        assert cfg.rewards["neck_strain_leaned"].weight < 0
        assert tuple(cfg.observations["actor"].terms) == OBS
        assert tuple(cfg.commands) == COMMANDS
        body = cfg.commands["body_pose"].build(NS(num_envs=4, device="cpu"))
        body._resample_command(torch.arange(4))
        assert body.command.shape == (4, 6) and not body.command.any()
        for group in ("actor", "critic"):
            assert cfg.observations[group].terms["body_command"].params == {"command_name": "body_pose"}
            assert base.observations[group].terms["body_command"].params == {"dim": 6}
        assert "expand_bam_friction_fields" in cfg.events and "nan_state" in cfg.terminations
        assert cfg.commands["twist"].ramp_s == 2
        assert cfg.commands["head_pose"].zero_command_prob == 0.5
        assert base.commands["head_pose"].zero_command_prob == 0


def test_sampling_keeps_live_yaw_range_and_only_updates_requested_rows():
    cfg = make_microduck_sitstand_level_env_cfg().commands["head_pose"]
    term = cfg.build(NS(num_envs=4097, device="cpu"))
    term._command[0] = 2.
    cfg.ranges = ((.1, .2), (.1, .2), (.3, .4), (.1, .2))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        term._resample_command(torch.arange(1, 4097))
        term._resample_command(torch.empty(0, dtype=torch.long))
    assert (term.command[0] == 2.).all()
    draws = term.command[1:]
    neutral = (draws == 0).all(1)
    turns = (draws[:, [0, 1, 3]] == 0).all(1) & ~neutral
    assert .46 < neutral.float().mean() < .54
    assert .21 < turns.float().mean() < .29
    assert ((draws[~neutral, 2] >= .3) & (draws[~neutral, 2] <= .4)).all()


def test_world_gaze_requires_correct_rest_and_respects_gestures():
    n = 14
    angles = torch.deg2rad(torch.tensor([0., 0., 10., -10., 55.] + [0.] * 9)) - math.pi / 2
    quat = torch.zeros(n, 1, 4)
    quat[:, 0, 0] = torch.cos(angles / 2)
    quat[:, 0, 2] = torch.sin(angles / 2)
    posture = torch.zeros(n, 3)
    posture[1:, 0] = 1.
    head = torch.zeros(n, 4)
    head[1, 2] = .35
    head[5, 0] = .1
    head[6, 1] = .1
    head[7, 3] = .1
    blend = posture[:, 0].clone()
    blend[8] = .5
    origins = torch.zeros(n, 3)
    origins[:, 2] = .2
    pos = origins.clone()
    pos[:, 2] += STAND_Z + blend * (SIT_Z - STAND_Z)
    pos[9, 2] = .2 + STAND_Z
    gravity = torch.tensor([[0., 0., -1.]]).repeat(n, 1)
    gravity[10, 2] = -.6
    quat[11, 0, 0] = float("nan")
    pos[12, 2] = float("nan")
    pos[13, 2] -= .015

    class Scene(dict):
        terrain = NS(env_origins=origins)

    data = NS(body_link_quat_w=quat, root_link_pos_w=pos, projected_gravity_b=gravity)
    env = NS(scene=Scene(robot=NS(data=data, find_bodies=lambda name: ([0], [name]))),
             command_manager=NS(get_term=lambda name: NS(alpha=blend),
                                get_command={"twist": posture, "head_pose": head}.__getitem__))
    scores = mdp.level_head_listening(env, "twist", SIT_Z, STAND_Z)
    assert scores.shape == (n,) and torch.isfinite(scores).all()
    torch.testing.assert_close(scores[:2], torch.ones(2))
    torch.testing.assert_close(scores[2], scores[3])
    assert scores[0] > scores[2] > scores[4] >= 0
    assert not scores[5:].any()
