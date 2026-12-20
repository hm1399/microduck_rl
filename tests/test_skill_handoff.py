from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from mjlab.tasks.registry import load_env_cfg

from mjlab_microduck.skill_contract import (ACTION_SCALE, CONTROL_DT, DECIMATION,
                                             DT, HOME, JOINTS, OBS, PHYSICS_LAG)
from mjlab_microduck.tasks import microduck_handoff_env_cfg as handoff
from mjlab_microduck.robot.microduck_constants import get_standup_spec
from mjlab_microduck.skill_contract import COMMANDS, SkillGate, TrainingLatency, check_session


def test_gate_requires_continuous_rest_and_support():
    gate = SkillGate()
    pose = dict(height=.115, tilt=4, speed=.02, angular=.1, supported=True, idle=True)
    for _ in range(3):
        gate.observe(**pose)
    assert gate.permits("running")
    assert not gate.permits("kick_right")
    gate.observe(**(pose | {"supported": False}))
    for _ in range(9):
        gate.observe(**pose)
    assert not gate.permits("roulade")
    gate.observe(**pose)
    assert gate.permits("roulade")
    assert not gate.permits("ground_pick", busy=True)
    gate.observe(**(pose | {"tilt": 25}))
    assert not gate.permits("running")


def test_reverse_waits_for_stability_and_can_be_cancelled():
    gate = SkillGate()
    assert gate.select("running", "walking", (-.25, 0, 0), active_vx=.5) == "standing"
    assert gate.waiting
    assert gate.select("standing", "standing", (0, 0, 0), active_vx=0) == "standing"
    assert not gate.waiting
    assert gate.select("running", "walking", (-.25, 0, 0), active_vx=.5) == "standing"
    for _ in range(10):
        gate.observe(height=.12, tilt=1., supported=True, idle=True, speed=0, angular=0)
    assert gate.select("standing", "walking", (-.25, 0, 0), active_vx=0) == "walking"
    assert not gate.waiting


def test_straight_reward_uses_start_direction_and_never_pays_for_parking():
    import math

    headings = torch.tensor([0., .18, -.18, math.pi, 0., 0., 0., 0., 0., float("nan")])
    count = len(headings)
    twist = torch.tensor([[.5, 0., 0.]]).repeat(count, 1)
    term = NS(command=twist, start_heading=torch.zeros(count),
              straight=torch.ones(count, dtype=torch.bool))
    term.straight[4] = False
    data = NS(heading_w=headings, root_link_lin_vel_b=twist.clone(),
              root_link_pos_w=torch.tensor([[0., 0., .115]]).repeat(count, 1),
              projected_gravity_b=torch.tensor([[0., 0., -1.]]).repeat(count, 1))
    data.root_link_lin_vel_b[5, 0] = 0
    data.root_link_lin_vel_b[6, 0] = -.5
    data.root_link_pos_w[7, 2] = .04
    data.projected_gravity_b[8, 2] = 0

    class Scene(dict):
        terrain = NS(env_origins=torch.zeros(count, 3))

    env = NS(scene=Scene(robot=NS(data=data)), command_manager=NS(get_term=lambda _: term))
    scores = handoff.mdp.straight_run_progress(env)
    assert scores[0] == pytest.approx(1)
    assert 0 < scores[1] < scores[0]
    torch.testing.assert_close(scores[1], scores[2])
    assert not scores[3:].any()


def test_physics_lag_is_not_a_policy_tick_delay():
    buffer = TrainingLatency()
    trace = []
    for i in range(40):
        buffer.pending = np.array([i])
        applied = buffer.physics_target()[0]
        trace.append(applied)
        assert max(0, i-6) <= applied <= max(0, i-3)
    buffer.reset()
    assert buffer.physics_target() is None
    for i, expected in enumerate(trace):
        buffer.pending = np.array([i])
        assert buffer.physics_target()[0] == expected
    buffer.observe(np.zeros(61))
    observed = buffer.observe(np.ones(61))
    assert not observed[20:34].any()
    assert observed[34:].all()


def test_reject_semantic_mismatch_even_with_matching_dimensions():
    fields = dict(action_scale="1", default_joint_pos=",".join(map(str, HOME)),
                  observation_names=",".join(OBS), command_names=",".join(COMMANDS),
                  joint_names=",".join(JOINTS))
    session = NS(get_inputs=lambda: [NS(name="obs", type="tensor(float)", shape=[1, 61])],
                 get_outputs=lambda: [NS(type="tensor(float)", shape=[1, 14])],
                 get_modelmeta=lambda: NS(custom_metadata_map=fields),
                 run=lambda *args: [np.zeros((1, 14))])
    check_session(session, "walk")
    for key in tuple(fields):
        value = fields.pop(key)
        with pytest.raises(ValueError):
            check_session(session, "walk")
        fields[key] = value
    fields["joint_names"] = ",".join(reversed(JOINTS))
    with pytest.raises(ValueError, match="joint_names"):
        check_session(session, "walk")


def test_new_task_is_isolated_and_matches_simulator():
    cfg = load_env_cfg("Mjlab-Run-Handoff-Flat-MicroDuck")
    source = load_env_cfg("Mjlab-Run-Level-Flat-MicroDuck")
    assert isinstance(cfg.commands["twist"], handoff.WalkHandoffCommandCfg)
    assert not isinstance(source.commands["twist"], handoff.WalkHandoffCommandCfg)
    assert cfg.scene.entities["robot"].spec_fn is get_standup_spec
    assert source.scene.entities["robot"].spec_fn is not get_standup_spec
    assert cfg.commands["twist"].walk_fraction == .5
    for task in ("Mjlab-Run-Handoff-Flat-MicroDuck", "Mjlab-Run-Level-Flat-MicroDuck",
                 "Mjlab-Velocity-Sym-Flat-MicroDuck", "Mjlab-StandUp-AllDir-Flat-MicroDuck"):
        env = load_env_cfg(task)
        assert env.decimation == DECIMATION and env.sim.mujoco.timestep == DT
        assert tuple(env.observations["actor"].terms) == OBS
        assert env.actions["joint_pos"].scale == ACTION_SCALE
        bam, = env.scene.entities["robot"].articulation.actuators
        assert (bam.delay_min_lag, bam.delay_max_lag) == PHYSICS_LAG
        assert (bam.motor_name, bam.model, bam.kp_fw) == ("xl330", "m6", 200)
        assert bam.vin_range[0] <= 7.4 <= bam.vin_range[1]
        assert bam.vin_drop_gain_range[0] <= .1 <= bam.vin_drop_gain_range[1]
        import re
        home = env.scene.entities["robot"].init_state.joint_pos
        assert tuple(next(v for k, v in home.items() if re.fullmatch(k, j)) for j in JOINTS) == HOME


def test_bank_rejects_bad_shapes_or_servo_order(tmp_path: Path):
    data = dict(qpos=np.array([[0., 0., .115, 1., 0., 0., 0., *HOME]] * 2),
                qvel=np.zeros((2, 20)), actions=np.zeros((2, 3, 14)), support=[0, 1],
                joint_names=JOINTS, control_dt=CONTROL_DT, source_sha256="a" * 64)
    path = tmp_path / "walk.npz"
    np.savez(path, **data)
    assert handoff.load_walk_starts(path)[0].shape == (2, 21)
    for bad in [dict(joint_names=JOINTS[::-1]), dict(control_dt=.005), dict(support=[1, 1]),
                dict(actions=np.full((2, 3, 14), np.nan)), dict(qvel=np.zeros((2, 19)))]:
        np.savez(path, **(data | bad))
        with pytest.raises(ValueError):
            handoff.load_walk_starts(path)


def test_walk_reset_only_touches_selected_rows_and_preserves_history(monkeypatch):
    from unittest.mock import Mock

    cmd = handoff.WalkHandoffCommand.__new__(handoff.WalkHandoffCommand)
    cmd.cfg = NS(walk_fraction=.5)
    cmd.robot = Mock()
    cmd.joint_ids = list(range(14))
    cmd.poses = torch.tensor([[0., 0., .115, 1., 0., 0., 0., *HOME]])
    cmd.speeds = torch.zeros(1, 20)
    cmd.actions = torch.arange(42.).view(1, 3, 14)
    cmd.start_side = torch.tensor([1, 1, 1])
    cmd.straight = torch.ones(3, dtype=torch.bool)
    cmd.support = torch.tensor([0])
    cmd.is_world_env, cmd.is_heading_env, cmd.is_standing_env = torch.ones((3, 3), dtype=torch.bool)
    cmd.vel_command_b = torch.zeros(3, 3)
    cmd._raw_vel_command_b = torch.zeros(3, 3)
    act = NS(action=torch.zeros(3, 14), prev_action=torch.zeros(3, 14), prev_prev_action=torch.zeros(3, 14))
    act.get_term = lambda key: NS(target_names=JOINTS)
    cmd._env = NS(device="cpu", action_manager=act, scene=NS(env_origins=torch.ones(3, 3)))
    monkeypatch.setattr(handoff.mdp.LevelRunVelocityCommand, "reset", lambda self, ids: {})
    monkeypatch.setattr(handoff.mdp.LevelRunVelocityCommand, "_ramp_scale", lambda self: torch.zeros(3))
    monkeypatch.setattr(torch, "rand", lambda *a, **kw: torch.tensor([.2, .9]))
    cmd.reset(torch.tensor([0, 1]))
    assert cmd.straight.tolist() == [False, False, True]
    assert cmd.start_side.tolist() == [0, -1, 1]
    assert cmd._ramp_scale().tolist() == [1, 0, 1]
    assert cmd.vel_command_b[0].tolist() == [.5, 0., 0.]
    assert torch.equal(act.action[0], cmd.actions[0, 0])
    assert torch.equal(act.prev_action[0], cmd.actions[0, 1])
    assert not act.action[1:].any()
    assert cmd.robot.write_root_link_pose_to_sim.call_args.args[0][0, 2].item() == pytest.approx(1.115)
