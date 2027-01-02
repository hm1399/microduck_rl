import sys
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.terrains.terrain_generator import TerrainGenerator

from mjlab_microduck.tasks import MicroduckOnPolicyRunner
from mjlab_microduck.robot.microduck_constants import get_backlash_spec, get_standup_spec, get_walk_spec
from mjlab_microduck.tasks import mdp as terrain_mdp
from mjlab_microduck.tasks.microduck_terrain_env_cfg import (
    TerrainCrossTrackCommand, TerrainHeadingCommand, TerrainUnassistedHeadingCommand, TerrainLateralCommand, TerrainLateralCommandCfg,
    TerrainRecentLateralCommand, TerrainSyncedLateralCommand,
    TerrainReverseCommand, TerrainReverseCommandCfg, TerrainStraightForwardCommandCfg,
    WalkStripCfg, make_microduck_terrain_env_cfg, set_terrain_v12_target_period,
)
from mjlab_microduck.terrain import deck

TASK = "Mjlab-Velocity-Sym-Rough-MicroDuck"
V2 = "Mjlab-Velocity-Sym-Rough-V2-MicroDuck"
V3 = "Mjlab-Velocity-Sym-Rough-V3-MicroDuck"
V4 = "Mjlab-Velocity-Sym-Rough-V4-MicroDuck"
V5 = "Mjlab-Velocity-Sym-Rough-V5-MicroDuck"
V6 = "Mjlab-Velocity-Sym-Rough-V6-MicroDuck"
V7 = "Mjlab-Velocity-Sym-Rough-V7-MicroDuck"
V8 = "Mjlab-Velocity-Sym-Rough-V8-MicroDuck"
V9 = "Mjlab-Velocity-Sym-Rough-V9-MicroDuck"
V10 = "Mjlab-Velocity-Sym-Rough-V10-MicroDuck"
V11 = "Mjlab-Velocity-Sym-Rough-V11-MicroDuck"
V12 = "Mjlab-Velocity-Sym-Rough-V12-MicroDuck"
V13 = "Mjlab-Velocity-Sym-Rough-V13-MicroDuck"
V14 = "Mjlab-Velocity-Sym-Rough-V14-MicroDuck"
V15 = "Mjlab-Velocity-Sym-Rough-V15-MicroDuck"
V16 = "Mjlab-Velocity-Sym-Rough-V16-MicroDuck"
V17 = "Mjlab-Velocity-Sym-Rough-V17-MicroDuck"
V18 = "Mjlab-Velocity-Sym-Rough-V18-MicroDuck"
V19 = "Mjlab-Velocity-Sym-Rough-V19-MicroDuck"
V20 = "Mjlab-Velocity-Sym-Rough-V20-MicroDuck"
V21 = "Mjlab-Velocity-Sym-Rough-V21-MicroDuck"
V22 = "Mjlab-Velocity-Sym-Rough-V22-MicroDuck"
V23 = "Mjlab-Velocity-Sym-Rough-V23-MicroDuck"
V24 = "Mjlab-Velocity-Sym-Rough-V24-MicroDuck"
V25 = "Mjlab-Velocity-Sym-Rough-V25-MicroDuck"


@pytest.mark.parametrize("task", [TASK, V2, V3, V4, V5, V6, V7, V8, V9, V10, V11, V12, V13, V14, V15, V16, V17, V18, V19, V20, V21, V22, V23, V24, V25])
@pytest.mark.parametrize("envs,iterations", [(64, 5), (2048, 2000)])
def test_terrain_train_cli_parses_warm_start(monkeypatch, envs, iterations, task):
    """Exercise both tyro passes. Instantiating a cfg alone skips type checks."""
    from mjlab.scripts import train

    parsed = []
    monkeypatch.setattr(train, "launch_training", lambda **kw: parsed.append(kw))
    monkeypatch.setattr(sys, "argv", [
        "train", task, "--env.scene.num-envs", str(envs),
        "--agent.max_iterations", str(iterations), "--agent.seed", "42",
        "--agent.logger", "tensorboard", "--agent.resume", "True",
        "--agent.load_run", "warm_start_base", "--agent.load_checkpoint", "base_ckpt.pt",
    ])
    train.main()
    record, = parsed
    cfg = record["args"]
    assert record["task_id"] == task
    assert isinstance(cfg.env.commands["twist"], TerrainReverseCommandCfg) == (task != TASK)
    assert isinstance(cfg.env.commands["twist"], TerrainLateralCommandCfg) == (
        task in (V7, V8, V9, V10, V11, V12, V13, V14, V15, V16, V17, V18, V19, V20, V21, V22, V23, V24, V25))
    assert ("lateral_yaw_drift" in cfg.env.rewards) == (task in (V14, V15, V16, V17, V18, V19, V20, V21, V22, V23, V24, V25))
    assert ("forward_yaw_drift" in cfg.env.rewards) == (task == V16)
    assert ("forward_heading_error" in cfg.env.rewards) == (task in (V17, V18, V19, V20, V21, V22, V23, V24, V25))
    assert ("forward_cross_track" in cfg.env.rewards) == (task in (V20, V21))
    if task in (V15, V16, V17, V18, V19, V20, V21, V22, V23, V24, V25):
        assert cfg.agent.algorithm.symmetry_cfg["mirror_loss_coeff"] == 4.0
    if task in (V11, V12, V13, V14, V15, V16, V17, V18, V19, V20, V21, V22, V23, V24, V25):
        expected = (
            TerrainUnassistedHeadingCommand if task == V25
            else (TerrainHeadingCommand if task in (V18, V19, V22, V23, V24) else TerrainRecentLateralCommand)
        )
        assert cfg.env.commands["twist"].command_class is (TerrainCrossTrackCommand if task in (V20, V21) else expected)
        assert cfg.env.rewards["lateral_walk_progress"].params["recent_weight"] == .5
        act, = cfg.env.scene.entities["robot"].articulation.actuators
        assert act.delay_update_period == (1000 if task == V12 else 200)
        assert act.immediate_target_stride == (16 if task in (V24, V25) else (8 if task in (V13, V23) else 0))
    if task == V10:
        assert cfg.env.commands["twist"].command_class is TerrainSyncedLateralCommand
        assert cfg.env.commands["twist"].fraction_per_side == .08
    if task == V9:
        assert cfg.env.commands["twist"].fraction_per_side == .04
        assert cfg.env.commands["twist"].side_slot_width == .08
    assert cfg.env.scene.num_envs == envs and cfg.agent.max_iterations == iterations
    assert cfg.agent.resume and cfg.agent.load_checkpoint == "base_ckpt.pt"
    strips = cfg.env.scene.terrain.terrain_generator.sub_terrains
    assert all(isinstance(strip.proportion, float) for strip in strips.values())
    assert isinstance(strips["grade06"], WalkStripCfg) and strips["grade06"].grade == 0.06
    assert strips["boards08"].rise == 0.008


def test_reverse_is_training_only_and_keeps_terrain_and_backlash_delays():
    old, new = load_env_cfg(TASK), load_env_cfg(V2)
    twist = new.commands["twist"]
    assert isinstance(twist, TerrainReverseCommandCfg)
    assert vars(twist) == dict(vars(old.commands["twist"]), reverse_fraction=.2)
    assert twist.init_velocity_prob == 0.
    assert not isinstance(load_env_cfg(V2, play=True).commands["twist"], TerrainReverseCommandCfg)
    assert load_rl_cfg(V2).experiment_name == "microduck_terrain_walk_v2"
    assert load_rl_cfg(V2).max_iterations == 2000
    assert {k: v.weight for k, v in old.rewards.items()} == {k: v.weight for k, v in new.rewards.items()}
    bl = load_env_cfg("Mjlab-Velocity-Sym-Rough-V2-Backlash-MicroDuck")
    assert bl.scene.entities["robot"].spec_fn is get_backlash_spec
    for cfg in (new, bl):
        assert isinstance(cfg.commands["twist"], TerrainReverseCommandCfg)
        act = cfg.scene.entities["robot"].articulation.actuators[0]
        assert (act.delay_min_lag, act.delay_max_lag, act.delay_update_period) == (0, 6, 200)
    for fraction in (0., 1., float("nan")):
        twist.reverse_fraction = fraction
        with pytest.raises(ValueError):
            twist.build(None)


def test_reverse_uses_only_general_movement_in_selected_envs(monkeypatch, capsys):
    from mjlab_microduck.tasks.mdp import VelocityCommandCommandOnly

    original = torch.tensor([[.1, .1, .1]] * 8)
    original[5] = torch.tensor([0., 0., .8])  # rotate in place
    cmd = object.__new__(TerrainReverseCommand)
    cmd._env = SimpleNamespace(num_envs=8, device="cpu")
    cmd.cfg = load_env_cfg(V2).commands["twist"]
    cmd.vel_command_b = original.clone()
    cmd.vel_command_w = original.clone()
    for index, field in enumerate(("standing", "forward", "world", "heading"), 1):
        setattr(cmd, f"is_{field}_env", torch.arange(8) == index)
    monkeypatch.setattr(VelocityCommandCommandOnly, "_resample_command", lambda self, ids: None)
    monkeypatch.setattr(torch, "rand", lambda n, **kw: torch.zeros(n, **kw))
    cmd._resample_command(torch.tensor([6, 2, 1, 5, 3, 4]))
    for buffer in (cmd.vel_command_b, cmd.vel_command_w):
        expected = original.clone()
        expected[6] = torch.tensor([-.2, 0., 0.])
        torch.testing.assert_close(buffer, expected)
    monkeypatch.setattr(torch, "rand", lambda n, **kw: torch.full((n,), .20, **kw))
    for _ in range(2):
        cmd._resample_command(torch.arange(8))
        torch.testing.assert_close(cmd.vel_command_b, expected)
    assert capsys.readouterr().out.count("eligible=3 reverse=0") == 1


def test_transfer_keeps_the_flat_walker_and_its_final_stage():
    source = load_env_cfg("Mjlab-Velocity-Sym-Flat-MicroDuck")
    cfg = load_env_cfg(TASK)
    rl = load_rl_cfg(TASK)
    assert load_runner_cls(TASK) is MicroduckOnPolicyRunner
    assert rl.experiment_name == rl.run_name == "microduck_terrain_walk"
    assert rl.max_iterations == 2000 and rl.num_steps_per_env == 24
    assert rl.algorithm.symmetry_cfg["mirror_loss_coeff"] == 0.5
    assert source.scene.terrain.terrain_type == "plane"
    assert source.events["reset_base"].params["pose_range"]["x"] == (-0.5, 0.5)
    assert cfg.events["reset_base"].params["pose_range"]["x"] == (-0.1, 0.1)
    assert cfg.events["reset_base"].params["pose_range"]["z"] == (0.12, 0.13)
    assert "expand_bam_friction_fields" in cfg.events and "nan_state" in cfg.terminations
    assert cfg.rewards.keys() == source.rewards.keys()
    assert cfg.rewards["action_rate_l2"].weight == -0.75
    assert cfg.rewards["head_pose_bias"].weight == 3.0
    assert cfg.commands["head_pose"].zero_command_prob == 0.25
    assert cfg.commands["twist"].ranges == source.commands["twist"].ranges
    act = cfg.scene.entities["robot"].articulation.actuators[0]
    assert (act.delay_min_lag, act.delay_max_lag, act.delay_update_period) == (0, 6, 200)
    vel = cfg.observations["actor"].terms["joint_vel"]
    assert (vel.delay_min_lag, vel.delay_max_lag, vel.delay_update_period) == (0, 1, 64)
    assert source.scene.entities["robot"].articulation.actuators[0].delay_min_lag == 3
    assert source.observations["actor"].terms["joint_vel"].delay_min_lag == 1
    bl = load_env_cfg("Mjlab-Velocity-Sym-Rough-Backlash-MicroDuck")
    assert bl.scene.entities["robot"].spec_fn is get_backlash_spec
    assert source.scene.entities["robot"].spec_fn is get_walk_spec
    assert cfg.scene.entities["robot"].spec_fn is get_standup_spec
    assert load_env_cfg(TASK, play=True).scene.entities["robot"].spec_fn is get_standup_spec
    bl_act = bl.scene.entities["robot"].articulation.actuators[0]
    assert (bl_act.delay_min_lag, bl_act.delay_max_lag, bl_act.delay_update_period) == (0, 6, 200)
    assert bl.observations["actor"].terms["joint_vel"].func.__name__ == "joint_vel_rel_backlash"
    old_bl = load_env_cfg("Mjlab-Velocity-Rough-Backlash-MicroDuck")
    assert old_bl.scene.entities["robot"].articulation.actuators[0].delay_min_lag == 3
    for group in ("actor", "critic"):
        assert list(cfg.observations[group].terms) == list(source.observations[group].terms)
        assert "height_scan" not in cfg.observations[group].terms
    assert cfg.curriculum.keys() == source.curriculum.keys()
    for name, term in source.curriculum.items():
        for key, stages in term.params.items():
            if key.endswith("_stages"):
                assert cfg.curriculum[name].params[key] == [{**stages[-1], "step": 0}]


def test_rebuilding_the_same_task_does_not_share_play_or_terrain_state():
    cfg = make_microduck_terrain_env_cfg()
    other = make_microduck_terrain_env_cfg(play=True)
    gen = other.scene.terrain.terrain_generator
    gen.sub_terrains["grade03"].grade = 0.25
    gen.num_rows = 5
    for env in (cfg, load_env_cfg(TASK, play=True),
                load_env_cfg("Mjlab-Velocity-Sym-Rough-Backlash-MicroDuck")):
        g = env.scene.terrain.terrain_generator
        assert g.seed == 42 and g.curriculum and g.num_rows == 1 and g.num_cols == 5
        assert g.sub_terrains["grade03"].grade == 0.03
        assert [c.proportion for c in g.sub_terrains.values()] == [4, 3, 3, 3, 3]


def test_compiled_terrain_contact_heights():
    gen = TerrainGenerator(load_env_cfg(TASK).scene.terrain.terrain_generator)
    spec = mujoco.MjSpec()
    gen.compile(spec)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    def height(origin, x):
        dist = mujoco.mj_ray(model, data, origin + [x, 0, 1.0], np.array([0., 0., -1.]),
                             None, 1, -1, np.empty(1, np.int32))
        assert dist > 0
        return 1.0 - dist

    for i, origin in enumerate(gen.terrain_origins[0]):
        assert origin[2] == 0
        for sign in (1, -1):
            for x in (0, 0.1, 0.21, 4.0):
                assert height(origin, sign * x) == pytest.approx(0, abs=1e-6)
            expected = [0, 0.003, 0.006, 0.004, 0.008][i]
            assert height(origin, sign * 0.32) == pytest.approx(sign * expected, abs=1e-6)
            if i in (1, 2):
                for x in (0.21999, 0.22001, 0.61999, 0.62001, 1.01999, 1.02001):
                    assert height(origin, sign * x) == pytest.approx(
                        sign * expected * (4 if 0.6 < x < 0.7 else 0), abs=1e-6)


def test_deck_rejects_degenerate_segments():
    with pytest.raises(ValueError):
        deck(0, 0, 0, 1, 1)


def test_ground_contact_shells_arrest_inverted_drop():
    """A feet-only scene can let the upside-down trunk pass below zero."""
    spec = load_env_cfg(TASK).scene.entities["robot"].spec_fn()
    spec.worldbody.add_geom(name="test_floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                           size=(0., 0., .05))
    model = spec.compile()
    data = mujoco.MjData(model)
    floor = model.geom("test_floor").id
    data.qpos[:7] = [0., 0., .25, 0., 1., 0., 0.]
    min_z = .25
    other_contacts = set()
    for _ in range(1000):
        mujoco.mj_step(model, data)
        min_z = min(min_z, data.qpos[2])
        for c in data.contact:
            a, b = map(int, c.geom)
            if floor in (a,b):
                other_contacts.add(model.body(model.geom_bodyid[b if a == floor else a]).name)
    assert other_contacts.intersection({"neck", "neck_pitch", "yaw_roll_motion", "jaw_soft"})
    assert min_z > 0 and np.isfinite(data.qpos).all()


def test_v3_single_factor_straight_walk_progress_and_contract():
    v2, v3 = load_env_cfg(V2), load_env_cfg(V3)
    v3_play = load_env_cfg(V3, play=True)
    assert isinstance(v3.commands["twist"], TerrainStraightForwardCommandCfg)
    assert vars(v3.commands["twist"]) == vars(v2.commands["twist"])
    assert not isinstance(v3_play.commands["twist"], TerrainReverseCommandCfg)
    assert set(v3.rewards) == set(v2.rewards) | {"straight_walk_progress"}
    assert "straight_walk_progress" not in v3_play.rewards
    for k, term in v2.rewards.items():
        assert v3.rewards[k].weight == term.weight
        assert v3.rewards[k].func is term.func
    sw = v3.rewards["straight_walk_progress"]
    assert sw.func is terrain_mdp.straight_walk_progress and sw.weight == 1.5 and sw.params == {"width_deg": 12.0}
    assert load_rl_cfg(V3).experiment_name == "microduck_terrain_walk_v3"
    assert load_rl_cfg(V3).max_iterations == 2000
    bl = load_env_cfg("Mjlab-Velocity-Sym-Rough-V3-Backlash-MicroDuck")
    assert bl.scene.entities["robot"].spec_fn is get_backlash_spec
    act = bl.scene.entities["robot"].articulation.actuators[0]
    assert (act.delay_min_lag, act.delay_max_lag, act.delay_update_period) == (0, 6, 200)


def test_straight_walk_progress_gating():
    import math
    n = 8
    cmd = torch.tensor([
        [0.30, 0.0, 0.0],   # 0: perfect aligned forward -> 1.0
        [0.30, 0.0, 0.0],   # 1: 12 deg yaw drift -> strictly < row 0
        [0.30, 0.0, 0.0],   # 2: -12 deg yaw drift -> symmetric with row 1
        [-0.20, 0.0, 0.0],  # 3: reverse -> 0.0
        [0.0, 0.20, 0.0],   # 4: strafe -> 0.0
        [0.25, 0.0, 0.80],  # 5: turning -> 0.0
        [0.30, 0.0, 0.0],   # 6: parked (vx=0) -> 0.0
        [0.30, 0.0, 0.0],   # 7: non-forward bucket -> 0.0
    ])
    is_fwd = torch.tensor([True, True, True, False, False, False, True, False])
    headings = torch.tensor([0.0, math.radians(12.0), -math.radians(12.0), 0.0, 0.0, 0.0, 0.0, 0.0])
    vel_b = torch.tensor([
        [0.30, 0.0, 0.0],
        [0.30, 0.0, 0.0],
        [0.30, 0.0, 0.0],
        [-0.20, 0.0, 0.0],
        [0.0, 0.20, 0.0],
        [0.25, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.30, 0.0, 0.0],
    ])
    term = SimpleNamespace(command=cmd, is_forward_env=is_fwd, start_heading=torch.zeros(n))
    data = SimpleNamespace(
        heading_w=headings,
        root_link_lin_vel_b=vel_b,
        root_link_pos_w=torch.tensor([[0.0, 0.0, 0.115]]).repeat(n, 1),
        projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).repeat(n, 1),
    )
    class _Scene(dict):
        terrain = SimpleNamespace(env_origins=torch.zeros(n, 3))
    env = SimpleNamespace(scene=_Scene(robot=SimpleNamespace(data=data)), command_manager=SimpleNamespace(get_term=lambda _: term))
    sc = terrain_mdp.straight_walk_progress(env, width_deg=12.0)
    assert sc[0].item() == pytest.approx(1.0, abs=1e-5)
    assert 0.0 < sc[1].item() < sc[0].item()
    assert sc[1].item() == pytest.approx(sc[2].item(), abs=1e-5)
    assert (sc[3:] == 0.0).all()


def test_v4_single_factor_mirror_loss_and_contract():
    from mjlab_microduck.tasks.symmetry import SYMMETRY_CFG

    v3, v4 = load_env_cfg(V3), load_env_cfg(V4)
    v3_play, v4_play = load_env_cfg(V3, play=True), load_env_cfg(V4, play=True)
    assert isinstance(v4.commands["twist"], TerrainStraightForwardCommandCfg)
    assert vars(v4.commands["twist"]) == vars(v3.commands["twist"])
    assert not isinstance(v4_play.commands["twist"], TerrainReverseCommandCfg)
    assert set(v4.rewards) == set(v3.rewards)
    assert set(v4_play.rewards) == set(v3_play.rewards)
    for k, term in v3.rewards.items():
        assert v4.rewards[k].weight == term.weight
        assert v4.rewards[k].func is term.func
        assert v4.rewards[k].params == term.params
    rl_v3, rl_v4 = load_rl_cfg(V3), load_rl_cfg(V4)
    assert SYMMETRY_CFG["mirror_loss_coeff"] == 0.5
    assert rl_v3.algorithm.symmetry_cfg["mirror_loss_coeff"] == 0.5
    assert rl_v4.algorithm.symmetry_cfg["mirror_loss_coeff"] == 2.0
    assert rl_v4.algorithm.symmetry_cfg["use_mirror_loss"] is True
    assert rl_v4.algorithm.symmetry_cfg["use_data_augmentation"] is False
    assert rl_v4.experiment_name == "microduck_terrain_walk_v4"
    assert rl_v4.max_iterations == 2000
    bl = load_env_cfg("Mjlab-Velocity-Sym-Rough-V4-Backlash-MicroDuck")
    assert bl.scene.entities["robot"].spec_fn is get_backlash_spec
    act = bl.scene.entities["robot"].articulation.actuators[0]
    assert (act.delay_min_lag, act.delay_max_lag, act.delay_update_period) == (0, 6, 200)


def test_v5_single_factor_level_head_walking_and_contract():
    v4, v5 = load_env_cfg(V4), load_env_cfg(V5)
    v4_play, v5_play = load_env_cfg(V4, play=True), load_env_cfg(V5, play=True)
    assert isinstance(v5.commands["twist"], TerrainStraightForwardCommandCfg)
    assert vars(v5.commands["twist"]) == vars(v4.commands["twist"])
    assert not isinstance(v5_play.commands["twist"], TerrainReverseCommandCfg)
    assert set(v5.rewards) == set(v4.rewards) | {"level_head_walking"}
    assert "level_head_walking" not in v5_play.rewards
    for k, term in v4.rewards.items():
        assert v5.rewards[k].weight == term.weight
        assert v5.rewards[k].func is term.func
        assert v5.rewards[k].params == term.params
    lh = v5.rewards["level_head_walking"]
    assert lh.func is terrain_mdp.level_head_walking_reward and lh.weight == 2.0
    rl_v5 = load_rl_cfg(V5)
    assert rl_v5.algorithm.symmetry_cfg["mirror_loss_coeff"] == 2.0
    assert rl_v5.experiment_name == "microduck_terrain_walk_v5"
    assert rl_v5.max_iterations == 2000
    bl = load_env_cfg("Mjlab-Velocity-Sym-Rough-V5-Backlash-MicroDuck")
    assert bl.scene.entities["robot"].spec_fn is get_backlash_spec
    act = bl.scene.entities["robot"].articulation.actuators[0]
    assert (act.delay_min_lag, act.delay_max_lag, act.delay_update_period) == (0, 6, 200)


def test_level_head_walking_reward_gating():
    import math
    # jaw_soft HOME +X axis is world +Z, so q = (cos(a/2), 0, -sin(a/2), 0) has up_cos = sin(a) -> HOME is a=90 deg -> q=(sqrt(0.5), 0, -sqrt(0.5), 0)
    def head_quat(tilt_deg):
        a = math.radians(90.0 - tilt_deg)
        return [math.cos(a / 2), 0.0, -math.sin(a / 2), 0.0]

    n = 7
    quats = torch.tensor([
        head_quat(0.0),   # 0: level walking +0.30 -> 1.0
        head_quat(12.0),  # 1: 12 deg tilted walking -> strictly < row 0
        head_quat(0.0),   # 2: level standing (cmd=0, v=0) -> 1.0
        head_quat(0.0),   # 3: level downhill (-36mm ground, root_z=0.079) -> 1.0
        head_quat(0.0),   # 4: parked during +0.30 walk -> tiny (~0.018)
        head_quat(0.0),   # 5: non-zero head_pose cmd -> 0.0
        head_quat(0.0),   # 6: fallen trunk (45 deg) -> 0.0
    ]).unsqueeze(1)
    twist = torch.tensor([
        [0.30, 0.0, 0.0],
        [0.30, 0.0, 0.0],
        [0.00, 0.0, 0.0],
        [0.30, 0.0, 0.0],
        [0.30, 0.0, 0.0],
        [0.30, 0.0, 0.0],
        [0.30, 0.0, 0.0],
    ])
    vel_b = torch.tensor([
        [0.30, 0.0, 0.0],
        [0.30, 0.0, 0.0],
        [0.00, 0.0, 0.0],
        [0.30, 0.0, 0.0],
        [0.00, 0.0, 0.0],
        [0.30, 0.0, 0.0],
        [0.30, 0.0, 0.0],
    ])
    head_cmd = torch.zeros(n, 4)
    head_cmd[5, 1] = 0.2
    pos_w = torch.tensor([[0.0, 0.0, 0.115]]).repeat(n, 1)
    pos_w[3, 2] = 0.079
    grav = torch.tensor([[0.0, 0.0, -1.0]]).repeat(n, 1)
    grav[6] = torch.tensor([0.7071, 0.0, -0.7071])

    class _Asset:
        def __init__(self):
            self.data = SimpleNamespace(
                body_link_quat_w=quats,
                root_link_lin_vel_b=vel_b,
                root_link_pos_w=pos_w,
                projected_gravity_b=grav,
            )
        def find_bodies(self, name):
            assert name == "jaw_soft"
            return [0], [name]

    class _Scene(dict):
        terrain = SimpleNamespace(env_origins=torch.zeros(n, 3))

    cmds = {"twist": twist, "head_pose": head_cmd}
    env = SimpleNamespace(
        scene=_Scene(robot=_Asset()),
        command_manager=SimpleNamespace(get_command=lambda k: cmds[k]),
    )
    sc = terrain_mdp.level_head_walking_reward(env)
    assert sc[0].item() == pytest.approx(1.0, abs=1e-5)
    assert 0.2 < sc[1].item() < 0.6
    assert sc[2].item() == pytest.approx(1.0, abs=1e-5)
    assert sc[3].item() == pytest.approx(1.0, abs=1e-5)
    assert sc[4].item() < 0.05
    assert sc[5].item() == 0.0
    assert sc[6].item() == 0.0


def test_v6_single_factor_straight_walk_progress_weight_and_contract():
    v5, v6 = load_env_cfg(V5), load_env_cfg(V6)
    v5_play, v6_play = load_env_cfg(V5, play=True), load_env_cfg(V6, play=True)
    assert isinstance(v6.commands["twist"], TerrainStraightForwardCommandCfg)
    assert vars(v6.commands["twist"]) == vars(v5.commands["twist"])
    assert not isinstance(v6_play.commands["twist"], TerrainReverseCommandCfg)
    assert set(v6.rewards) == set(v5.rewards)
    assert set(v6_play.rewards) == set(v5_play.rewards)
    for k, term in v5.rewards.items():
        assert v6.rewards[k].func is term.func
        assert v6.rewards[k].params == term.params
        if k == "straight_walk_progress":
            assert term.weight == 1.5 and v6.rewards[k].weight == 6.0
        else:
            assert v6.rewards[k].weight == term.weight
    rl_v6 = load_rl_cfg(V6)
    assert rl_v6.algorithm.symmetry_cfg["mirror_loss_coeff"] == 2.0
    assert rl_v6.experiment_name == "microduck_terrain_walk_v6"
    assert rl_v6.max_iterations == 2000
    bl = load_env_cfg("Mjlab-Velocity-Sym-Rough-V6-Backlash-MicroDuck")
    assert bl.scene.entities["robot"].spec_fn is get_backlash_spec
    act = bl.scene.entities["robot"].articulation.actuators[0]
    assert (act.delay_min_lag, act.delay_max_lag, act.delay_update_period) == (0, 6, 200)


def test_v7_only_changes_v5_training_twist():
    v5, v7 = load_env_cfg(V5), load_env_cfg(V7)
    twist = v7.commands["twist"]
    assert isinstance(twist, TerrainLateralCommandCfg)
    assert vars(twist) == dict(vars(v5.commands["twist"]), fraction_per_side=.08)
    assert twist.reverse_fraction == .2
    assert v7.scene.terrain.terrain_generator == v5.scene.terrain.terrain_generator
    assert v7.rewards.keys() == v5.rewards.keys()
    assert v7.rewards["straight_walk_progress"].weight == 1.5
    for name, old in v5.rewards.items():
        new = v7.rewards[name]
        assert (new.func, new.weight, new.params) == (old.func, old.weight, old.params)
    rl = load_rl_cfg(V7)
    assert rl.experiment_name == rl.run_name == "microduck_terrain_walk_v7"
    assert rl.max_iterations == 2000 and rl.algorithm.symmetry_cfg == load_rl_cfg(V5).algorithm.symmetry_cfg
    twin = V7.replace("-MicroDuck", "-Backlash-MicroDuck")
    assert load_env_cfg(twin).scene.entities["robot"].spec_fn is get_backlash_spec
    for task in (V7, twin):
        cfg = load_env_cfg(task)
        assert cfg.commands["twist"] == twist
        assert not isinstance(load_env_cfg(task, play=True).commands["twist"], TerrainReverseCommandCfg)
        act = cfg.scene.entities["robot"].articulation.actuators[0]
        assert (act.delay_min_lag, act.delay_max_lag, act.delay_update_period) == (0, 6, 200)


@pytest.mark.parametrize("field,value", [
    ("fraction_per_side", 0.), ("fraction_per_side", -.01), ("fraction_per_side", .4),
    ("fraction_per_side", float("nan")), ("reverse_fraction", 0.), ("reverse_fraction", .9),
    ("init_velocity_prob", .1),
])
def test_v7_refuses_empty_or_overlapping_command_groups(field, value):
    cfg = load_env_cfg(V7).commands["twist"]
    setattr(cfg, field, value)
    with pytest.raises(ValueError, match="Reserve reverse"):
        cfg.build(None)


def test_v7_disjoint_intervals_and_partial_resets(monkeypatch, capsys):
    # Scramble the IDs to distinguish indices in the draw from indices in the scene.
    n = 13
    order = torch.tensor([7, 6, 5, 10, 12, 9, 1, 2, 3, 4, 8, 11])
    sample = torch.tensor([.199, .20, .279, .28, .359, .36, .23, .23, .30, .30, .28, .20])
    original = torch.tensor([[.1, -.1, .7]] * n)
    original[8] = torch.tensor([0., 0., -.8])
    original[11] = 0.
    cmd = object.__new__(TerrainLateralCommand)
    cmd._env = SimpleNamespace(num_envs=n, device="cpu")
    cmd.cfg = load_env_cfg(V7).commands["twist"]
    cmd.robot = SimpleNamespace(data=SimpleNamespace(heading_w=torch.arange(n).float()))
    cmd.start_heading = torch.full((n,), -1.)
    cmd.vel_command_b = original.clone()
    cmd.vel_command_w = original.clone()
    for i, role in enumerate(("standing", "forward", "world", "heading"), 1):
        setattr(cmd, f"is_{role}_env", torch.arange(n) == i)

    def refill(self, ids):
        self.vel_command_b[ids] = original[ids]
        self.vel_command_w[ids] = original[ids]

    full = torch.cat([torch.tensor([.25]), sample])
    draws = iter((sample, full, torch.ones(n)))
    monkeypatch.setattr(terrain_mdp.VelocityCommandCommandOnly, "_resample_command", refill)
    monkeypatch.setattr(torch, "rand", lambda *args, **kwargs: next(draws))
    cmd._resample_command(order)
    expected = original.clone()
    expected[7] = torch.tensor([-.2, 0., 0.])
    expected[[6, 5]] = torch.tensor([0., .2, 0.])
    expected[[10, 12]] = torch.tensor([0., -.2, 0.])
    for buf in (cmd.vel_command_b, cmd.vel_command_w):
        torch.testing.assert_close(buf, expected)
    assert cmd.start_heading[0] == -1
    torch.testing.assert_close(cmd.start_heading[order], cmd.robot.data.heading_w[order])
    assert not capsys.readouterr().out
    cmd._resample_command(torch.cat([torch.tensor([0]), order]))
    assert cmd.vel_command_b[0, 1] == .20
    cmd._resample_command(torch.arange(n))
    for buf in (cmd.vel_command_b, cmd.vel_command_w):
        torch.testing.assert_close(buf, original)
    out = capsys.readouterr().out
    assert out.count("eligible=7 reverse=1") == 1
    assert out.count("[terrain-v7] first draw n=13 left=3 right=2") == 1


def test_v8_adds_only_supported_lateral_progress_in_training():
    rl = load_rl_cfg(V8)
    assert rl.run_name == rl.experiment_name == "microduck_terrain_walk_v8"
    assert rl.max_iterations == 2000 and rl.algorithm.symmetry_cfg == load_rl_cfg(V7).algorithm.symmetry_cfg
    twin = V8.replace("-MicroDuck", "-Backlash-MicroDuck")
    assert load_env_cfg(twin).scene.entities["robot"].spec_fn is get_backlash_spec
    for task in (V8, twin):
        previous = load_env_cfg(task.replace("-V8-", "-V7-"))
        cfg = load_env_cfg(task)
        assert cfg.commands["twist"] == previous.commands["twist"]
        assert cfg.scene.terrain.terrain_generator == previous.scene.terrain.terrain_generator
        assert cfg.rewards.keys() == previous.rewards.keys() | {"lateral_walk_progress"}
        for key, old in previous.rewards.items():
            new = cfg.rewards[key]
            assert (new.func, new.params, new.weight) == (old.func, old.params, old.weight)
        lateral = cfg.rewards["lateral_walk_progress"]
        assert lateral.func is terrain_mdp.lateral_walk_progress
        assert lateral.params == {"width_deg": 12.0} and lateral.weight == 1.5
        assert "lateral_walk_progress" not in load_env_cfg(task, play=True).rewards
        act = cfg.scene.entities["robot"].articulation.actuators[0]
        assert (act.delay_min_lag, act.delay_max_lag, act.delay_update_period) == (0, 6, 200)


def test_v9_only_halves_side_rehearsal_in_training():
    rl = load_rl_cfg(V9)
    assert rl.run_name == rl.experiment_name == "microduck_terrain_walk_v9"
    assert rl.max_iterations == 2000 and rl.algorithm.symmetry_cfg == load_rl_cfg(V8).algorithm.symmetry_cfg
    twin = V9.replace("-MicroDuck", "-Backlash-MicroDuck")
    assert load_env_cfg(twin).scene.entities["robot"].spec_fn is get_backlash_spec
    for task in (V9, twin):
        previous = task.replace("-V9-", "-V8-")
        cfg, old = load_env_cfg(task), load_env_cfg(previous)
        assert old.commands["twist"].fraction_per_side == .08
        assert vars(cfg.commands["twist"]) == dict(vars(old.commands["twist"]), fraction_per_side=.04)
        assert cfg.commands["twist"].reverse_fraction == .20
        assert cfg.scene.terrain.terrain_generator == old.scene.terrain.terrain_generator
        assert cfg.rewards.keys() == old.rewards.keys()
        for name, before in old.rewards.items():
            after = cfg.rewards[name]
            assert (after.func, after.params, after.weight) == (before.func, before.params, before.weight)
        act = cfg.scene.entities["robot"].articulation.actuators[0]
        assert (act.delay_min_lag, act.delay_max_lag, act.delay_update_period) == (0, 6, 200)
        play = load_env_cfg(task, play=True)
        assert play.commands["twist"] == load_env_cfg(previous, play=True).commands["twist"]
        assert "lateral_walk_progress" not in play.rewards


def test_v9_reuses_the_draw_and_restores_unreserved_movement():
    cmd = object.__new__(TerrainLateralCommand)
    cmd.cfg = load_env_cfg(V9).commands["twist"]
    sample = torch.tensor([.199, .20, .239, .24, .279, .28, .319, .32, .359, .36, .25, .35])
    ids = torch.tensor([5, 1, 7, 3, 6, 4, 2, 0, 11, 8, 10, 9])
    eligible = torch.tensor([True] * 10 + [False] * 2)
    original = torch.tensor([[.11, -.15, .6]] * len(ids))
    cmd.vel_command_b = original.clone()
    cmd.vel_command_w = original.clone()
    cmd._rehearse(ids, eligible, sample, False)
    expected = original.clone()
    expected[5] = torch.tensor([-.2, 0., 0.])
    expected[[3, 6]] = torch.tensor([0., .2, 0.])
    expected[[0, 11]] = torch.tensor([0., -.2, 0.])
    for buf in (cmd.vel_command_b, cmd.vel_command_w):
        torch.testing.assert_close(buf, expected)
    cmd.cfg.fraction_per_side = .081
    with pytest.raises(ValueError, match="Reserve reverse"):
        cmd.cfg.build(None)


def test_v10_retains_v8_commands_and_all_reward_parameters():
    rl = load_rl_cfg(V10)
    assert rl.run_name == rl.experiment_name == "microduck_terrain_walk_v10"
    assert rl.max_iterations == 2000 and rl.algorithm.symmetry_cfg == load_rl_cfg(V8).algorithm.symmetry_cfg
    twin = V10.replace("-MicroDuck", "-Backlash-MicroDuck")
    assert load_env_cfg(twin).scene.entities["robot"].spec_fn is get_backlash_spec
    for task in (V10, twin):
        original = task.replace("-V10-", "-V8-")
        cfg, old = load_env_cfg(task), load_env_cfg(original)
        assert vars(cfg.commands["twist"]) == vars(old.commands["twist"])
        assert cfg.commands["twist"].command_class is TerrainSyncedLateralCommand
        assert old.commands["twist"].command_class is TerrainLateralCommand
        assert cfg.scene.terrain.terrain_generator == old.scene.terrain.terrain_generator
        assert cfg.rewards.keys() == old.rewards.keys()
        for name, before in old.rewards.items():
            after = cfg.rewards[name]
            assert (after.func, after.params, after.weight) == (before.func, before.params, before.weight)
        act = cfg.scene.entities["robot"].articulation.actuators[0]
        assert (act.delay_min_lag, act.delay_max_lag, act.delay_update_period) == (0, 6, 200)
        play = load_env_cfg(task, play=True)
        assert play.commands["twist"] == load_env_cfg(original, play=True).commands["twist"]
        assert "lateral_walk_progress" not in play.rewards


def test_v10_waits_for_forward_and_preserves_unselected_headings(monkeypatch):
    cmd = object.__new__(TerrainSyncedLateralCommand)
    cmd.robot = SimpleNamespace(data=SimpleNamespace(heading_w=torch.full((4,), -2.)))
    cmd.start_heading = torch.tensor([1., 2., 3., 4.])
    cmd._pending_heading = torch.zeros(4, dtype=torch.bool)
    monkeypatch.setattr(TerrainLateralCommand, "_update_command", lambda self: None)
    monkeypatch.setattr(TerrainReverseCommand, "_resample_command", lambda self, ids: None)
    # Newly reset rows still have the previous orientation when the command is drawn.
    cmd._resample_command(torch.tensor([3, 1]))
    cmd._resample_command(torch.tensor([2]))
    torch.testing.assert_close(cmd.start_heading, torch.tensor([1., 2., 3., 4.]))
    cmd.robot.data.heading_w = torch.tensor([-1., -.5, .1, 3.12])
    cmd._update_command()
    expected = torch.tensor([1., -.5, .1, 3.12])
    torch.testing.assert_close(cmd.start_heading, expected)
    assert not cmd._pending_heading.any()
    cmd.robot.data.heading_w.fill_(-3.12)
    cmd._update_command()
    torch.testing.assert_close(cmd.start_heading, expected)
    cmd._resample_command(torch.tensor([0]))
    cmd._update_command()
    expected[0] = -3.12
    torch.testing.assert_close(cmd.start_heading, expected)


def test_v11_changes_only_the_lateral_alignment_in_training():
    rl = load_rl_cfg(V11)
    assert rl.run_name == rl.experiment_name == "microduck_terrain_walk_v11"
    assert rl.max_iterations == 2000 and rl.algorithm.symmetry_cfg == load_rl_cfg(V10).algorithm.symmetry_cfg
    twin = V11.replace("-MicroDuck", "-Backlash-MicroDuck")
    assert load_env_cfg(twin).scene.entities["robot"].spec_fn is get_backlash_spec
    for task in (V11, twin):
        original = task.replace("-V11-", "-V10-")
        cfg, old = load_env_cfg(task), load_env_cfg(original)
        assert vars(cfg.commands["twist"]) == vars(old.commands["twist"])
        assert cfg.commands["twist"].command_class is TerrainRecentLateralCommand
        assert old.commands["twist"].command_class is TerrainSyncedLateralCommand
        assert cfg.scene.terrain.terrain_generator == old.scene.terrain.terrain_generator
        assert cfg.rewards.keys() == old.rewards.keys()
        for name, before in old.rewards.items():
            after = cfg.rewards[name]
            assert (after.func, after.weight) == (before.func, before.weight)
            if name == "lateral_walk_progress":
                assert after.params == dict(before.params, recent_weight=.5)
            else:
                assert after.params == before.params
        act = cfg.scene.entities["robot"].articulation.actuators[0]
        assert (act.delay_min_lag, act.delay_max_lag, act.delay_update_period) == (0, 6, 200)
        play = load_env_cfg(task, play=True)
        assert play.commands["twist"] == load_env_cfg(original, play=True).commands["twist"]
        assert "lateral_walk_progress" not in play.rewards


@pytest.mark.parametrize("backlash", [False, True])
def test_v12_only_changes_training_target_lag_period(backlash):
    def task(name):
        return name.replace("-MicroDuck", "-Backlash-MicroDuck") if backlash else name

    before, after = (load_env_cfg(task(k)) for k in (V11, V12))
    rl = load_rl_cfg(task(V12))
    assert rl.run_name == rl.experiment_name == "microduck_terrain_walk_v12"
    assert rl.max_iterations == 2000 and rl.algorithm.symmetry_cfg == load_rl_cfg(task(V11)).algorithm.symmetry_cfg
    assert after.scene.entities["robot"].spec_fn is (get_backlash_spec if backlash else get_standup_spec)
    old, new = (cfg.scene.entities["robot"].articulation.actuators[0] for cfg in (before, after))
    assert (old.delay_update_period, new.delay_update_period) == (200, 1000)
    assert vars(new) == dict(vars(old), delay_update_period=1000)
    assert new.delay_update_period * after.sim.mujoco.timestep == pytest.approx(5.)
    assert after.commands == before.commands
    assert after.rewards == before.rewards
    assert after.scene.terrain.terrain_generator == before.scene.terrain.terrain_generator
    assert after.observations["actor"].terms["joint_vel"] == before.observations["actor"].terms["joint_vel"]
    previous, play = (load_env_cfg(task(k), play=True) for k in (V11, V12))
    assert play.scene.entities["robot"].articulation.actuators == previous.scene.entities["robot"].articulation.actuators
    assert play.commands == previous.commands and play.rewards == previous.rewards
    assert "lateral_walk_progress" not in play.rewards


def test_v12_guard_preserves_other_timing_contracts():
    cfg = load_env_cfg(V12)
    cfg.sim.mujoco.timestep = .01
    with pytest.raises(ValueError, match="200 Hz"):
        set_terrain_v12_target_period(cfg)
    cfg = load_env_cfg(V12)
    cfg.scene.entities["robot"].articulation.actuators[0].delay_per_env_phase = False
    with pytest.raises(ValueError, match="staggered"):
        set_terrain_v12_target_period(cfg)


def test_v11_window_reads_only_refreshed_rows_at_reset_and_moves_once_per_step(monkeypatch):
    def init(self, cfg, env):
        self.start_heading = torch.zeros(3)
        self._pending_heading = torch.zeros(3, dtype=torch.bool)
        self.robot = SimpleNamespace(data=SimpleNamespace(heading_w=torch.full((3,), -2.)))

    monkeypatch.setattr(TerrainSyncedLateralCommand, "__init__", init)
    monkeypatch.setattr(TerrainLateralCommand, "_update_command", lambda self: None)
    monkeypatch.setattr(TerrainReverseCommand, "_resample_command", lambda self, ids: None)
    with pytest.raises(ValueError, match="50 Hz"):
        TerrainRecentLateralCommand(None, SimpleNamespace(step_dt=.01))
    cmd = TerrainRecentLateralCommand(None, SimpleNamespace(step_dt=.02))
    cmd._resample_command(torch.arange(3))
    cmd.robot.data.heading_w.zero_()
    cmd._update_command()
    for tick in range(1, 116):
        # A reward is read before _update_command(), including the reset step.
        expected = torch.full((3,), max(0, tick-50) * .01)
        if tick > 60:
            expected[1] = max(.60, (tick-50) * .01)
        torch.testing.assert_close(cmd.recent_heading, expected)
        torch.testing.assert_close(cmd.recent_heading, expected)
        if tick == 60:
            cmd._resample_command(torch.tensor([1]))
        cmd.robot.data.heading_w.fill_(tick * .01)
        cmd._update_command()
        assert not cmd._pending_heading.any()
    torch.testing.assert_close(cmd.start_heading, torch.tensor([0., .6, 0.]))


@pytest.mark.parametrize("recent_weight", [0., .5])
def test_lateral_progress_rejects_turning_drift_and_unsupported_motion(recent_weight):
    n = 22
    command = torch.tensor([[0., .2, 0.]]).repeat(n, 1)
    command[[1, 3], 1] = -.2
    command[6:11] = torch.tensor([[0., 0., 0.], [.3, 0., 0.], [-.2, 0., 0.],
                                  [.2, .2, 0.], [0., .2, .1]])
    start = torch.zeros(n)
    start[4] = torch.pi / 2
    heading = start.clone()
    heading[2:4] = torch.deg2rad(torch.tensor([12., -12.]))
    heading[5] = torch.pi
    vel = torch.tensor([[0., .2, 0.]]).repeat(n, 1)
    vel[[1, 3, 5], 1] = -.2
    vel[4] = torch.tensor([-.2, 0., 0.])
    vel[11:14, 1] = torch.tensor([0., -.2, float("nan")])
    vel[20, 0] = .2
    vel[21, 1] = .6
    found = torch.tensor([[1, 0]]).repeat(n, 1)
    found[14] = 0
    pos = torch.tensor([[0., 0., .115]]).repeat(n, 1)
    pos[15, 2] = .05
    gravity = torch.tensor([[0., 0., -1.]]).repeat(n, 1)
    gravity[16, 2] = -.5
    term = SimpleNamespace(command=command, start_heading=start, is_standing_env=torch.arange(n) == 17,
                           is_forward_env=torch.zeros(n, dtype=torch.bool), is_world_env=torch.arange(n) == 18,
                           is_heading_env=torch.arange(n) == 19)
    data = SimpleNamespace(heading_w=heading, root_link_lin_vel_w=vel,
                           root_link_pos_w=pos, projected_gravity_b=gravity)

    class Scene(dict):
        terrain = SimpleNamespace(env_origins=torch.zeros(n, 3))
        sensors = {"feet_ground_contact": SimpleNamespace(data=SimpleNamespace(found=found))}

    env = SimpleNamespace(scene=Scene(robot=SimpleNamespace(data=data)),
                          command_manager=SimpleNamespace(get_term=lambda _: term))
    if recent_weight:
        term.recent_heading = heading.clone()
        term.recent_heading[2:4] = 0.
    score = terrain_mdp.lateral_walk_progress(env, recent_weight=recent_weight)
    assert score.shape == (n,) and torch.isfinite(score).all()
    assert torch.allclose(score[[0, 1, 4]], torch.ones(3))
    assert 0 < score[2] < 1 and score[2] == score[3]
    assert (score[5:20] == 0).all()
    assert (score[20:] < 1.).all()
    with pytest.raises(ValueError):
        terrain_mdp.lateral_walk_progress(env, width_deg=0.)
    if not recent_weight:
        return
    # Both rows still move along their own original side axes. Only the first
    # has stopped turning, so it can receive up to half credit at 60 degrees.
    heading[2:4] = torch.tensor([torch.pi/3, -torch.pi/3])
    term.recent_heading[2] = heading[2] - 2*torch.pi
    old = terrain_mdp.lateral_walk_progress(env)
    new = terrain_mdp.lateral_walk_progress(env, recent_weight=.5)
    assert new[2].item() == pytest.approx(.25, abs=1e-6)
    assert new[3] == old[3] and new[3] < 1e-6
    heading[2] = term.recent_heading[2] = 2.
    assert terrain_mdp.lateral_walk_progress(env, recent_weight=.5)[2] == terrain_mdp.lateral_walk_progress(env)[2]
    for weight in (-.1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            terrain_mdp.lateral_walk_progress(env, recent_weight=weight)


@pytest.mark.parametrize("backlash", [False, True])
def test_v14_adds_only_a_training_turn_cost_to_v11(backlash):
    def task(name):
        return name.replace("-MicroDuck", "-Backlash-MicroDuck") if backlash else name

    before, after = (load_env_cfg(task(k)) for k in (V11, V14))
    assert after.commands == before.commands and after.observations == before.observations
    assert after.scene.terrain.terrain_generator == before.scene.terrain.terrain_generator
    assert after.scene.entities["robot"].spec_fn is (get_backlash_spec if backlash else get_standup_spec)
    old, new = (cfg.scene.entities["robot"].articulation.actuators[0] for cfg in (before, after))
    assert vars(new) == vars(old) and new.immediate_target_stride == 0
    assert (new.delay_min_lag, new.delay_max_lag, new.delay_update_period) == (0, 6, 200)
    assert after.rewards.keys() == before.rewards.keys() | {"lateral_yaw_drift"}
    assert all(after.rewards[k] == v for k, v in before.rewards.items())
    cost = after.rewards["lateral_yaw_drift"]
    assert cost.func is terrain_mdp.lateral_yaw_drift
    assert cost.weight == -.5 and cost.params == {"width_deg": 24.}
    rl = load_rl_cfg(task(V14))
    assert rl.run_name == rl.experiment_name == "microduck_terrain_walk_v14"
    assert rl.max_iterations == 2000 and rl.algorithm.symmetry_cfg == load_rl_cfg(task(V11)).algorithm.symmetry_cfg
    previous, play = (load_env_cfg(task(k), play=True) for k in (V11, V14))
    assert play.commands == previous.commands and play.rewards == previous.rewards
    assert play.scene.entities["robot"].articulation.actuators == previous.scene.entities["robot"].articulation.actuators


@pytest.mark.parametrize("backlash", [False, True])
def test_v15_only_changes_mirror_loss_and_run_identity(backlash):
    def task(name):
        return name.replace("-MicroDuck", "-Backlash-MicroDuck") if backlash else name

    before, after = (load_rl_cfg(task(k)) for k in (V14, V15))
    assert load_runner_cls(task(V15)) is MicroduckOnPolicyRunner
    assert before.algorithm.symmetry_cfg["mirror_loss_coeff"] == 2.0
    assert after.algorithm.symmetry_cfg["use_mirror_loss"] is True
    assert after.algorithm.symmetry_cfg["use_data_augmentation"] is False
    assert after.run_name == after.experiment_name == "microduck_terrain_walk_v15"
    before.run_name = before.experiment_name = after.run_name
    before.algorithm.symmetry_cfg["mirror_loss_coeff"] = 4.0
    assert before == after
    assert load_rl_cfg(task(V14)).algorithm.symmetry_cfg["mirror_loss_coeff"] == 2.0
    for play in (False, True):
        a, b = (load_env_cfg(task(k), play=play) for k in (V14, V15))
        assert a.commands == b.commands and a.observations == b.observations
        assert a.rewards == b.rewards and a.terminations == b.terminations
        assert a.scene.terrain.terrain_generator == b.scene.terrain.terrain_generator
        robot = b.scene.entities["robot"]
        assert robot.spec_fn is (get_backlash_spec if backlash else get_standup_spec)
        assert robot.articulation.actuators == a.scene.entities["robot"].articulation.actuators


@pytest.mark.parametrize("backlash", [False, True])
def test_v16_only_adds_forward_drift_during_training(backlash):
    def task(name):
        return name.replace("-MicroDuck", "-Backlash-MicroDuck") if backlash else name

    before, after = (load_rl_cfg(task(k)) for k in (V15, V16))
    assert load_runner_cls(task(V16)) is MicroduckOnPolicyRunner
    assert after.run_name == after.experiment_name == "microduck_terrain_walk_v16"
    before.run_name = before.experiment_name = after.run_name
    assert before == after
    for play in (False, True):
        a, b = (load_env_cfg(task(k), play=play) for k in (V15, V16))
        assert a.commands == b.commands and a.observations == b.observations
        assert a.terminations == b.terminations
        assert a.scene.terrain.terrain_generator == b.scene.terrain.terrain_generator
        robot = b.scene.entities["robot"]
        assert robot.spec_fn is (get_backlash_spec if backlash else get_standup_spec)
        assert robot.articulation.actuators == a.scene.entities["robot"].articulation.actuators
        if not play:
            cost = b.rewards.pop("forward_yaw_drift")
            assert cost.func is terrain_mdp.forward_yaw_drift
            assert cost.weight == -.5 and cost.params == {"width_deg": 18.}
        assert a.rewards == b.rewards and "forward_yaw_drift" not in a.rewards


@pytest.mark.parametrize("backlash", [False, True])
def test_v17_isolates_forward_heading_reference(backlash):
    def task(name):
        return name.replace("-MicroDuck", "-Backlash-MicroDuck") if backlash else name

    old, new = (load_rl_cfg(task(k)) for k in (V16, V17))
    assert load_runner_cls(task(V17)) is MicroduckOnPolicyRunner
    assert new.run_name == new.experiment_name == "microduck_terrain_walk_v17"
    old.run_name = old.experiment_name = new.run_name
    assert old == new
    for play in (False, True):
        a, b = (load_env_cfg(task(k), play=play) for k in (V16, V17))
        assert a.commands == b.commands and a.observations == b.observations
        assert a.terminations == b.terminations
        assert a.scene.terrain.terrain_generator == b.scene.terrain.terrain_generator
        assert b.scene.entities["robot"].articulation.actuators == a.scene.entities["robot"].articulation.actuators
        if not play:
            cost = b.rewards.pop("forward_heading_error")
            assert cost.params.pop("from_command_start") is True
            assert cost == a.rewards.pop("forward_yaw_drift")
        assert a.rewards == b.rewards
        assert not {"forward_yaw_drift", "forward_heading_error"}.intersection(b.rewards)


def test_v17_charges_steady_diagonal_but_releases_after_realignment_or_resample():
    degrees = lambda values: torch.deg2rad(torch.tensor(values, dtype=torch.float32))
    yaw = degrees([20, -20, 0, 179, 25, 20])
    term = SimpleNamespace(command=torch.tensor([[.30, 0., 0.]]).repeat(6, 1),
                           recent_heading=degrees([20, -20, 20, 179, 25, 20]),
                           start_heading=degrees([0, 0, 0, -179, 25, 0]),
                           is_standing_env=torch.zeros(6, dtype=torch.bool),
                           is_forward_env=torch.ones(6, dtype=torch.bool),
                           is_heading_env=torch.zeros(6, dtype=torch.bool),
                           is_world_env=torch.zeros(6, dtype=torch.bool))
    robot = SimpleNamespace(data=SimpleNamespace(heading_w=yaw))
    env = SimpleNamespace(scene={"robot": robot}, command_manager=SimpleNamespace(get_term=lambda _: term))
    fn = terrain_mdp.forward_yaw_drift
    old = fn(env)
    new = fn(env, from_command_start=True)
    assert old[0] == old[1] == 0 and new[0] == new[1] > .6
    assert old[2] > .6 and new[2] == new[4] == 0 and 0 < new[3] < .02
    term.start_heading[0] = yaw[0]
    reset = fn(env, from_command_start=True)
    assert reset[0] == 0 and torch.equal(reset[1:], new[1:])
    for command in ([.2, 0., 0.], [0., 0., 0.], [-.2, 0., 0.], [0., .2, 0.],
                    [.3, 0., .2], [.3, -.1, 0.]):
        term.command[5] = torch.tensor(command)
        assert fn(env, from_command_start=True)[5] == 0
    term.command[5] = torch.tensor([.30, 0., 0.])
    for field in ("is_standing_env", "is_heading_env", "is_world_env", "is_forward_env"):
        getattr(term, field)[5].logical_not_()
        assert fn(env, from_command_start=True)[5] == 0
        getattr(term, field)[5].logical_not_()


def test_v16_yaw_cost_charges_both_directions_even_before_forward_motion():
    n = 19
    command = torch.tensor([[.30, 0., 0.]]).repeat(n, 1)
    command[1, 0] = .25
    command[7:13] = torch.tensor([[0., 0., 0.], [.249, 0., 0.], [-.2, 0., 0.],
                                   [0., -.2, 0.], [.3, .2, 0.], [.3, 0., -.1]])
    command[17, 1] = 1e-4
    command[18, 2] = -1e-4
    yaw = torch.deg2rad(torch.full((n,), 18.))
    yaw[:7] = torch.deg2rad(torch.tensor([0., 18., -18., 179., -179., 180., float("nan")]))
    recent = torch.zeros(n)
    recent[3:5] = torch.deg2rad(torch.tensor([-179., 179.]))
    idx = torch.arange(n)
    term = SimpleNamespace(command=command, recent_heading=recent, is_standing_env=idx == 13,
                           is_forward_env=idx != 14, is_heading_env=idx == 15, is_world_env=idx == 16)
    robot = SimpleNamespace(data=SimpleNamespace(heading_w=yaw))
    env = SimpleNamespace(scene={"robot": robot}, command_manager=SimpleNamespace(get_term=lambda _: term))
    cost = terrain_mdp.forward_yaw_drift(env)
    assert torch.isfinite(cost).all() and (cost >= 0).all() and (cost <= 1).all()
    assert cost[0] == 0 and cost[1] == cost[2] and cost[1].item() == pytest.approx(1 - np.exp(-1))
    assert cost[3] == cost[4] and 0 < cost[3] < .02
    assert cost[5] > .99 and cost[6] == 1 and (cost[7:] == 0).all()
    assert torch.equal(cost, terrain_mdp.forward_yaw_drift(env))
    recent[1] = yaw[1]
    assert terrain_mdp.forward_yaw_drift(env)[1] == 0
    for width in (0., -1., 91., float("nan")):
        with pytest.raises(ValueError, match="yaw width"):
            terrain_mdp.forward_yaw_drift(env, width_deg=width)


def test_v14_turn_cost_is_symmetric_periodic_and_only_for_side_rehearsal():
    n = 17
    command = torch.tensor([[0., .20, 0.]]).repeat(n, 1)
    command[[2, 4], 1] = -.20
    command[7:12] = torch.tensor([[0., 0., 0.], [.3, 0., 0.], [-.2, 0., 0.],
                                  [.2, .2, 0.], [0., .2, .1]])
    command[16, 1] = .19
    yaw = torch.deg2rad(torch.full((n,), 24.))
    yaw[:7] = torch.deg2rad(torch.tensor([0., 24., -24., -179., 179., 180., float("nan")]))
    recent = torch.zeros(n)
    recent[3:5] = torch.deg2rad(torch.tensor([179., -179.]))
    term = SimpleNamespace(command=command, recent_heading=recent, is_standing_env=torch.arange(n) == 12,
                           is_forward_env=torch.arange(n) == 13, is_heading_env=torch.arange(n) == 14,
                           is_world_env=torch.arange(n) == 15)
    robot = SimpleNamespace(data=SimpleNamespace(heading_w=yaw))
    env = SimpleNamespace(scene={"robot": robot}, command_manager=SimpleNamespace(get_term=lambda _: term))
    cost = terrain_mdp.lateral_yaw_drift(env)
    assert torch.isfinite(cost).all() and (cost >= 0).all() and (cost <= 1).all()
    assert cost[0] == 0 and cost[1] == cost[2] and cost[1].item() == pytest.approx(1 - np.exp(-1))
    assert cost[3] == cost[4] and 0 < cost[3] < .01
    assert cost[5] > .99 and cost[6] == 1 and (cost[7:] == 0).all()
    assert torch.equal(cost, terrain_mdp.lateral_yaw_drift(env))
    # An old heading changes the cost even with the same current orientation.
    term.start_heading = recent.clone()
    recent[1] = yaw[1]
    assert terrain_mdp.lateral_yaw_drift(env)[1] == 0
    mixed = terrain_mdp.lateral_yaw_drift(env, onset_weight=.5)
    assert mixed[1] == .5 * cost[1] and torch.equal(mixed[2:], cost[2:])
    term.start_heading[1] = yaw[1]
    assert terrain_mdp.lateral_yaw_drift(env, onset_weight=.5)[1] == 0
    for bad in (-.01, 1.01, float("nan")):
        with pytest.raises(ValueError, match="onset weight"):
            terrain_mdp.lateral_yaw_drift(env, onset_weight=bad)
    for width in (0., -1., 91., float("nan")):
        with pytest.raises(ValueError, match="yaw width"):
            terrain_mdp.lateral_yaw_drift(env, width_deg=width)


@pytest.mark.parametrize("backlash", [False, True])
@pytest.mark.parametrize("baseline,variant,stride", [(V11, V13, 8), (V22, V23, 8), (V22, V24, 16)])
def test_target_mix_is_training_only(backlash, baseline, variant, stride):
    def task(name):
        return name.replace("-MicroDuck", "-Backlash-MicroDuck") if backlash else name

    before, after = (load_env_cfg(task(k)) for k in (baseline, variant))
    old, new = (cfg.scene.entities["robot"].articulation.actuators[0] for cfg in (before, after))
    assert old.immediate_target_stride == 0
    assert type(new) is type(old) and vars(new) == dict(vars(old), immediate_target_stride=stride)
    assert after.commands == before.commands and after.rewards == before.rewards
    assert after.observations == before.observations
    assert after.metrics == before.metrics and after.terminations == before.terminations
    assert after.actions == before.actions and load_runner_cls(task(variant)) is MicroduckOnPolicyRunner
    assert after.scene.terrain.terrain_generator == before.scene.terrain.terrain_generator
    rl = load_rl_cfg(task(variant))
    assert rl.run_name == rl.experiment_name == "microduck_terrain_walk_" + variant.split("-")[-2].lower()
    assert rl.max_iterations == 2000 and rl.algorithm.symmetry_cfg == load_rl_cfg(task(baseline)).algorithm.symmetry_cfg
    previous, play = (load_env_cfg(task(k), play=True) for k in (baseline, variant))
    assert play.scene.entities["robot"].articulation.actuators == previous.scene.entities["robot"].articulation.actuators
    assert play.scene.entities["robot"].articulation.actuators[0].immediate_target_stride == 0
    assert play.commands == previous.commands and play.rewards == previous.rewards


@pytest.mark.parametrize("stride", [0, 8])
def test_mixed_bam_delivers_only_selected_position_targets(monkeypatch, stride):
    from bam.mjlab import BamActuator
    from mjlab.actuator.actuator import ActuatorCmd
    from mjlab_microduck.actuator.friction_dr_bam import FrictionDRBamActuator

    drive = object.__new__(FrictionDRBamActuator)
    drive.cfg = SimpleNamespace(immediate_target_stride=stride)
    rows = torch.arange(17) % 8 == 0
    if stride:
        drive._immediate_rows = rows[:, None]
    seen = []
    def delayed(self, cmd):
        seen.append(cmd)
        return ActuatorCmd(-cmd.position_target, cmd.velocity_target, cmd.effort_target, cmd.pos, cmd.vel)
    monkeypatch.setattr(BamActuator, "apply_delay", delayed)
    for i in range(3):
        cmd = ActuatorCmd(*(torch.full((17, 14), float(i + j + 1)) for j in range(5)))
        got = drive.apply_delay(cmd)
        assert seen[-1] is cmd and len(seen) == i + 1
        expected = -cmd.position_target
        if stride:
            expected[rows] = cmd.position_target[rows]
        assert torch.equal(got.position_target, expected)
        assert got.pos is cmd.pos and got.vel is cmd.vel
        assert got.velocity_target is cmd.velocity_target and got.effort_target is cmd.effort_target


@pytest.mark.parametrize("backlash", [False, True])
def test_v18_preserves_task_and_adds_a_single_imu_clock(backlash):
    def task(name):
        return name.replace("-MicroDuck", "-Backlash-MicroDuck") if backlash else name

    old, new = (load_rl_cfg(task(v)) for v in (V17, V18))
    assert load_runner_cls(task(V18)) is MicroduckOnPolicyRunner
    assert new.run_name == new.experiment_name == "microduck_terrain_walk_v18"
    old.run_name = old.experiment_name = new.run_name
    assert old == new
    for play in (False, True):
        a, b = (load_env_cfg(task(v), play=play) for v in (V17, V18))
        assert b.commands["twist"].command_class is TerrainHeadingCommand
        assert b.metrics.pop("heading_imu_abs_rad").per_substep
        if not play:
            assert not b.metrics.pop("heading_correction_abs").per_substep
        assert b.metrics == a.metrics and b.observations == a.observations and b.rewards == a.rewards
        assert b.scene.entities["robot"].articulation.actuators == a.scene.entities["robot"].articulation.actuators
        assert b.scene.terrain.terrain_generator == a.scene.terrain.terrain_generator
        assert b.terminations["nan_state"].params == a.terminations["nan_state"].params
        for k, v in vars(a.commands["twist"]).items():
            assert getattr(b.commands["twist"], k) == v


def test_heading_feedback_releases_on_turn_side_stop_and_replacement():
    from mjlab_microduck.heading_feedback import ForwardHeading
    h = ForwardHeading()
    forward = [.3, 0., 0.]
    up = np.array([.6, .8])
    for sign in (1, -1):
        for change in ([.3, 0., -.01], [.3, .1, 0.], [-.3, 0., 0.], [.2, 0., 0.],
                       [0., 0., 0.], [.35, 0., 0.]):
            h.reset()
            values = []
            for _ in range(10):
                values.append(h.request(forward))
                for _ in range(4):
                    h.sample(sign * 5 * up, up)
            assert values[:2] == [0., 0.] and values[-1] == pytest.approx(-.6 * sign)
            assert h.angle == pytest.approx(.9 * sign)
            assert h.request(change) == change[2] and h.angle == h.delayed == 0.
    h.reset()
    h.request(forward)
    with pytest.raises(ValueError, match="200 Hz"):
        h.request(forward)
    h.request(forward)
    with pytest.raises(ValueError, match="sample"):
        h.sample(up * np.nan, up)
    assert h.request(forward) == 0.
    with pytest.raises(ValueError, match="twist"):
        h.request([.30, np.nan, 0.])


def test_feedback_same_as_simulation_and_partial_reset(monkeypatch):
    from mjlab_microduck.heading_feedback import ForwardHeading
    n = 10

    def setup(self, cfg, env):
        self._env = env
        self.vel_command_b = torch.tensor([[.3, 0., 0.]] * n)
        self.vel_command_b[3:7] = torch.tensor([[.3, 0., .2], [-.3, 0., 0.],
                                              [.3, .01, 0.], [.2, 0., 0.]])
        self.start_heading = torch.zeros(n)
        self._pending_heading = torch.ones(n, dtype=torch.bool)
        self.is_forward_env = torch.arange(n) < 9
        self.is_standing_env = torch.arange(n) == 7
        self.is_world_env = torch.arange(n) == 8
        self.is_heading_env = torch.zeros(n, dtype=torch.bool)

    monkeypatch.setattr(TerrainRecentLateralCommand, "__init__", setup)
    monkeypatch.setattr(TerrainRecentLateralCommand, "_update_command",
                        lambda self: self._pending_heading.zero_())
    model = SimpleNamespace(sensor=lambda name: SimpleNamespace(adr=[0]),
                            body=lambda name: SimpleNamespace(id=0))
    env = SimpleNamespace(sim=SimpleNamespace(mj_model=model), physics_dt=.005,
                          cfg=SimpleNamespace(decimation=4), device="cpu", num_envs=n)
    term = TerrainHeadingCommand(None, env)
    data = SimpleNamespace(sensordata=torch.zeros(n, 3), xmat=torch.eye(3).repeat(n, 1, 1, 1))
    data.sensordata[:3, 2] = torch.tensor([3., -3., 3.])
    term._update_command()
    assert term.active.tolist() == [True]*3 + [False]*7
    intent = term.requested_twist.clone()
    refs = [ForwardHeading() for _ in range(3)]
    for tick in range(30):
        if tick == 7:
            term._pending_heading[2] = True
            refs[2].reset()
        term._update_command()
        assert torch.equal(term.requested_twist, intent)
        assert torch.equal(term.command[3:], intent[3:])
        assert torch.equal(terrain_mdp._straight_forward_command(term)[:3], torch.ones(3, dtype=torch.bool))
        for i, ref in enumerate(refs):
            assert term.command[i, 2].item() == pytest.approx(ref.request(intent[i].numpy()), abs=1.e-6)
        if tick == 7:
            assert term.command[2, 2] == 0 and term.command[1, 2] > 0
        for _ in range(4):
            term.sample(data)
            for i, ref in enumerate(refs):
                ref.sample(data.sensordata[i, 1:].numpy(), data.xmat[i, 0, 2, 1:].numpy())
        term._update_command()
    data.sensordata[1, 2] = float("nan")
    term.sample(data)
    assert term.bad_imu.nonzero().tolist() == [[1]] and term.angle.isfinite().all()
    with pytest.raises(RuntimeError, match="Incomplete"):
        term._update_command()


def test_report_first_unstable_field_before_reset(capsys):
    from mjlab_microduck.tasks.microduck_terrain_env_cfg import _v18_numerical_fault
    fields = ("joint_pos", "joint_vel", "root_link_pos_w", "root_link_quat_w",
              "root_link_lin_vel_w", "root_link_ang_vel_w")
    d = SimpleNamespace(**{k: torch.zeros(2, 4) for k in fields})
    d.joint_vel[1, 2] = float("inf")
    term = SimpleNamespace(bad_imu=torch.zeros(2, dtype=torch.bool), _reported_fault=False)
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=d)}, common_step_counter=17,
                          command_manager=SimpleNamespace(get_term=lambda _: term))
    for _ in range(2):
        assert _v18_numerical_fault(env).tolist() == [False, True]
    msg = capsys.readouterr().out
    assert msg.count("nonfinite") == 1 and "step=17 row=1" in msg and "'joint_vel': [[2]]" in msg
    d.joint_vel.zero_()
    term.bad_imu[0] = True
    assert _v18_numerical_fault(env).tolist() == [True, False]


def test_heading_signal_uses_physical_steps_before_episode_end(capsys):
    import json
    from mjlab_microduck.tasks.microduck_terrain_env_cfg import _heading_audit, _V18_REWARDS

    flags = torch.zeros(3, dtype=torch.bool)
    term = SimpleNamespace(command=torch.tensor([[0., .20, 0.], [.30, 0., .30], [-.20, 0., 0.]]),
                           is_standing_env=flags, is_world_env=flags, is_heading_env=flags,
                           is_forward_env=torch.tensor([False, True, False]), correction=torch.zeros(3))
    term.active = term.is_forward_env
    table = torch.tensor([[-.1, 0., .3, 0., .01], [0., -.5, 0., .6, .01], [0., 0., 0., 0., .01]])
    env = SimpleNamespace(device="cpu", num_envs=3, reset_buf=flags,
                          command_manager=SimpleNamespace(get_term=lambda _: term),
                          reward_manager=SimpleNamespace(active_terms=_V18_REWARDS, _step_reward=table))
    for tick in range(121):
        term._ticks = tick
        if tick == 119:
            table[2, 0] = 0.01
        _heading_audit(env)
    line, = capsys.readouterr().out.splitlines()
    result = json.loads(line.split("step_rewards ", 1)[1])
    assert result["samples"] == 360 and result["side_ended"] == 0
    assert result["side"] == result["lateral_walk_progress"] == 120
    assert result["invalid"] == 1 and result["forward_heading_error"] == 120


def test_v19_changes_only_level_head_walking_weight_from_v18():
    for backlash in (False, True):
        task = lambda v: v.replace("-MicroDuck", "-Backlash-MicroDuck") if backlash else v
        old_rl, new_rl = load_rl_cfg(task(V18)), load_rl_cfg(task(V19))
        assert load_runner_cls(task(V19)) is MicroduckOnPolicyRunner
        assert new_rl.experiment_name == new_rl.run_name == "microduck_terrain_walk_v19"
        assert new_rl.algorithm.symmetry_cfg["mirror_loss_coeff"] == 4.0
        for play in (False, True):
            a, b = load_env_cfg(task(V18), play=play), load_env_cfg(task(V19), play=play)
            assert a.rewards.keys() == b.rewards.keys()
            assert a.commands["twist"].command_class is b.commands["twist"].command_class
            for k in a.rewards:
                if not play and k == "level_head_walking":
                    assert a.rewards[k].weight == 2.0 and b.rewards[k].weight == 4.0
                    assert a.rewards[k].params == b.rewards[k].params
                else:
                    assert a.rewards[k].weight == b.rewards[k].weight
                    assert a.rewards[k].params == b.rewards[k].params
            act_a, = a.scene.entities["robot"].articulation.actuators
            act_b, = b.scene.entities["robot"].articulation.actuators
            assert (act_a.delay_min_lag, act_a.delay_max_lag, act_a.delay_update_period) == (
                act_b.delay_min_lag, act_b.delay_max_lag, act_b.delay_update_period)


@pytest.mark.parametrize("backlash", [False, True])
def test_v20_only_charges_cross_track_during_training(backlash):
    from mjlab_microduck.tasks.microduck_terrain_env_cfg import _cross_track_audit

    def task(name):
        return name.replace("-MicroDuck", "-Backlash-MicroDuck") if backlash else name

    old, new = (load_rl_cfg(task(v)) for v in (V19, V20))
    assert load_runner_cls(task(V20)) is MicroduckOnPolicyRunner
    assert new.run_name == new.experiment_name == "microduck_terrain_walk_v20"
    old.run_name = old.experiment_name = new.run_name
    assert old == new
    for play in (False, True):
        a, b = (load_env_cfg(task(v), play=play) for v in (V19, V20))
        assert a.observations == b.observations and a.terminations == b.terminations
        assert a.scene.terrain.terrain_generator == b.scene.terrain.terrain_generator
        robot = b.scene.entities["robot"]
        assert robot.spec_fn is (get_backlash_spec if backlash else get_standup_spec)
        assert robot.articulation.actuators == a.scene.entities["robot"].articulation.actuators
        if not play:
            assert b.commands["twist"].command_class is TerrainCrossTrackCommand
            assert vars(b.commands.pop("twist")) == vars(a.commands.pop("twist"))
            cost = b.rewards.pop("forward_cross_track")
            assert cost.func is terrain_mdp.forward_cross_track
            assert cost.weight == -.35 and cost.params == {"width_m": .18}
            assert b.metrics["heading_correction_abs"].func is _cross_track_audit
            assert not b.metrics.pop("heading_correction_abs").per_substep
            a.metrics.pop("heading_correction_abs")
        assert a.commands == b.commands and a.metrics == b.metrics
        assert a.rewards == b.rewards and "forward_cross_track" not in a.rewards


@pytest.fixture
def cross_track_env(monkeypatch):
    n = 12
    robot = SimpleNamespace(data=SimpleNamespace(root_link_pos_w=torch.zeros(n, 3),
                                                 heading_w=torch.zeros(n)))

    def init(self, cfg, env):
        self._env = env
        self.robot = robot
        self.start_heading = torch.zeros(n)
        self._pending_heading = torch.zeros(n, dtype=torch.bool)
        self.vel_command_b = torch.tensor([[.3, 0., 0.]] * n)
        self.vel_command_b[2:8] = torch.tensor([[.25, 0., 0.], [.2, 0., 0.], [0., 0., 0.],
                                               [-.3, 0., 0.], [.3, .01, 0.], [.3, 0., .01]])
        self.is_standing_env = torch.arange(n) == 8
        self.is_world_env = torch.arange(n) == 9
        self.is_heading_env = torch.arange(n) == 10
        self.is_forward_env = torch.arange(n) != 11

    monkeypatch.setattr(TerrainSyncedLateralCommand, "__init__", init)
    monkeypatch.setattr(TerrainLateralCommand, "_update_command", lambda self: None)
    model = SimpleNamespace(sensor=lambda name: SimpleNamespace(adr=[0]),
                            body=lambda name: SimpleNamespace(id=0))
    env = SimpleNamespace(sim=SimpleNamespace(mj_model=model), physics_dt=.005, step_dt=.02,
                          cfg=SimpleNamespace(decimation=4), device="cpu", num_envs=n,
                          scene={"robot": robot}, reset_buf=torch.zeros(n, dtype=torch.bool))
    term = TerrainCrossTrackCommand(None, env)
    env.command_manager = SimpleNamespace(get_term=lambda _: term)
    term._on_new_twist(torch.arange(n))
    robot.data.root_link_pos_w[:, :2] = torch.tensor([1., -2.])
    robot.data.heading_w[2] = torch.pi/2
    term._update_command()
    return env, term, robot.data


def test_v20_cross_track_is_command_relative_and_reset_is_local(cross_track_env):
    env, term, data = cross_track_env
    fn = terrain_mdp.forward_cross_track
    assert term.active.tolist() == [True]*3 + [False]*9
    assert not fn(env).any()
    data.root_link_pos_w[:, 1] += .18
    data.root_link_pos_w[1, 1] -= .36
    data.root_link_pos_w[0, 0] += 1.5
    data.root_link_pos_w[2, 0] += .18
    data.heading_w.fill_(1.)  # Turning now cannot rotate the reference.
    term.delayed[1] = .5
    term._samples = 4
    term._update_command()
    assert term.command[1, 2] < 0 and term.requested_twist[1, 2] == 0
    cost = fn(env)
    torch.testing.assert_close(cost[:3], torch.full_like(cost[:3], 1.-np.exp(-1.)))
    assert not cost[3:].any() and torch.equal(cost, fn(env))
    term._on_new_twist(torch.tensor([1]))
    assert torch.equal(cost, fn(env))
    data.root_link_pos_w[1, :2] = torch.tensor([-4., 3.])
    data.heading_w[1] = -.7
    term._update_command()  # Refreshed pose on a same-speed replacement.
    assert term.start_heading[1] == pytest.approx(-.7)
    assert torch.equal(term.start_xy[1], data.root_link_pos_w[1, :2])
    cost[1] = 0.
    assert torch.equal(fn(env), cost)
    data.root_link_pos_w[0, 1] = float("nan")
    data.root_link_pos_w[1, 0] = float("inf")
    term.start_heading[2] = float("nan")
    assert fn(env).tolist() == [1.]*3 + [0.]*9
    for width in (0., -1., float("inf"), float("nan")):
        with pytest.raises(ValueError, match="cross-track"):
            fn(env, width)


def test_v20_proof_observes_actual_weighted_values_once(cross_track_env, capsys):
    from mjlab_microduck.tasks.microduck_terrain_env_cfg import _cross_track_audit, _V18_REWARDS
    env, term, data = cross_track_env
    data.root_link_pos_w[:, 1] += .18
    data.root_link_pos_w[2, 0] -= .18
    names = ("forward_cross_track", *_V18_REWARDS)
    table = torch.zeros(env.num_envs, len(names))
    table[:, 0] = -.35 * terrain_mdp.forward_cross_track(env)
    cfg = load_env_cfg(V20).rewards["forward_cross_track"]
    env.reward_manager = SimpleNamespace(active_terms=names, _step_reward=table, get_term_cfg=lambda _: cfg)
    for tick in range(121):
        term._ticks = tick
        if tick == 119:
            table[:5, 0] = torch.tensor([.01, -.36, -.01, -.04, float("nan")])
        assert torch.equal(_cross_track_audit(env), term.correction.abs())
    old, proof = capsys.readouterr().out.splitlines()
    assert old.startswith("[terrain-v18] step_rewards ")
    assert proof == ("[terrain-v20] cross_track width_m=0.18 weight=-0.35 samples=1440"
                     " eligible=360 nonzero=362 invalid=5")
    term._ticks = 0
    cfg.weight = .35
    with pytest.raises(ValueError, match="cross-track configuration"):
        _cross_track_audit(env)


@pytest.mark.parametrize("backlash", [False, True])
def test_v21_only_changes_side_reference_in_training(backlash):
    from mjlab_microduck.tasks.microduck_terrain_env_cfg import _side_reference_audit

    def task(name):
        return name.replace("-MicroDuck", "-Backlash-MicroDuck") if backlash else name

    old, new = (load_rl_cfg(task(v)) for v in (V20, V21))
    assert load_runner_cls(task(V21)) is MicroduckOnPolicyRunner
    assert new.run_name == new.experiment_name == "microduck_terrain_walk_v21"
    old.run_name = old.experiment_name = new.run_name
    assert old == new
    for play in (False, True):
        a, b = (load_env_cfg(task(v), play=play) for v in (V20, V21))
        assert a.observations == b.observations and a.terminations == b.terminations
        assert a.scene.terrain.terrain_generator == b.scene.terrain.terrain_generator
        assert a.commands == b.commands and a.actions == b.actions
        robot = b.scene.entities["robot"]
        assert robot.spec_fn is (get_backlash_spec if backlash else get_standup_spec)
        assert robot.articulation.actuators == a.scene.entities["robot"].articulation.actuators
        if not play:
            assert b.rewards["lateral_yaw_drift"].params.pop("onset_weight") == .5
            assert b.metrics["heading_correction_abs"].func is _side_reference_audit
            b.metrics["heading_correction_abs"].func = a.metrics["heading_correction_abs"].func
        assert a.rewards == b.rewards and a.metrics == b.metrics


@pytest.mark.parametrize("backlash", [False, True])
def test_v22_only_scales_v19_lateral_progress(backlash):
    from mjlab_microduck.tasks.microduck_terrain_env_cfg import _lateral_progress_audit

    def task(name):
        return name.replace("-MicroDuck", "-Backlash-MicroDuck") if backlash else name

    old, new = (load_rl_cfg(task(v)) for v in (V19, V22))
    assert load_runner_cls(task(V22)) is MicroduckOnPolicyRunner
    assert new.run_name == new.experiment_name == "microduck_terrain_walk_v22"
    old.run_name = old.experiment_name = new.run_name
    assert old == new
    for play in (False, True):
        a, b = (load_env_cfg(task(v), play=play) for v in (V19, V22))
        assert a.observations == b.observations and a.terminations == b.terminations
        assert a.scene.terrain.terrain_generator == b.scene.terrain.terrain_generator
        assert a.commands == b.commands and a.actions == b.actions
        robot = b.scene.entities["robot"]
        assert robot.spec_fn is (get_backlash_spec if backlash else get_standup_spec)
        assert robot.articulation.actuators == a.scene.entities["robot"].articulation.actuators
        if not play:
            assert a.rewards["lateral_walk_progress"].weight == 1.5
            assert b.rewards["lateral_walk_progress"].weight == 3.
            b.rewards["lateral_walk_progress"].weight = 1.5
            assert b.metrics["heading_correction_abs"].func is _lateral_progress_audit
            b.metrics["heading_correction_abs"].func = a.metrics["heading_correction_abs"].func
        assert a.rewards == b.rewards and a.metrics == b.metrics


@pytest.mark.parametrize("backlash", [False, True])
def test_v25_only_disables_imu_heading_feedback_in_training(backlash):
    def task(name):
        return name.replace("-MicroDuck", "-Backlash-MicroDuck") if backlash else name

    old, new = (load_rl_cfg(task(v)) for v in (V24, V25))
    assert load_runner_cls(task(V25)) is MicroduckOnPolicyRunner
    assert new.run_name == new.experiment_name == "microduck_terrain_walk_v25"
    old.run_name = old.experiment_name = new.run_name
    assert old == new
    for play in (False, True):
        a, b = (load_env_cfg(task(v), play=play) for v in (V24, V25))
        assert a.observations == b.observations and a.terminations == b.terminations
        assert a.scene.terrain.terrain_generator == b.scene.terrain.terrain_generator
        assert a.rewards == b.rewards and a.metrics == b.metrics and a.actions == b.actions
        robot = b.scene.entities["robot"]
        assert robot.spec_fn is (get_backlash_spec if backlash else get_standup_spec)
        assert robot.articulation.actuators == a.scene.entities["robot"].articulation.actuators
        if not play:
            assert a.commands["twist"].command_class is TerrainHeadingCommand
            assert b.commands["twist"].command_class is TerrainUnassistedHeadingCommand
            assert vars(a.commands["twist"]) == vars(b.commands["twist"])
        else:
            assert a.commands == b.commands


def test_v26_lateral_only_immediate_targets_and_v22_parity():
    from unittest.mock import patch
    import torch
    from mjlab.actuator.actuator import ActuatorCmd
    from mjlab.tasks.registry import load_env_cfg
    from mjlab_microduck.actuator.friction_dr_bam import FrictionDRBamActuator, FrictionDRBamActuatorCfg
    from mjlab_microduck.tasks.microduck_terrain_env_cfg import (
        MicroduckTerrainV22RlCfg,
        MicroduckTerrainV26RlCfg,
        TerrainLateralImmediateHeadingCommandCfg,
        make_microduck_terrain_v22_env_cfg,
        make_microduck_terrain_v26_env_cfg,
    )

    v22 = make_microduck_terrain_v22_env_cfg()
    v26 = make_microduck_terrain_v26_env_cfg()
    v26_play = make_microduck_terrain_v26_env_cfg(play=True)
    v26_bl = load_env_cfg("Mjlab-Velocity-Sym-Rough-V26-Backlash-MicroDuck")
    v26_bl_play = load_env_cfg("Mjlab-Velocity-Sym-Rough-V26-Backlash-MicroDuck", play=True)

    assert isinstance(v26.commands["twist"], TerrainLateralImmediateHeadingCommandCfg)
    assert v26.rewards.keys() == v22.rewards.keys()
    assert v26.rewards["level_head_walking"].weight == 4.0
    assert v26.rewards["lateral_walk_progress"].weight == 3.0
    assert v26.rewards["straight_walk_progress"].weight == 1.5
    assert MicroduckTerrainV26RlCfg.algorithm.symmetry_cfg["mirror_loss_coeff"] == 4.0
    assert MicroduckTerrainV26RlCfg.experiment_name == "microduck_terrain_walk_v26"
    assert MicroduckTerrainV22RlCfg.algorithm.symmetry_cfg["mirror_loss_coeff"] == 4.0

    for cfg in (v26, v26_bl):
        act, = cfg.scene.entities["robot"].articulation.actuators
        assert act.immediate_target_stride == 2
        assert act.immediate_target_lateral_only is True
        assert (act.delay_min_lag, act.delay_max_lag, act.delay_update_period) == (0, 6, 200)
    for cfg in (v26_play, v26_bl_play):
        act, = cfg.scene.entities["robot"].articulation.actuators
        assert act.immediate_target_stride == 0
        assert act.immediate_target_lateral_only is False

    from types import SimpleNamespace
    class _StubAct(FrictionDRBamActuator):
        def __init__(self, n, stride, lateral_only):
            self.cfg = SimpleNamespace(
                immediate_target_stride=stride,
                immediate_target_lateral_only=lateral_only,
            )
            self._immediate_rows = (torch.arange(n) % stride == 0)[:, None]
            self._immediate_gate = torch.zeros_like(self._immediate_rows)
            self._delay_buffer = True

    stub = _StubAct(8, 2, True)
    cur = torch.ones((8, 3))
    old = torch.zeros((8, 3))
    with patch("bam.mjlab.BamActuator.apply_delay", return_value=ActuatorCmd(old, None, None, old, old)):
        out0 = stub.apply_delay(ActuatorCmd(cur, None, None, old, old))
        assert torch.equal(out0.position_target, old)
        stub.set_immediate_gate(torch.tensor([True, True, False, False, True, True, False, False]))
        out1 = stub.apply_delay(ActuatorCmd(cur, None, None, old, old))
        expected = torch.zeros((8, 3))
        expected[[0, 4]] = 1.0
        assert torch.equal(out1.position_target, expected)


def test_v27_mixed_imu_heading_and_v26_parity():
    from mjlab.tasks.registry import load_env_cfg
    from mjlab_microduck.tasks.microduck_terrain_env_cfg import (
        MicroduckTerrainV26RlCfg,
        MicroduckTerrainV27RlCfg,
        TerrainMixedHeadingLateralImmediateCommandCfg,
        make_microduck_terrain_v26_env_cfg,
        make_microduck_terrain_v27_env_cfg,
    )

    v26 = make_microduck_terrain_v26_env_cfg()
    v27 = make_microduck_terrain_v27_env_cfg()
    v27_play = make_microduck_terrain_v27_env_cfg(play=True)
    v27_bl = load_env_cfg("Mjlab-Velocity-Sym-Rough-V27-Backlash-MicroDuck")
    v27_bl_play = load_env_cfg("Mjlab-Velocity-Sym-Rough-V27-Backlash-MicroDuck", play=True)

    assert isinstance(v27.commands["twist"], TerrainMixedHeadingLateralImmediateCommandCfg)
    assert v27.rewards.keys() == v26.rewards.keys()
    assert v27.rewards["level_head_walking"].weight == 4.0
    assert v27.rewards["lateral_walk_progress"].weight == 3.0
    assert v27.rewards["straight_walk_progress"].weight == 1.5
    assert MicroduckTerrainV27RlCfg.algorithm.symmetry_cfg["mirror_loss_coeff"] == 4.0
    assert MicroduckTerrainV27RlCfg.experiment_name == "microduck_terrain_walk_v27"
    assert MicroduckTerrainV26RlCfg.algorithm.symmetry_cfg["mirror_loss_coeff"] == 4.0

    for cfg in (v27, v27_bl):
        act, = cfg.scene.entities["robot"].articulation.actuators
        assert act.immediate_target_stride == 2
        assert act.immediate_target_lateral_only is True
        assert (act.delay_min_lag, act.delay_max_lag, act.delay_update_period) == (0, 6, 200)
    for cfg in (v27_play, v27_bl_play):
        act, = cfg.scene.entities["robot"].articulation.actuators
        assert act.immediate_target_stride == 0
        assert act.immediate_target_lateral_only is False


@pytest.mark.parametrize("variant", ["", "-Backlash"])
@pytest.mark.parametrize("play", [False, True])
def test_v28_gyro_clock_and_v26_controls(variant, play):
    from mjlab_microduck.tasks.terrain_fault import record_heading_sample, recorded_push

    task = f"Mjlab-Velocity-Sym-Rough-V28{variant}-MicroDuck"
    cfg = load_env_cfg(task, play=play)
    ref = load_env_cfg(task.replace("V28", "V26"), play=play)
    assert load_rl_cfg(task).experiment_name == "microduck_terrain_walk_v28"
    assert load_rl_cfg(task).algorithm.symmetry_cfg["mirror_loss_coeff"] == 4.
    assert type(cfg.commands["twist"]) is type(ref.commands["twist"])
    assert {k: t.weight for k, t in cfg.rewards.items()} == {
        k: t.weight for k, t in ref.rewards.items()
    }
    for group, obs in ref.observations.items():
        for name, original in obs.terms.items():
            term = cfg.observations[group].terms[name]
            assert (term.delay_min_lag, term.delay_max_lag) == (
                original.delay_min_lag, original.delay_max_lag
            )
            if (group, name) == ("actor", "base_ang_vel") and not play:
                assert original.delay_update_period == 64
                assert (term.delay_min_lag, term.delay_max_lag, term.delay_update_period) == (0, 1, 8)
            else:
                assert term.delay_update_period == original.delay_update_period
    act, = cfg.scene.entities["robot"].articulation.actuators
    assert act.immediate_target_stride == (0 if play else 2)
    if not play:
        assert act.immediate_target_lateral_only
        assert (act.delay_min_lag, act.delay_max_lag, act.delay_update_period) == (0, 6, 200)
        assert cfg.metrics["heading_imu_abs_rad"].func is record_heading_sample
        assert cfg.events["push_robot"].func is recorded_push
