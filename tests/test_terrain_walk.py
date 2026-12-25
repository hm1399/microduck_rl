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
from mjlab_microduck.tasks.microduck_terrain_env_cfg import (
    TerrainReverseCommand, TerrainReverseCommandCfg, WalkStripCfg, make_microduck_terrain_env_cfg,
)
from mjlab_microduck.terrain import deck

TASK = "Mjlab-Velocity-Sym-Rough-MicroDuck"
V2 = "Mjlab-Velocity-Sym-Rough-V2-MicroDuck"


@pytest.mark.parametrize("task", [TASK, V2])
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
    assert isinstance(cfg.env.commands["twist"], TerrainReverseCommandCfg) == (task == V2)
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
