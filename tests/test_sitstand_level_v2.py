"""Do not reach a level seated rest by using the head as a support."""
import math
import re
from types import SimpleNamespace as NS

import mujoco
import pytest
import torch
from mjlab.tasks.registry import list_tasks

from mjlab_microduck.robot.microduck_constants import MICRODUCK_GROUNDCONTACT_XML
from mjlab_microduck.skill_contract import COMMANDS, OBS
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_sitstand_env_cfg import (
    MicroduckSitStandLevelRlCfg, MicroduckSitStandLevelV2RlCfg,
    make_microduck_sitstand_level_env_cfg, make_microduck_sitstand_level_v2_env_cfg,
)


@pytest.mark.parametrize("play", [False, True])
def test_v2_keeps_v1_commands_and_targets_but_adds_contact_and_tilt_costs(play):
    assert "Mjlab-SitStand-Level-V2-Flat-MicroDuck" in list_tasks()
    assert MicroduckSitStandLevelV2RlCfg.experiment_name == "microduck_sitstand_level_v2"
    assert MicroduckSitStandLevelRlCfg.experiment_name == "microduck_sitstand_level"
    assert MicroduckSitStandLevelV2RlCfg.num_steps_per_env == 24
    cfg = make_microduck_sitstand_level_v2_env_cfg(play=play)
    v1 = make_microduck_sitstand_level_env_cfg(play=play)
    assert set(cfg.rewards) == set(v1.rewards) | {"head_ground", "head_tilt"}
    assert cfg.rewards["head_tilt"].weight == -1.0
    assert cfg.rewards["head_ground"].weight == -6.0
    assert all(cfg.rewards[k].weight == v.weight for k, v in v1.rewards.items())
    assert tuple(cfg.commands) == COMMANDS
    assert cfg.commands["twist"].ramp_s == 2.0
    assert cfg.commands["head_pose"].zero_command_prob == .5
    assert tuple(cfg.observations["actor"].terms) == OBS
    assert "nan_state" in cfg.terminations and "expand_bam_friction_fields" in cfg.events
    assert set(cfg.curriculum) == set(v1.curriculum)
    name = cfg.rewards["head_ground"].params["sensor_name"]
    assert name not in {s.name for s in v1.scene.sensors}
    sensor, = [s for s in cfg.scene.sensors if s.name == name]
    assert sensor.secondary.pattern == "terrain" and "found" in sensor.fields
    model = mujoco.MjModel.from_xml_path(str(MICRODUCK_GROUNDCONTACT_XML))
    found = {model.body(i).name for i in range(model.nbody)
             if re.fullmatch(sensor.primary.pattern, model.body(i).name)}
    assert found == {"neck", "neck_pitch", "yaw_roll_motion", "jaw_soft"}


def test_floor_cost_does_not_require_either_foot_or_a_neutral_command():
    term = make_microduck_sitstand_level_v2_env_cfg().rewards["head_ground"]
    found = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1], [0, 1, 1, 0]])
    scene = NS(sensors={"head_ground_contact": NS(data=NS(found=found))})
    cost = term.func(NS(scene=scene), **term.params)
    torch.testing.assert_close(term.weight * cost, torch.tensor([0., -6., -6.]))


def test_tilt_stays_monotone_beyond_90_degrees_and_yaw_is_free():
    term = make_microduck_sitstand_level_v2_env_cfg().rewards["head_tilt"]
    degrees = [0., 7., 25., -25., 45., 90., 125., 180., 45., 45., 45., 45., 0.]
    n = len(degrees)
    pitch = torch.deg2rad(torch.tensor(degrees)) - math.pi / 2
    yaw = torch.zeros(n)
    yaw[8] = .35
    cy, sy = torch.cos(yaw / 2), torch.sin(yaw / 2)
    cp, sp = torch.cos(pitch / 2), torch.sin(pitch / 2)
    quat = torch.stack((cy * cp, -sy * sp, cy * sp, sy * cp), dim=1)
    quat[-1] = float("nan")
    head = torch.zeros(n, 4)
    head[8, 2] = .35
    head[9, 0] = head[10, 1] = head[11, 3] = .2
    robot = NS(data=NS(body_link_quat_w=quat[:, None]), find_bodies=lambda name: ([0], [name]))
    # No height, target blend or feet available. The cost must still detect a dive.
    env = NS(scene={"robot": robot}, command_manager=NS(get_command={"head_pose": head}.__getitem__))
    costs = term.func(env, **term.params)
    assert costs.shape == (n,) and torch.isfinite(costs).all()
    assert not costs[:2].any() and not costs[9:12].any()
    assert 0 < costs[2] < costs[4] < costs[5] < costs[6] < costs[7]
    torch.testing.assert_close(costs[2], costs[3])
    torch.testing.assert_close(costs[[4, 8]], torch.ones(2))
    torch.testing.assert_close(costs[-1], costs[7])
    assert (costs * term.weight <= 0).all()
    with pytest.raises(ValueError):
        mdp.listening_head_tilt_cost(env, free_deg=45, unit_deg=45)
