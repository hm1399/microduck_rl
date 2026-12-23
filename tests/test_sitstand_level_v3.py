"""Progress must represent a physical transition, including on command changes."""
from types import SimpleNamespace as NS

import pytest
import torch
from mjlab.tasks.registry import list_tasks

from mjlab_microduck.skill_contract import COMMANDS, CONTROL_DT, HOME, JOINTS, OBS
from mjlab_microduck.tasks.microduck_sitstand_env_cfg import (
    MAX_DESCENT_SPEED, MAX_RISE_SPEED, MicroduckSitStandLevelV3RlCfg, SIT_Z, STAND_Z,
    SITTING_TARGET_OVERRIDES,
    make_microduck_sitstand_level_v2_env_cfg, make_microduck_sitstand_level_v3_env_cfg,
)


@pytest.mark.parametrize("play", [False, True])
def test_v3_preserves_v2_and_only_adds_progress(play):
    assert "Mjlab-SitStand-Level-V3-Flat-MicroDuck" in list_tasks()
    assert MicroduckSitStandLevelV3RlCfg.experiment_name == "microduck_sitstand_level_v3"
    cfg = make_microduck_sitstand_level_v3_env_cfg(play=play)
    old = make_microduck_sitstand_level_v2_env_cfg(play=play)
    assert set(cfg.rewards) == set(old.rewards) | {"posture_progress"}
    assert all(cfg.rewards[k].weight == v.weight for k, v in old.rewards.items())
    assert cfg.rewards["posture_progress"].weight == 6.
    assert tuple(cfg.observations["actor"].terms) == OBS
    assert tuple(cfg.commands) == COMMANDS and cfg.commands["twist"].ramp_s == 2.
    assert "expand_bam_friction_fields" in cfg.events and "nan_state" in cfg.terminations
    assert set(cfg.curriculum) == set(old.curriculum)


class Scene(dict):
    pass


def rig(n):
    # Put a passive joint ahead of every servo, and vary terrain origins.
    ids = list(range(1, 2 * len(HOME), 2))
    default = torch.zeros(n, 2 * len(HOME))
    default[:, ids] = torch.tensor(HOME)
    origins = torch.zeros(n, 3)
    origins[:, 2] = torch.arange(n) * .1
    data = NS(root_link_pos_w=origins.clone(), joint_pos=default.clone(),
              default_joint_pos=default, projected_gravity_b=torch.tensor([[0., 0., -1.]]).repeat(n, 1))
    scene = Scene(robot=NS(data=data, find_joints=lambda _: (ids, None)))
    data.found = torch.zeros(n, 4)
    scene.sensors = {"head_ground_contact": NS(data=data)}
    scene.terrain = NS(env_origins=origins)
    cmd = torch.zeros(n, 3)
    cmd[:, 0] = 1.
    blend = torch.ones(n)
    env = NS(scene=scene, step_dt=CONTROL_DT, episode_length_buf=torch.full((n,), 5),
             command_manager=NS(get_command=lambda _: cmd, get_term=lambda _: NS(alpha=blend)))
    term = make_microduck_sitstand_level_v3_env_cfg().rewards["posture_progress"]

    def step(height, left=None, right=None):
        data.root_link_pos_w[:, 2] = origins[:, 2] + torch.as_tensor(height) * (SIT_Z - STAND_Z) + STAND_Z
        for name, value in (("left_knee", left), ("right_knee", right)):
            i = JOINTS.index(name)
            amount = torch.as_tensor(height if value is None else value)
            data.joint_pos[:, ids[i]] = HOME[i] + amount * (SITTING_TARGET_OVERRIDES[i] - HOME[i])
        return term.func(env, **term.params) * CONTROL_DT

    return step, cmd[:, 0], blend, data, env.episode_length_buf


def test_no_credit_for_time_command_flip_or_early_drop_and_both_directions_pay():
    step, sit, blend, _, _ = rig(2)
    sit[1] = 0.
    blend[:] = torch.tensor([0., 1.])
    assert not step([0., 1.]).any()
    total = torch.zeros(2)
    for i in range(1, 101):
        blend[:] = torch.tensor([i / 100, 1 - i / 100])
        total += step(blend)
    torch.testing.assert_close(total, torch.ones(2))
    sit[:] = 1. - sit
    assert not step([1., 0.]).any()
    blend[:] = torch.tensor([.9, .1])
    caps = torch.tensor([MAX_RISE_SPEED, MAX_DESCENT_SPEED]) * CONTROL_DT / (STAND_Z - SIT_Z)
    torch.testing.assert_close(step([0., 1.]), caps)
    blend[:] = sit
    assert not step([0., 1.]).any()


def test_head_impact_blocks_credit_until_flip_or_reset_but_retreat_still_costs():
    step, sit, blend, data, age = rig(3)
    step(0.)
    data.found[:2, 3] = 1.
    torch.testing.assert_close(step(.01), torch.tensor([0., 0., .01]))
    data.found.zero_()
    torch.testing.assert_close(step(.02), torch.tensor([0., 0., .01]))
    age[0] = 1
    sit[1] = blend[1] = 0.
    data.found[2, 0] = 1.
    torch.testing.assert_close(step([.02, .02, .01]), torch.tensor([0., 0., -.01]))
    age[0] = 2
    torch.testing.assert_close(step([.03, .01, .02]), torch.tensor([.01, .01, 0.]))


def test_incomplete_or_fallen_moves_and_reset_cannot_collect_full_progress():
    step, _, _, data, age = rig(6)
    assert not step(0.).any()
    data.projected_gravity_b[3, 2] = -.5
    age[4] = 1
    actual = step([1., 1., 0., 1., 1., .75], left=[0., 1., 1., 1., 1., .01],
                  right=[1., 0., 1., 1., 1., .8])
    torch.testing.assert_close(actual, torch.tensor([0., 0., 0., 0., 0., .01]))
    age[4] = 2
    torch.testing.assert_close(step(0.), torch.tensor([0., 0., 0., 0., -1., -.01]))
    assert not step(float("nan")).any()
    assert not step(.5).any()
    assert (step(0.) + step(.5) <= 0.).all()
