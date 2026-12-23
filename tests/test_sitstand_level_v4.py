"""Regression for the v3 stand-through-sit failure and incompatible mid-ramp pose."""
from types import SimpleNamespace as NS

import mujoco
import numpy as np
import pytest
import torch
from mjlab.tasks.registry import list_tasks

from mjlab_microduck.robot.microduck_constants import MICRODUCK_GROUNDCONTACT_XML
from mjlab_microduck.skill_contract import COMMANDS, HOME, JOINTS, OBS
from mjlab_microduck.tasks.microduck_sitstand_env_cfg import (
    MicroduckSitStandLevelV3RlCfg, MicroduckSitStandLevelV4RlCfg,
    SIT_Z, SITTING_TARGET_OVERRIDES, STAND_Z,
    make_microduck_sitstand_level_v3_env_cfg, make_microduck_sitstand_level_v4_env_cfg,
)

TRACKING = ("posture_pose_legs", "posture_pose_l1")
KNEES = [JOINTS.index(name) for name in ("left_knee", "right_knee")]


@pytest.mark.parametrize("play", [False, True])
def test_v4_changes_only_the_two_tracking_selectors(play):
    assert "Mjlab-SitStand-Level-V4-Flat-MicroDuck" in list_tasks()
    assert MicroduckSitStandLevelV4RlCfg.experiment_name == "microduck_sitstand_level_v4"
    assert MicroduckSitStandLevelV3RlCfg.experiment_name == "microduck_sitstand_level_v3"
    cfg = make_microduck_sitstand_level_v4_env_cfg(play=play)
    old = make_microduck_sitstand_level_v3_env_cfg(play=play)
    assert tuple(cfg.observations["actor"].terms) == OBS
    assert tuple(cfg.commands) == COMMANDS and cfg.commands["twist"].ramp_s == 2.
    assert cfg.rewards.keys() == old.rewards.keys()
    assert set(cfg.curriculum) == set(old.curriculum)
    assert "expand_bam_friction_fields" in cfg.events and "nan_state" in cfg.terminations
    legs = [i for i, name in enumerate(JOINTS) if name.startswith(("left_", "right_"))]
    assert cfg.rewards["posture_composite"].params["joint_indices"] == legs
    for name, term in cfg.rewards.items():
        assert term.func is old.rewards[name].func and term.weight == old.rewards[name].weight
        if name in TRACKING:
            assert old.rewards[name].params["joint_indices"] == legs
            assert term.params == {**old.rewards[name].params, "joint_indices": KNEES}


def track(cfg, poses, alpha):
    # Interleave passive joints to detect raw, non-servo indexing.
    n = len(poses)
    ids = list(range(1, 2 * len(HOME), 2))
    actual = torch.zeros(n, 2 * len(HOME))
    default = actual.clone()
    actual[:, ids] = poses
    default[:, ids] = torch.tensor(HOME)
    robot = NS(data=NS(joint_pos=actual, default_joint_pos=default), find_joints=lambda _: (ids, None))
    env = NS(scene={"robot": robot}, command_manager=NS(get_term=lambda _: NS(alpha=alpha)))
    gaussian, l1 = [cfg.rewards[k] for k in TRACKING]
    penalty = l1.func(env, **l1.params) * l1.weight
    assert (penalty <= 0).all()
    return gaussian.func(env, **gaussian.params) * gaussian.weight + penalty


def test_both_directions_lose_credit_for_refusal_and_unilateral_motion():
    home = torch.tensor(HOME)
    seated = home.clone()
    for i, angle in SITTING_TARGET_OVERRIDES.items():
        seated[i] = angle
    partial = home.clone()
    partial[KNEES[0]] = seated[KNEES[0]]
    poses = torch.stack([home, seated, partial, home, seated, partial])
    target = torch.tensor([1., 1., 1., 0., 0., 0.])
    old = track(make_microduck_sitstand_level_v3_env_cfg(), poses, target)
    new = track(make_microduck_sitstand_level_v4_env_cfg(), poses, target)
    torch.testing.assert_close(new[[1, 3]], torch.full((2,), 4.))
    assert new[0] < new[2] < new[1] and new[4] < new[5] < new[3]
    assert (old[[0, 4]] > 2.).all() and (new[[0, 4]] < -1.).all()


def test_mid_ramp_prefers_reachable_crouch_over_standing():
    model = mujoco.MjModel.from_xml_path(str(MICRODUCK_GROUNDCONTACT_XML))
    data = mujoco.MjData(model)
    home = torch.tensor(HOME)
    blended = home.clone()
    for i, angle in SITTING_TARGET_OVERRIDES.items():
        blended[i] = .5 * (home[i] + angle)
    # Static geometry witness only. No trajectory or runtime assistance.
    crouch = home.clone()
    for side, sign in (("left", 1.), ("right", -1.)):
        for joint, angle in (("hip_roll", 0.), ("hip_pitch", .037), ("knee", .99), ("ankle", .953)):
            crouch[JOINTS.index(f"{side}_{joint}")] = sign * angle
    ids = [model.joint(name).qposadr[0] for name in JOINTS]
    for pose, expected in ((blended, -.0126), (crouch, 0.)):
        data.qpos[:7] = [0., 0., (SIT_Z + STAND_Z) / 2, 1., 0., 0., 0.]
        data.qpos[ids] = pose.numpy()
        mujoco.mj_forward(model, data)
        for side in ("left", "right"):
            geom = model.geom(f"{side}_foot_collision").id
            mesh = model.geom_dataid[geom]
            start = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
            z = vertices @ data.geom_xmat[geom].reshape(3, 3)[2] + data.geom_xpos[geom, 2]
            assert np.min(z) == pytest.approx(expected, abs=.0005)
    poses = torch.stack([home, crouch])
    alpha = torch.full((2,), .5)
    old = track(make_microduck_sitstand_level_v3_env_cfg(), poses, alpha)
    new = track(make_microduck_sitstand_level_v4_env_cfg(), poses, alpha)
    assert old[0] > old[1] and new[0] < new[1]
