"""Regression for SitStand-Level v5 leg joint limit proximity penalty."""
import math
import re
from types import SimpleNamespace as NS

import mujoco
import numpy as np
import pytest
import torch
from mjlab.tasks.registry import list_tasks

from mjlab_microduck.robot.microduck_constants import MICRODUCK_GROUNDCONTACT_XML
from mjlab_microduck.skill_contract import COMMANDS, HOME, JOINTS, OBS
from mjlab_microduck.tasks.microduck_sitstand_env_cfg import (
    LISTENING_LEG_LIMIT_MARGIN,
    LISTENING_LEG_LIMIT_WEIGHT,
    MicroduckSitStandLevelV4RlCfg,
    MicroduckSitStandLevelV5RlCfg,
    SITTING_TARGET_OVERRIDES,
    make_microduck_sitstand_level_v4_env_cfg,
    make_microduck_sitstand_level_v5_env_cfg,
)

LEG_JOINTS = tuple(name for name in JOINTS if name.startswith(("left_", "right_")))


@pytest.mark.parametrize("play", [False, True])
def test_v5_preserves_v4_and_only_adds_leg_limit_proximity(play):
    assert "Mjlab-SitStand-Level-V5-Flat-MicroDuck" in list_tasks()
    assert MicroduckSitStandLevelV5RlCfg.experiment_name == "microduck_sitstand_level_v5"
    assert MicroduckSitStandLevelV4RlCfg.experiment_name == "microduck_sitstand_level_v4"
    cfg = make_microduck_sitstand_level_v5_env_cfg(play=play)
    old = make_microduck_sitstand_level_v4_env_cfg(play=play)
    assert tuple(cfg.observations["actor"].terms) == OBS
    assert tuple(cfg.commands) == COMMANDS and cfg.commands["twist"].ramp_s == 2.0
    assert set(cfg.rewards) == set(old.rewards) | {"leg_limit_proximity"}
    assert set(cfg.curriculum) == set(old.curriculum)
    assert "expand_bam_friction_fields" in cfg.events and "nan_state" in cfg.terminations
    for name, term in old.rewards.items():
        assert cfg.rewards[name].func is term.func
        assert cfg.rewards[name].weight == term.weight
        assert cfg.rewards[name].params == term.params
    prox = cfg.rewards["leg_limit_proximity"]
    assert prox.weight == LISTENING_LEG_LIMIT_WEIGHT < 0.0
    assert prox.params["margin"] == pytest.approx(LISTENING_LEG_LIMIT_MARGIN)
    patterns = prox.params["asset_cfg"].joint_names
    matched = [
        j for j in JOINTS
        if any(re.fullmatch(pat, j) for pat in patterns)
    ]
    assert tuple(matched) == LEG_JOINTS
    # Must never match passive or head/neck joints.
    for excluded in (
        "neck_pitch", "head_pitch", "head_yaw", "head_roll",
        "passive_left_hip_roll_backlash", "passive_jaw",
    ):
        assert not any(re.fullmatch(pat, excluded) for pat in patterns)


def test_leg_limit_proximity_is_zero_at_feasible_poses_and_penalizes_v4_hip_pinning():
    model = mujoco.MjModel.from_xml_path(str(MICRODUCK_GROUNDCONTACT_XML))
    hard = torch.tensor(
        np.stack([model.joint(name).range for name in LEG_JOINTS]),
        dtype=torch.float32,
    )
    leg_ids = [JOINTS.index(name) for name in LEG_JOINTS]

    home = torch.tensor(HOME, dtype=torch.float32)
    seated = home.clone()
    for i, angle in SITTING_TARGET_OVERRIDES.items():
        seated[i] = angle
    crouch = home.clone()
    for side, sign in (("left", 1.0), ("right", -1.0)):
        for joint, angle in (("hip_roll", 0.0), ("hip_pitch", 0.037), ("knee", 0.99), ("ankle", 0.953)):
            crouch[JOINTS.index(f"{side}_{joint}")] = sign * angle

    safe_splay = seated.clone()
    safe_splay[JOINTS.index("left_hip_roll")] = math.radians(-14.0)
    safe_splay[JOINTS.index("right_hip_roll")] = math.radians(14.0)

    v4_pinned = seated.clone()
    v4_pinned[JOINTS.index("left_hip_roll")] = math.radians(-22.56)
    v4_pinned[JOINTS.index("right_hip_roll")] = math.radians(22.56)

    # Interleave passive slots to verify joint_ids lookup does not assume raw 0..13 indexing.
    poses = torch.stack([home, seated, crouch, safe_splay, v4_pinned])
    n = len(poses)
    interleaved_ids = [2 * i + 1 for i in range(len(LEG_JOINTS))]
    full_q = torch.zeros(n, 2 * len(LEG_JOINTS), dtype=torch.float32)
    full_limits = torch.zeros(n, 2 * len(LEG_JOINTS), 2, dtype=torch.float32)
    full_q[:, interleaved_ids] = poses[:, leg_ids]
    full_limits[:, interleaved_ids, :] = hard.unsqueeze(0).expand(n, -1, -1)

    term = make_microduck_sitstand_level_v5_env_cfg().rewards["leg_limit_proximity"]
    env = NS(scene={"robot": NS(data=NS(joint_pos=full_q, joint_pos_limits=full_limits))})
    asset_cfg = NS(name="robot", joint_ids=interleaved_ids)
    raw = term.func(env, asset_cfg=asset_cfg, margin=term.params["margin"])
    weighted = raw * term.weight

    assert (raw >= 0.0).all()
    assert (weighted <= 0.0).all()
    # HOME, SIT, mid-ramp crouch and ±14° hip_roll stay strictly penalty-free.
    torch.testing.assert_close(weighted[:4], torch.zeros(4))
    # v4's actual ±22.56° seated hip pinning pays a decisive negative cost (~ -2.29).
    expected_excess = 2.0 * (math.radians(22.56) - (hard[1, 1].item() - LISTENING_LEG_LIMIT_MARGIN))
    assert weighted[4].item() == pytest.approx(LISTENING_LEG_LIMIT_WEIGHT * expected_excess, rel=1e-4)
    assert weighted[4].item() < -2.0
