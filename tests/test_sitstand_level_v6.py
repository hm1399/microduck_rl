"""Regression for SitStand-Level v6 head_tilt 25-deg calibration."""
import math
from types import SimpleNamespace as NS

import pytest
import torch
from mjlab.tasks.registry import list_tasks

from mjlab_microduck.skill_contract import COMMANDS, OBS
from mjlab_microduck.tasks.microduck_sitstand_env_cfg import (
    LISTENING_HEAD_TILT_UNIT_DEG_V6,
    LISTENING_HEAD_TILT_WEIGHT,
    MicroduckSitStandLevelV5RlCfg,
    MicroduckSitStandLevelV6RlCfg,
    make_microduck_sitstand_level_v5_env_cfg,
    make_microduck_sitstand_level_v6_env_cfg,
)


@pytest.mark.parametrize("play", [False, True])
def test_v6_preserves_v5_and_only_tightens_head_tilt_unit_deg(play):
    assert "Mjlab-SitStand-Level-V6-Flat-MicroDuck" in list_tasks()
    assert MicroduckSitStandLevelV6RlCfg.experiment_name == "microduck_sitstand_level_v6"
    assert MicroduckSitStandLevelV5RlCfg.experiment_name == "microduck_sitstand_level_v5"
    cfg = make_microduck_sitstand_level_v6_env_cfg(play=play)
    old = make_microduck_sitstand_level_v5_env_cfg(play=play)
    assert tuple(cfg.observations["actor"].terms) == OBS
    assert tuple(cfg.commands) == COMMANDS and cfg.commands["twist"].ramp_s == 2.0
    assert set(cfg.rewards) == set(old.rewards)
    assert set(cfg.curriculum) == set(old.curriculum)
    assert "expand_bam_friction_fields" in cfg.events and "nan_state" in cfg.terminations
    for name, term in old.rewards.items():
        assert cfg.rewards[name].func is term.func
        assert cfg.rewards[name].weight == term.weight
        if name == "head_tilt":
            assert term.params == {"free_deg": 8.0, "unit_deg": 45.0}
            assert cfg.rewards[name].params == {
                "free_deg": 8.0,
                "unit_deg": LISTENING_HEAD_TILT_UNIT_DEG_V6,
            }
        else:
            assert cfg.rewards[name].params == term.params


def test_v6_head_tilt_cost_calibrates_25_deg_to_unit_and_keeps_8_deg_free():
    v5_term = make_microduck_sitstand_level_v5_env_cfg().rewards["head_tilt"]
    v6_term = make_microduck_sitstand_level_v6_env_cfg().rewards["head_tilt"]

    # jaw_soft's HOME up axis is its local +X axis, so _head_up_cosine uses
    # R[2, 0] = 2*(x*z - w*y). Rotating around world Y by (-90° + tilt_deg)
    # gives -sin(-90° + tilt_deg) = cos(tilt_deg).
    angles_deg = [0.0, 8.0, 15.0, 25.0, 27.0, 45.0, 27.0]
    quats = []
    for deg in angles_deg:
        half = 0.5 * math.radians(-90.0 + deg)
        quats.append([math.cos(half), 0.0, math.sin(half), 0.0])  # w, x, y, z
    quat_t = torch.tensor(quats, dtype=torch.float32).unsqueeze(1)  # (N, 1, 4)
    head_cmd = torch.zeros((len(angles_deg), 4), dtype=torch.float32)
    head_cmd[-1, 1] = 0.25  # explicit head_pitch command -> exempt from level tilt cost

    class _FakeRobot:
        def __init__(self, body_quat_w):
            self.data = NS(body_link_quat_w=body_quat_w)

        def find_bodies(self, pattern):
            assert pattern == "jaw_soft"
            return [0], ["jaw_soft"]

    class _FakeCmdMgr:
        def get_command(self, name):
            assert name == "head_pose"
            return head_cmd

    env = NS(scene={"robot": _FakeRobot(quat_t)}, command_manager=_FakeCmdMgr())
    raw_v5 = v5_term.func(env, **v5_term.params)
    raw_v6 = v6_term.func(env, **v6_term.params)
    w_v5 = raw_v5 * v5_term.weight
    w_v6 = raw_v6 * v6_term.weight

    assert v6_term.weight == LISTENING_HEAD_TILT_WEIGHT < 0.0
    assert (raw_v6 >= 0.0).all()
    assert (w_v6 <= 0.0).all()
    # 0° and 8° stay strictly penalty-free; explicit pitch command is exempt.
    assert w_v6[0].item() == pytest.approx(0.0, abs=1e-6)
    assert w_v6[1].item() == pytest.approx(0.0, abs=1e-6)
    assert w_v6[-1].item() == pytest.approx(0.0, abs=1e-6)
    # 25° is calibrated to exact -1.0 (vs ~-0.297 in v5); ratio is (cos 8 - cos 45)/(cos 8 - cos 25).
    expected_scale = (math.cos(math.radians(8.0)) - math.cos(math.radians(45.0))) / (
        math.cos(math.radians(8.0)) - math.cos(math.radians(25.0))
    )
    assert w_v6[3].item() == pytest.approx(-1.0, abs=1e-5)
    assert w_v6[4].item() == pytest.approx(w_v5[4].item() * expected_scale, rel=1e-5)
    assert w_v6[4].item() < -1.15
