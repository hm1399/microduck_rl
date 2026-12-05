"""Tests for the fixed stand-up acceptance suite."""

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

import mujoco
import numpy as np
import pytest


REPO = Path(__file__).resolve().parents[1]


def _module():
    scripts = REPO / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    spec = importlib.util.spec_from_file_location(
        "validate_standup_replay", REPO / "scripts" / "validate_standup_replay.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_suite_has_all_fixed_directions_and_windows():
    mod = _module()
    assert [case.name for case in mod.CASES] == [
        "nominal_no_disturbance",
        "front_push_025",
        "front_left_push_025",
        "left_push_025",
        "back_left_push_025",
        "back_push_025",
        "back_right_push_025",
        "right_push_025",
        "front_right_push_025",
        "front_push_040",
        "front_left_push_040",
        "left_push_040",
        "back_left_push_040",
        "back_push_040",
        "back_right_push_040",
        "right_push_040",
        "front_right_push_040",
    ]
    assert mod.CONTROL_DT == 0.02
    assert mod.CASES[0].push_speed is None
    assert {case.push_speed for case in mod.CASES[1:]} == {0.25, 0.40}
    assert mod.DEFAULT_RECOVERY_S == 5.0
    mod.validate_windows(1.0, 5.0, 5.0)


def test_contact_and_tilt_helpers_use_scene_geometry():
    mod = _module()
    model = mujoco.MjModel.from_xml_path(str(REPO / mod.MICRODUCK_XML))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    floor = mod._geom_id(model, "floor")
    foot = mod._geom_id(model, "left_foot_collision")
    assert isinstance(mod._contacts_floor(data, floor, {foot}), bool)
    trunk = mod._body_id(model, "trunk_base")
    assert np.isfinite(mod._tilt_deg(data, trunk))


@pytest.mark.parametrize(("settled", "takeover_time"), [(False, 0.0), (True, 2.0)])
def test_faceup_takeover_clock_and_floor_contact(monkeypatch, settled, takeover_time):
    mod = _module()
    from validate_ground_recovery_replay import CASES, run_case
    monkeypatch.setattr("infer_policy.ort.InferenceSession", MagicMock())
    replay = mod.StandupReplay(Path("stand.onnx"), REPO / mod.MICRODUCK_XML,
                               7.4, 0.1, 200, 1.0, 1.0, 5.0, 5.0, 0.0, use_projected_gravity=True)
    first_observation = []

    def action():
        if not first_observation:
            first_observation.append((replay.data.time, replay._snapshot()["head_contact"]))
        return np.zeros(14)

    monkeypatch.setattr(replay.policy, "infer", action)
    result = run_case(replay, CASES["face_up"], protocol="training", settled=settled)
    assert first_observation[0][0] == pytest.approx(takeover_time)
    assert first_observation[0][1] is settled
    assert ("takeover" in result) == settled
    if settled:
        assert result["takeover"]["tilt_deg"] == pytest.approx(90.0, abs=1.0)


def test_grounded_joint_variant_keeps_its_targets_until_takeover(monkeypatch):
    mod = _module()
    from validate_ground_recovery_replay import CASES, run_case
    monkeypatch.setattr("infer_policy.ort.InferenceSession", MagicMock())
    replay = mod.StandupReplay(Path("stand.onnx"), REPO / mod.MICRODUCK_XML,
                               7.4, 0.1, 200.0, 1.0, 1.0, 5.0, 5.0, 0.0)
    monkeypatch.setattr(replay.policy, "infer", lambda: np.zeros(14))
    targets = replay.policy.default_pose.copy()
    ankle = int(replay.model.joint("left_ankle").qposadr.item())
    targets[list(replay.policy.joint_qpos_indices).index(ankle)] += 0.15
    original = run_case(replay, CASES["face_up"], protocol="training", settled=True)
    variant = run_case(replay, CASES["face_up"], targets, protocol="training", settled=True)
    assert variant["takeover"]["head_contact"]
    assert variant["takeover"]["qpos"][ankle] - original["takeover"]["qpos"][ankle] > 0.10


def test_bam_replay_reset_restores_first_solve_after_other_case(monkeypatch):
    mod = _module()
    monkeypatch.setattr("infer_policy.ort.InferenceSession", MagicMock())
    replay = mod.StandupReplay(Path("stand.onnx"), REPO / mod.MICRODUCK_XML,
                               7.4, 0.1, 200.0, 1.0, 1.0, 5.0, 5.0, 0.0)
    dofs = replay.bam_ctrl.dof_indexes
    friction = replay.model.dof_frictionloss[dofs].copy()
    damping = replay.model.dof_damping[dofs].copy()
    replay.reset()
    initial_constraint = replay.data.qfrc_constraint.copy()
    replay.model.dof_frictionloss[dofs] = 0.3
    replay.model.dof_damping[dofs] = 0.005
    replay.bam_ctrl.last_ts = 12.0
    replay.reset()
    np.testing.assert_array_equal(replay.model.dof_frictionloss[dofs], friction)
    np.testing.assert_array_equal(replay.model.dof_damping[dofs], damping)
    assert replay.bam_ctrl.last_ts == replay.data.time == 0.0
    np.testing.assert_array_equal(replay.data.qfrc_constraint, initial_constraint)


@pytest.mark.parametrize(("options", "gravity_after_acceleration"), [
    ({}, [-1.0, 0.0, 0.0]),
    ({"use_projected_gravity": True}, [0.0, 0.0, -1.0]),
])
def test_replay_gravity_slots_at_fixed_posture(monkeypatch, options, gravity_after_acceleration):
    mod = _module()
    monkeypatch.setattr("infer_policy.ort.InferenceSession", MagicMock())
    replay = mod.StandupReplay(
        policy_path=Path("stand.onnx"), scene_path=REPO / mod.MICRODUCK_XML,
        vin=7.4, vin_drop_gain=0.1, kp_fw=200.0, action_scale=1.0,
        prepare_s=1.0, recovery_s=5.0, hold_s=5.0, push_speed=0.0, **options,
    )
    replay.reset()
    accel = replay.data.sensor("imu_accel").data
    accel[:] = [0.0, 0.0, 9.81]
    np.testing.assert_allclose(replay.policy.get_observations()[3:6], [0.0, 0.0, -1.0])
    accel[:] = [9.81, 0.0, 0.0]
    np.testing.assert_allclose(replay.policy.get_observations()[3:6], gravity_after_acceleration)
