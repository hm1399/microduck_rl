"""infer_policy.py drives the CPU MuJoCo rehearsal with the SAME BAM M6 actuator
the policies are trained against in warp (bam.mujoco.MujocoController on a
motor-converted model). These tests lock the two halves together:

* the script's hardcoded BAM constants mirror ``_BAM_ACTUATOR_KWARGS`` in
  microduck_constants (not imported there to keep the script torch/warp-free);
* the motor conversion matches what ``bam.mjlab.BamActuator.edit_spec`` does
  (torque motors, voltage-bounded forcerange, armature, zeroed XML friction,
  stiff friction constraint) and a step loop runs with a live friction budget.
"""

import importlib.util
from pathlib import Path

import mujoco
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ip():
    spec = importlib.util.spec_from_file_location(
        "infer_policy", REPO / "scripts" / "infer_policy.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cpu_bam_constants_mirror_training_cfg(ip):
    from bam.mjlab import BamActuator
    from mjlab_microduck.robot.microduck_constants import _BAM_ACTUATOR_KWARGS as k

    assert ip.BAM_MOTOR_NAME == k["motor_name"]
    assert ip.BAM_MODEL == k["model"]
    assert ip.BAM_KP_FW == k["kp_fw"]
    assert ip.BAM_VIN_RANGE == k["vin_range"]
    assert ip.BAM_VIN_DROP_GAIN_RANGE == k["vin_drop_gain_range"]
    assert ip.BAM_VIN_MIN == k["vin_min"]
    assert ip.BAM_MAX_CURRENT == k.get("max_current")
    assert ip.BAM_STIFF_SOLREF_FRICTION == BamActuator._STIFF_SOLREF_FRICTION
    assert ip.BAM_STIFF_SOLIMP_FRICTION == BamActuator._STIFF_SOLIMP_FRICTION


@pytest.fixture(scope="module")
def bam_sim(ip):
    bam_model = ip.load_bam_model(ip.BAM_KP_FW, 7.4, ip.BAM_MAX_CURRENT)
    model, data, ctrl, names = ip.load_mujoco_with_bam(
        str(REPO / ip.MICRODUCK_XML), bam_model, 0.005, 0.1, ip.BAM_VIN_MIN
    )
    return ip, bam_model, model, data, ctrl, names


def test_actuators_converted_like_warp(bam_sim):
    ip, bam_model, model, data, ctrl, names = bam_sim
    kt, R = bam_model.kt.value, bam_model.R.value
    assert len(names) == 14 and model.nu == 14
    assert not any(n.startswith("passive_") for n in names)
    # Torque motors: ctrl is the BAM torque, no MuJoCo PD left over.
    assert (model.actuator_gaintype == mujoco.mjtGain.mjGAIN_FIXED).all()
    assert (model.actuator_biastype == mujoco.mjtBias.mjBIAS_NONE).all()
    assert np.allclose(model.actuator_gainprm[:, 0], 1.0)
    # (set_to_motor leaves the old PD biasprm bytes behind; inert under BIAS_NONE,
    # exactly as in warp's edit_spec.)
    assert (model.actuator_forcelimited == 1).all()
    assert np.allclose(model.actuator_forcerange[:, 1], 7.4 * kt / R)
    dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    assert np.allclose(model.dof_armature[dofs], bam_model.actuator.get_extra_inertia())
    assert np.allclose(model.dof_solref[dofs], ip.BAM_STIFF_SOLREF_FRICTION)
    assert np.allclose(model.dof_solimp[dofs], ip.BAM_STIFF_SOLIMP_FRICTION)
    assert bam_model.actuator.kp == ip.BAM_KP_FW
    assert bam_model.actuator.max_current is None  # training has no current limiter


def test_bam_step_loop_runs_with_live_friction(bam_sim):
    ip, bam_model, model, data, ctrl, names = bam_sim
    fj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
    qa = model.jnt_qposadr[fj]
    mujoco.mj_resetData(model, data)
    data.qpos[qa + 2] = 0.125
    data.qpos[qa + 3 : qa + 7] = [1, 0, 0, 0]
    jq = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    data.qpos[jq] = ip.DEFAULT_POSE
    ctrl.reset(data.qpos)
    ctrl.q_target[:] = ip.DEFAULT_POSE
    mujoco.mj_forward(model, data)
    dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    for _ in range(100):
        ctrl.update()
        mujoco.mj_step(model, data)
    assert not np.isnan(data.qpos).any()
    limit = model.actuator_forcerange[0, 1]
    assert (np.abs(data.ctrl) <= limit + 1e-9).all()  # ctrl IS the motor torque
    assert (model.dof_frictionloss[dofs] > 0).all()  # BAM budget written every step
    assert np.allclose(model.dof_damping[dofs], bam_model.friction_viscous.value)


@pytest.fixture
def motion_policy(ip):
    policy = ip.PolicyInference.__new__(ip.PolicyInference)
    policy.walking_session = object()
    policy.running_session = object()
    policy.standing_session = object()
    policy._head_exit_steps = 0
    policy.timed_run_stop = False
    policy._run_stop = None
    policy.current_policy = "standing"
    policy.ort_session = policy.standing_session
    policy.ground_pick_mode = policy.sit_mode = policy.slope_mode = False
    policy.behavior_mode = None
    policy.auto_recover = policy.new_cmd_obs = True
    policy.recovering_from_fall = False
    policy.head_offset = np.zeros(4)
    policy.body_cmd = np.zeros(6)
    policy.switch_threshold = 0.05
    policy._trunk_qpos_adr = 0
    policy.data = type("Data", (), {"qpos": np.array([0., 0., 0.06, 1., 0., 0., 0.])})()

    return policy


def test_sitstand_never_inherits_locomotion_commands(motion_policy):
    p = motion_policy
    p.current_policy = "sit"
    p.is_sitstand = True
    p.vel_cmd = np.array([0.5, 0., 0.])
    p.head_offset[2] = .35
    p.body_cmd[:] = .03
    for seated in (True, False):
        p.sit_mode = seated
        p._update_command()
        np.testing.assert_allclose(p.command, [float(seated), 0, 0, 0, 0, .35, 0] + [0] * 6)
    p.current_policy = "walking"
    p._update_command()
    np.testing.assert_allclose(p.command[7:], p.body_cmd)


def test_run_switch_and_recovery_priority(motion_policy):
    policy = motion_policy
    policy.set_vel_cmd(0.3)
    assert policy.ort_session is policy.walking_session
    policy.set_vel_cmd(0.3, run=True)
    assert policy.ort_session is policy.running_session
    np.testing.assert_allclose(policy.command[:3], [0.3, 0, 0])
    policy.update_auto_recover()
    assert policy.ort_session is policy.standing_session
    np.testing.assert_array_equal(policy.command[:3], np.zeros(3))
    policy.set_vel_cmd(0.25)
    assert policy.ort_session is policy.standing_session
    policy.data.qpos[2] = 0.116
    for _ in range(25):
        policy.update_auto_recover()
    assert policy.ort_session is policy.walking_session
    policy.set_vel_cmd(0.5, run=True)
    policy.set_vel_cmd(0)
    assert policy.ort_session is policy.standing_session
    assert not policy.run_requested


@pytest.fixture
def timed_policy(ip, motion_policy):
    from types import SimpleNamespace

    p = motion_policy
    p.skill_gate = ip.SkillGate()
    p.timed_run_stop = True
    p._floor, p._feet, p._trunk_qvel_adr = 0, {2, 3}, 0
    p.command = np.zeros(13, dtype=np.float32)
    p.vel_cmd = np.zeros(3, dtype=np.float32)
    p.data.qpos[2] = .12
    p.data.qvel = np.zeros(6)
    p.data.contact = SimpleNamespace(geom=[(0, 2), (3, 0)])
    for _ in range(3):
        p.update_auto_recover()
    p.set_vel_cmd(.5, run=True)
    return p


def test_unassisted_stop_keeps_zero_twist_and_counts_physics_ticks_only(ip, timed_policy, monkeypatch):
    from mjlab_microduck.skill_contract import RUN_STOP_LIMIT

    p = timed_policy
    p.bam_ctrl, p.model = None, None
    monkeypatch.setattr(ip.mujoco, "mj_step", lambda *_: None)
    p.data.qvel[0] = .50
    p.set_vel_cmd(0)
    for tick in range(RUN_STOP_LIMIT):
        for _ in range(3):
            p.set_vel_cmd(0)
            p.update_auto_recover()
        assert p._run_stop.ticks == tick and p.current_policy == "braking"
        assert p.ort_session is p.running_session and not p.command.any()
        assert not p.run_requested and p._head_exit_steps == 0
        assert not p._permit_entry("kick_left")
        p.step_physics()
    p.update_auto_recover()
    assert p._run_stop is None and p.ort_session is p.standing_session
    assert p.current_policy == "standing" and not p.command.any()


def test_observer_reads_each_completed_substep_without_advancing_the_clock(ip, timed_policy, monkeypatch):
    p = timed_policy
    p.bam_ctrl, p.model = None, object()
    events = []
    monkeypatch.setattr(ip.mujoco, "mj_step", lambda *_: events.append("step"))
    p.step_physics(on_substep=lambda m, d: events.append((m is p.model, d is p.data)))
    assert events == ["step", (True, True)] * ip.DECIMATION


def test_timed_braking_is_cancelled_by_forward_motion_and_reset(timed_policy):
    p = timed_policy
    for speed, run, expected in [(.35, False, "walking"), (.50, True, "running")]:
        p.set_vel_cmd(.5, run=True)
        p.set_vel_cmd(0.)
        p.set_vel_cmd(speed, run=run)
        assert p.current_policy == expected and p._run_stop is None
        assert p.command[0] == pytest.approx(speed)
    p.set_vel_cmd(0.)
    p.reset_skill_state()
    assert p._run_stop is None


def test_timed_braking_yields_to_recovery_and_holds_reverse(timed_policy):
    p = timed_policy
    p.set_vel_cmd(0.)
    p.set_vel_cmd(-.25)
    assert p.skill_gate.waiting and not p.command.any()
    p.data.qpos[2] = .075
    p.update_auto_recover()
    assert p._run_stop is None and p.recovering_from_fall
    assert p.ort_session is p.standing_session and not p.command.any()


def test_braking_counts_contiguous_low_speed_and_has_a_deadline(ip):
    from mjlab_microduck.skill_contract import (
        RUN_STOP_ANGULAR, RUN_STOP_LIMIT, RUN_STOP_MIN, RUN_STOP_SPEED, RUN_STOP_STREAK,
    )
    sustained, interrupted, fast = ip.RunStop(), ip.RunStop(), ip.RunStop()
    for tick in range(1, RUN_STOP_LIMIT + 1):
        sustained.advance(RUN_STOP_SPEED)
        interrupted.advance(.5 if tick == RUN_STOP_MIN else 0.)
        fast.advance(.5)
        assert sustained.ready(RUN_STOP_ANGULAR) == (tick >= RUN_STOP_MIN)
        assert sustained.ready(RUN_STOP_ANGULAR + .01) == (tick == RUN_STOP_LIMIT)
        assert interrupted.ready(0.) == (tick >= min(RUN_STOP_MIN + RUN_STOP_STREAK, RUN_STOP_LIMIT))
        assert fast.ready(0.) == (tick == RUN_STOP_LIMIT)


@pytest.mark.parametrize("twist", [(.42, 0., .85), (.5, 0., -.5), (.4, 0., 0.)])
def test_timed_rule_only_handles_straight_half_speed(timed_policy, twist):
    p = timed_policy
    p.set_vel_cmd(*twist, run=True)
    p.set_vel_cmd(0.)
    assert p.current_policy == "standing" and p._run_stop is None


@pytest.mark.parametrize("overrides", [{"auto_recover": False}, {"level_run_head": True},
                                        {"running_onnx_path": None}, {"skill_profile": "assisted"},
                                        {"skill_profile": None}])
def test_timed_stop_rejects_missing_guards(ip, overrides):
    options = dict(auto_recover=True, skill_profile="nominal", running_onnx_path="run.onnx")
    with pytest.raises(ValueError, match="Timed stopping"):
        ip.PolicyInference(None, None, timed_run_stop=True, **(options | overrides))


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_only_new_linux_render_thread_is_joined_after_close(ip, monkeypatch, platform):
    from contextlib import contextmanager
    from unittest.mock import Mock

    old, render, other = Mock(), Mock(), Mock()
    old.name = "Thread-1 (_launch_internal)"
    render.name = "Thread-2 (_launch_internal)"
    other.name = "Thread-3 (unrelated)"
    render.daemon = old.daemon = other.daemon = True
    render.is_alive.return_value = False
    before_and_after = iter([[old], [old, render, other]])
    monkeypatch.setattr(ip.sys, "platform", platform)
    monkeypatch.setattr(ip.threading, "enumerate", lambda: next(before_and_after))

    @contextmanager
    def launch(*args, **kwargs):
        try:
            yield "active"
        finally:
            render.join.assert_not_called()

    monkeypatch.setattr(ip.mujoco.viewer, "launch_passive", launch)
    with pytest.raises(KeyboardInterrupt):
        with ip._viewer_session(None, None) as handle:
            assert handle == "active"
            raise KeyboardInterrupt
    old.join.assert_not_called()
    other.join.assert_not_called()
    assert render.join.call_count == int(platform == "linux")


@pytest.mark.parametrize("twist", [(-.3, 0., 0.), (0., .3, 0.), (0., -.3, 0.)])
def test_held_shift_changes_direction_only_once(ip, motion_policy, twist):
    policy = motion_policy
    policy.command = np.zeros(13, dtype=np.float32)
    gate = policy.skill_gate = ip.SkillGate()
    pose = dict(height=.12, tilt=2., speed=0., angular=0., supported=True, idle=True)
    for _ in range(10):
        gate.observe(**pose)
    policy.set_vel_cmd(.5, run=True)
    gate.observe(**(pose | {"speed": .5, "idle": False}))
    policy.set_vel_cmd(*twist, run=True)
    assert gate.waiting and policy.current_policy == "standing"
    np.testing.assert_array_equal(policy.command[:3], 0.)
    for _ in range(10):
        gate.observe(**pose)
    for _ in range(5):
        policy.set_vel_cmd(*twist, run=True)
        assert not gate.waiting and policy.current_policy == "running"
        np.testing.assert_allclose(policy.command[:3], twist)


def test_remote_run_flag_is_explicit_and_backwards_compatible(ip):
    import socket

    receiver = ip.RemoteControlInput("127.0.0.1", 0).start()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            for flag, expected in [(b'', False), (b',"run":true', True), (b',"run":"false"', False)]:
                sender.sendto(b'{"type":"velocity","x":0.35' + flag + b'}', receiver._socket.getsockname())
                assert receiver._queue.get(timeout=2) == ("velocity", (0.35, 0.0, 0.0, expected))
    finally:
        receiver.close()


def test_level_run_head_respects_motion_and_manual_control(ip):
    policy = ip.PolicyInference.__new__(ip.PolicyInference)
    policy.head_mode = False
    policy.head_offset = np.zeros(4)
    policy.level_run_head = True
    policy.current_policy = "running"
    policy.vel_cmd = np.array([0.5, 0, 0])
    # Deliberately permute the servo order so this does not rely on indices 5/6.
    policy._head_pitch_id = 2
    policy._neck_pitch_id = 1
    policy.get_projected_gravity = lambda: np.array([0., 0., -1.])
    joints = np.zeros(14)
    policy.get_joint_pos_relative = lambda: joints
    assert policy._run_head_correction() == 0
    joints[1] = -0.8
    assert policy._run_head_correction() == pytest.approx(0.95)
    joints[2] = -0.8
    assert policy._run_head_correction() == pytest.approx(0.8)
    for mode, speed in [("standing", .5), ("walking", .5), ("running", -.3),
                        ("running", 0), ("running", .8)]:
        policy.current_policy, policy.vel_cmd[0] = mode, speed
        assert policy._run_head_correction() is None
    policy.vel_cmd[0] = .42
    policy.head_mode = True
    assert policy._run_head_correction() is None
    policy.head_mode = False
    policy.head_offset[1] = .1
    assert policy._run_head_correction() is None
    policy.head_offset[:] = 0
    policy.level_run_head = False
    assert policy._run_head_correction() is None


def test_level_run_head_corrects_only_pitch_and_records_sent_target(ip):
    from unittest.mock import Mock

    policy = ip.PolicyInference.__new__(ip.PolicyInference)
    policy.current_policy = "running"
    policy.command = np.zeros(13)
    policy._head_pitch_id = 2
    policy.get_observations = lambda: np.zeros(61, dtype=np.float32)
    policy._run_head_correction = lambda: 0.8
    policy.ort_session = Mock()
    policy.ort_session.get_inputs.return_value = [Mock()]
    policy.ort_session.get_outputs.return_value = [Mock()]
    policy.ort_session.run.return_value = [np.zeros((1, 14))]
    action = policy.infer()
    obs = next(iter(policy.ort_session.run.call_args.args[1].values()))
    assert obs.shape == (1, 61)
    assert obs[0, 48 + 4] == pytest.approx(-.48)
    assert np.count_nonzero(obs) == 1
    assert action[2] == pytest.approx(-.8)
    assert np.count_nonzero(action) == 1
    np.testing.assert_array_equal(policy.last_action, action)
    assert not policy.command.any()

def test_run_head_brake_zeroes_command_immediately_and_yields_to_recovery(motion_policy):
    from unittest.mock import Mock

    policy = motion_policy
    policy.walking_session = Mock()
    policy.running_session = Mock()
    for session in (policy.running_session, policy.walking_session):
        session.get_inputs.return_value = [Mock()]
        session.get_outputs.return_value = [Mock()]
        session.run.return_value = [np.zeros((1, 14))]
    policy.get_observations = lambda: np.zeros(61, dtype=np.float32)
    policy.get_projected_gravity = lambda: np.array([0., 0., -1.])
    policy.get_joint_pos_relative = lambda: np.zeros(14)
    policy.level_run_head = True
    policy.head_mode = False
    policy._head_pitch_id = 2
    policy._neck_pitch_id = 1
    policy.set_vel_cmd(0.5, run=True)
    policy.infer()
    policy.set_vel_cmd(0)
    np.testing.assert_array_equal(policy.command[:3], np.zeros(3))
    for _ in range(35):
        assert policy.current_policy == "braking"
        policy.infer()
    assert policy.current_policy == "standing"
    policy.set_vel_cmd(0.5, run=True)
    policy.infer()
    policy.set_vel_cmd(0.35)
    assert policy.current_policy == "walking"
    policy.infer()
    policy.set_vel_cmd(0)
    policy.update_auto_recover()
    assert policy.current_policy == "standing"
    assert policy._head_exit_steps == 0
    assert policy.recovering_from_fall


@pytest.fixture
def sitstand_policy(ip, motion_policy):
    from types import SimpleNamespace

    p = motion_policy
    p.sit_session = object()
    p.is_sitstand = True
    p._sitstand_rise_ticks = 0
    p.skill_gate = ip.SkillGate()
    p._floor, p._feet, p._trunk_qvel_adr = 0, {2, 3}, 0
    p.command = np.zeros(13, dtype=np.float32)
    p.vel_cmd = np.zeros(3, dtype=np.float32)
    p.run_requested = False
    p.data.qpos = np.array([0.0, 0.0, 0.116, 1.0, 0.0, 0.0, 0.0])
    p.data.qvel = np.zeros(6)
    p.data.contact = SimpleNamespace(geom=[(0, 2), (3, 0)])
    for _ in range(10):
        p.update_auto_recover()
    return p


def test_sitstand_rise_exempts_low_height_until_upright_then_restores_fall_guard(ip, sitstand_policy, monkeypatch):
    p = sitstand_policy
    p.bam_ctrl, p.model = None, None
    monkeypatch.setattr(ip.mujoco, "mj_step", lambda *_: None)

    p.toggle_sit()
    assert p.sit_mode and p.current_policy == "sit" and p.ort_session is p.sit_session
    assert p.command[0] == 1.0
    p.data.qpos[2] = 0.060

    # Start active rise: low height must NOT trigger auto-recover
    p.toggle_sit()
    assert not p.sit_mode and p.current_policy == "sit" and p.ort_session is p.sit_session
    assert p.command[0] == 0.0 and p._sitstand_rise_ticks == ip.SITSTAND_RISE_TIMEOUT_TICKS
    for _ in range(5):
        p.update_auto_recover()
        assert not p.recovering_from_fall and p.ort_session is p.sit_session
    assert p._sitstand_rise_ticks == ip.SITSTAND_RISE_TIMEOUT_TICKS  # physics ticks only
    p.step_physics()
    assert p._sitstand_rise_ticks == ip.SITSTAND_RISE_TIMEOUT_TICKS - 1

    # Upright completion clears exemption immediately and restores normal z < 0.085 guard
    p.data.qpos[2] = 0.115
    p.update_auto_recover()
    assert p._sitstand_rise_ticks == 0 and not p.recovering_from_fall
    assert p.current_policy == "sit" and p.ort_session is p.sit_session

    p.data.qpos[2] = 0.075
    p.update_auto_recover()
    assert p.recovering_from_fall and p.ort_session is p.standing_session


def test_sitstand_rise_still_triggers_recovery_on_true_tip(ip, sitstand_policy):
    import math

    p = sitstand_policy
    p.toggle_sit()
    p.data.qpos[2] = 0.060
    p.toggle_sit()
    assert p._sitstand_rise_ticks > 0

    # 50° pitch tip during rise must trigger immediate standing recovery
    half = math.radians(50.0) / 2.0
    p.data.qpos[3:7] = [math.cos(half), 0.0, math.sin(half), 0.0]
    p.update_auto_recover()
    assert p.recovering_from_fall and p._sitstand_rise_ticks == 0
    assert p.current_policy == "standing" and p.ort_session is p.standing_session


def test_sitstand_rise_times_out_if_stuck_low_and_ignores_repeated_toggle(ip, sitstand_policy, monkeypatch):
    p = sitstand_policy
    p.bam_ctrl, p.model = None, None
    monkeypatch.setattr(ip.mujoco, "mj_step", lambda *_: None)

    p.toggle_sit()
    p.data.qpos[2] = 0.060
    p.toggle_sit()
    for tick in range(ip.SITSTAND_RISE_TIMEOUT_TICKS):
        if tick == 10:
            before = p._sitstand_rise_ticks
            p.toggle_sit()  # repeated toggle must neither re-sit nor extend timer
            assert not p.sit_mode and p._sitstand_rise_ticks == before
        p.update_auto_recover()
        assert not p.recovering_from_fall
        p.step_physics()
    assert p._sitstand_rise_ticks == 0
    p.update_auto_recover()
    assert p.recovering_from_fall and p.ort_session is p.standing_session


def test_sitstand_rejects_premature_walk_with_no_residual_and_clears_on_reset(ip, sitstand_policy):
    p = sitstand_policy
    p.toggle_sit()
    p.data.qpos[2] = 0.060

    # Premature walk while seated leaves no residual command
    p.set_vel_cmd(0.25, 0.0, 0.1, run=True)
    assert p.sit_mode and p.ort_session is p.sit_session
    assert not p.vel_cmd.any() and not p.run_requested

    # Premature walk during rise leaves no residual command and cannot switch early
    p.toggle_sit()
    assert p._sitstand_rise_ticks > 0
    p.set_vel_cmd(0.30, 0.0, 0.0, run=True)
    assert p.current_policy == "sit" and p.ort_session is p.sit_session
    assert not p.vel_cmd.any() and not p.run_requested and not p.command.any()
    assert not p._permit_entry("kick_left")

    # Reset clears active rise state cleanly
    p.reset_skill_state()
    assert p._sitstand_rise_ticks == 0

    # After upright completion, fresh walk command switches cleanly to walking
    p.data.qpos[2] = 0.116
    for _ in range(10):
        p.update_auto_recover()
    p.toggle_sit()
    p.data.qpos[2] = 0.060
    p.toggle_sit()
    p.data.qpos[2] = 0.116
    p.update_auto_recover()
    assert p._sitstand_rise_ticks == 0
    p.set_vel_cmd(0.20, 0.0, 0.0)
    assert p.current_policy == "walking" and p.ort_session is p.walking_session
    np.testing.assert_allclose(p.command[:3], [0.20, 0.0, 0.0])


def test_legacy_one_way_sit_never_arms_sitstand_rise_guard(sitstand_policy):
    p = sitstand_policy
    p.is_sitstand = False
    p.toggle_sit()
    p.toggle_sit()
    assert p._sitstand_rise_ticks == 0 and p.current_policy == "standing"


def test_line_tracking_needs_timed_stop_and_verified_model(ip, tmp_path):
    with pytest.raises(ValueError, match="timed-run-stop"):
        ip.PolicyInference(None, None, track_run_line=True)
    bad = tmp_path / "model_1250.onnx"
    bad.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="1250"):
        ip.PolicyInference(None, None, running_onnx_path=bad, auto_recover=True,
                           skill_profile="latency", timed_run_stop=True, track_run_line=True)


@pytest.mark.parametrize("lag", [False, True])
def test_line_tracking_observations_history_and_release(ip, timed_policy, lag):
    from unittest.mock import Mock
    from mjlab_microduck.bilateral import OBS_PERM, OBS_SIGN, JOINT_PERM, JOINT_SIGN

    p = timed_policy
    p.level_run_head = False
    p.skill_profile = "latency" if lag else "nominal"
    p.run_line = ip.RunLine()
    p.latency = ip.TrainingLatency(42) if lag else None
    p.ort_session = p.running_session = Mock()
    p.ort_session.get_inputs.return_value = [Mock(name="obs")]
    p.ort_session.get_outputs.return_value = [Mock(name="action")]
    action = np.arange(14, dtype=np.float32)[None, :]
    p.ort_session.run.return_value = [action]
    p.get_observations = lambda: np.r_[np.arange(48, dtype=np.float32), p.command]
    actual = p.infer()
    calls = p.ort_session.run.call_args_list
    assert len(calls) == 2
    first, second = [next(iter(call.args[1].values())) for call in calls]
    np.testing.assert_allclose(first[0, 48:51], [.01, 0, 0])
    np.testing.assert_allclose(second, first[:, OBS_PERM] * OBS_SIGN)
    np.testing.assert_allclose(actual, .5 * (action + action[:, JOINT_PERM] * JOINT_SIGN)[0])
    np.testing.assert_array_equal(p.last_action, actual)
    np.testing.assert_array_equal(p.command, [.5] + [0] * 12)
    p.data.qpos[1] += .05
    for _ in range(5):
        p.set_vel_cmd(.5, run=True)
    p.infer()
    assert p.run_line.twist[0] == pytest.approx(.02)
    assert p.run_line.twist[2] < 0
    assert not lag or p.latency.tick == 2
    assert p.skill_status()["line_tracking"]
    p.set_vel_cmd(0)
    assert not p.run_line.active and p.current_policy == "braking"
    p.infer()
    assert not next(iter(p.ort_session.run.call_args.args[1].values()))[0, 48:].any()
    np.testing.assert_array_equal(p.last_action, action[0])


def test_line_tracking_reset_on_override_or_recovery(ip, timed_policy):
    p = timed_policy
    p.run_line = ip.RunLine()
    for speed, yaw, run in [(.5, .3, True), (.35, 0, False), (-.2, 0, True)]:
        p.set_vel_cmd(.5, run=True)
        p.run_line.update(p.current_policy, p.command, p.data.qpos)
        assert p.run_line.active
        p.set_vel_cmd(speed, 0., yaw, run=run)
        assert not p.run_line.active
    p.set_vel_cmd(.5, run=True)
    p.run_line.update(p.current_policy, p.command, p.data.qpos)
    p.data.qpos[2] = .07
    p.update_auto_recover()
    assert p.recovering_from_fall and not p.run_line.active
    p.run_line.update("running", np.r_[.5, np.zeros(12)], p.data.qpos)
    p.reset_skill_state()
    assert not p.run_line.active


def test_walk_line_uses_walking_actor_and_clears_on_release(ip, timed_policy):
    from unittest.mock import Mock

    p = timed_policy
    p.run_line = ip.RunLine(include_walk=True)
    p.level_run_head = False
    p.walking_session = Mock()
    p.walking_session.get_inputs.return_value = [Mock()]
    p.walking_session.get_outputs.return_value = [Mock()]
    p.walking_session.run.return_value = [np.zeros((1, 14), np.float32)]
    p.get_observations = lambda: np.r_[np.zeros(48, np.float32), p.command]
    p.set_vel_cmd(.35)
    p.infer()
    p.data.qpos[1] += .1
    p.set_vel_cmd(.35)
    p.infer()
    assert p.walking_session.run.call_count == 4 and p.run_line.twist[2] < 0.
    assert p.run_line.mirror_weight == .5
    p.set_vel_cmd(.5, run=True)
    assert p.run_line.active and p.current_policy == "running"
    np.testing.assert_array_equal(p.run_line.origin, [0., 0.])
    p.set_vel_cmd(.35)
    p.set_vel_cmd(0.)
    assert not p.run_line.active and p._run_stop is None
    assert p.current_policy == "standing"
