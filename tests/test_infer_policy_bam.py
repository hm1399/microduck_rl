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
