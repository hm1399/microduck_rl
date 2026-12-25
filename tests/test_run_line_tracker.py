"""Course invariance and the bilateral convention, independent of policy weights."""
import math

import numpy as np
import pytest

from mjlab_microduck.bilateral import JOINT_PERM, JOINT_SIGN, OBS_PERM, OBS_SIGN
from mjlab_microduck.sim.run_line import RunLine, check_runner
from mjlab_microduck.skill_contract import CONTROL_DT, HOME, RUN_SPEED


def pose(yaw=0., x=0., y=0.):
    return np.array([x, y, .12, math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)])


RUN = np.array([RUN_SPEED] + [0.] * 12)
IDLE = np.zeros(13)


def test_bilateral_mirror_is_involutive_and_preserves_home_and_commands():
    for order, signs in ((JOINT_PERM, JOINT_SIGN), (OBS_PERM, OBS_SIGN)):
        row = np.arange(len(order)) + 1
        np.testing.assert_array_equal((row[order] * signs)[order] * signs, row)
    np.testing.assert_allclose(np.asarray(HOME)[JOINT_PERM] * JOINT_SIGN, HOME)
    assert OBS_PERM[48:] == list(range(48, 61))
    assert OBS_SIGN[48:] == [1, -1, -1, 1, 1, -1, -1, 1, -1, 1, -1, 1, -1]
    assert OBS_SIGN[:6] == [-1, 1, -1, 1, -1, 1]


def test_simulator_matches_torch_training_reflection():
    import torch
    from tensordict import TensorDict

    from mjlab_microduck.tasks.symmetry import microduck_vel_symmetry

    x = torch.arange(122, dtype=torch.float32).view(2, 61)
    y = torch.arange(28, dtype=torch.float32).view(2, 14)
    obs = TensorDict(dict(actor=x, critic=x), batch_size=[2])
    aug, actions = microduck_vel_symmetry(None, obs, y)
    np.testing.assert_array_equal(aug["actor"][2:], x.numpy()[:, OBS_PERM] * OBS_SIGN)
    np.testing.assert_array_equal(actions[2:], y.numpy()[:, JOINT_PERM] * JOINT_SIGN)


@pytest.mark.parametrize("rotation", [0., 1.3, math.pi - .01, -math.pi + .01])
def test_course_is_local_and_handles_wrapped_yaw(rotation):
    line = RunLine()
    line.update("standing", IDLE, pose(rotation - .02))
    line.update("standing", IDLE, pose(rotation + .01))
    line.update("running", RUN, pose(rotation + .02, 3., 1.))
    assert math.cos(line.course - rotation) == pytest.approx(1.)
    assert line.angle == pytest.approx(.004)
    assert line.twist[0] == pytest.approx(CONTROL_DT * .5)
    for _ in range(80):
        line.update("running", RUN, pose(rotation, 3. - .2*math.sin(rotation), 1. + .2*math.cos(rotation)))
    assert line.twist == pytest.approx((.5, -.08, -.52))
    assert line.mirror_weight == 0.
    line.update("running", RUN, pose(rotation, 3. + math.sin(rotation), 1. - math.cos(rotation)))
    assert line.twist == pytest.approx((.5, .1, .65))
    assert line.mirror_weight == 1.


def test_walk_handoff_and_turn_take_priority_over_old_heading():
    line = RunLine()
    line.update("standing", IDLE, pose())
    line.update("walking", RUN * .7, pose(.4))
    line.update("running", RUN, pose(.5))
    assert line.course == pytest.approx(.5)
    assert line.twist == pytest.approx((.36, 0, 0))
    for i in range(1, len(RUN)):
        cmd = RUN.copy()
        cmd[i] = .01
        line.update("running", cmd, pose(.6))
        assert not line.active
        line.update("running", RUN, pose(.7))
        assert line.course == pytest.approx(.7)
    line.update("standing", IDLE, pose(.7))
    line.update("running", RUN, pose(1.8))
    assert line.course == pytest.approx(1.8)
    line.reset()
    assert not line.active and line.twist is None and line.course is None


@pytest.mark.parametrize("mode", ["walking", "standing", "braking", "recovering", "sit"])
def test_no_steering_outside_running(mode):
    line = RunLine()
    line.update("running", RUN, pose())
    line.update(mode, IDLE, pose())
    assert not line.active and line.twist is None
    for speed in (.2, -.5, .6, 0.):
        line.update("running", RUN * (speed / .5), pose())
        assert not line.active


def test_bad_pose_and_wrong_weight_rejected(tmp_path):
    line = RunLine()
    line.update("running", RUN, pose())
    with pytest.raises(ValueError, match="Nonfinite"):
        line.update("running", RUN, pose(x=np.nan))
    assert not line.active
    path = tmp_path / "model_1250.onnx"
    path.write_bytes(b"not a verified model")
    with pytest.raises(ValueError, match="1250"):
        check_runner(path)


def test_continuous_mode_keeps_first_forward_course_across_shift():
    line = RunLine(include_walk=True)
    walk = np.array([.35] + [0.] * 12, dtype=np.float32)
    line.update("standing", IDLE, pose())
    line.update("walking", walk, pose(.02))
    assert line.active and line.course == pytest.approx(.01)
    assert line.twist[0] == .35 and line.mirror_weight == .5
    line.update("walking", walk, pose(.2, .2, .1))
    assert line.twist[2] < 0. and line.mirror_weight == .5
    line.update("running", RUN, pose(.2, .21, .1))
    assert line.course == pytest.approx(.01)
    assert line.twist[0] == pytest.approx(.36)
    assert line.mirror_weight < .5
    line.update("walking", walk, pose(.25, .31, .12))
    assert line.course == pytest.approx(.01) and line.mirror_weight == .5
    np.testing.assert_array_equal(line.origin, np.zeros(2))
    line.update("walking", np.r_[.32, 0., .85, np.zeros(10)], pose(.35))
    assert not line.active
    line.update("walking", walk, pose(.65, .4, .1))
    assert line.course == pytest.approx(.65)
    for speed in (.34, -.35, .5):
        line.update("walking", np.r_[speed, np.zeros(12)], pose(.4))
        assert not line.active


def test_line_tracking_rejects_wrong_walker(tmp_path, monkeypatch):
    import hashlib
    from mjlab_microduck.sim import run_line
    actor = tmp_path / "actor.onnx"
    actor.write_bytes(b"unit test actor")
    monkeypatch.setattr(run_line, "RUNNER_SHA256", hashlib.sha256(actor.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="Velocity-Sym"):
        check_runner(actor, walker=actor)
