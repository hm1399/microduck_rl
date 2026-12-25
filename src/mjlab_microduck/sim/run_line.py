"""Opt-in simulator line following for the exported Run-Stop v5 1250 actor.

Position and heading come from MuJoCo, not the 61-D policy input. This is
a closed-loop simulator experiment, separate from raw actor evaluation.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

from mjlab_microduck.bilateral import JOINT_PERM, JOINT_SIGN, OBS_PERM, OBS_SIGN
from mjlab_microduck.skill_contract import CONTROL_DT, RUN_SPEED, WALK_SPEED

RUNNER_SHA256 = "0b2c579858b8d1470560503861e9030243deba49e6127bf101a0c10886fdbb7d"
WALKER_SHA256 = "926f39a56f7da60f739b0a168bdcdbd03af7a3c41eb6d93d813d4794f05b9af9"
_OBS_SIGN = np.asarray(OBS_SIGN, dtype=np.float32)
_ACT_SIGN = np.asarray(JOINT_SIGN, dtype=np.float32)


def check_runner(path, *, walker=None):
    if not path or hashlib.sha256(Path(path).read_bytes()).hexdigest() != RUNNER_SHA256:
        raise ValueError("Line tracking requires the verified Run-Stop v5 model_1250.onnx")
    if walker is not None and hashlib.sha256(Path(walker).read_bytes()).hexdigest() != WALKER_SHA256:
        raise ValueError("--track-forward-line requires the verified Velocity-Sym v1 walker")


def _wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def _heading(pose):
    w, x, y, z = pose[3:7]
    return math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))


class RunLine:
    """One course per continuous straight request. Advance only at policy ticks."""

    def __init__(self, *, include_walk=False):
        self.include_walk = include_walk
        self.reset()

    def reset(self):
        self.idle_heading = None
        self.origin = None
        self.course = None
        self.speed = 0.
        self.angle = 0.
        self.twist = None
        self.mirror_weight = 0.

    @property
    def active(self):
        return self.origin is not None

    def eligible(self, mode, command):
        run = mode == "running" and command[0] == RUN_SPEED
        walk = (self.include_walk and mode == "walking"
                and math.isclose(command[0], WALK_SPEED, abs_tol=1e-7))
        return (run or walk) and not np.any(command[1:])

    def update(self, mode, command, pose):
        """Use the simulated trunk pose before this tick. Never modify the request."""
        if not np.isfinite(pose).all() or not np.isfinite(command).all():
            self.reset()
            raise ValueError("Nonfinite simulated pose or command")
        if not self.eligible(mode, command):
            if self.active:
                self.reset()
            if mode == "standing" and not np.any(command):
                if self.idle_heading is None:
                    self.idle_heading = _heading(pose)
            else:
                self.idle_heading = None
            self.speed = float(np.clip(command[0], 0., RUN_SPEED)) if mode in ("walking", "running") else 0.
            return

        yaw = _heading(pose)
        if not self.active:
            self.origin = pose[:2].copy()
            self.course = yaw
            # Include small settling rotations while standing. Never pull a
            # relocated or turned robot back onto the previous course.
            if self.idle_heading is not None:
                drift = _wrap(self.idle_heading - yaw)
                if abs(drift) <= math.radians(5):
                    self.course += .5 * drift
            self.idle_heading = None
        dx, dy = pose[:2] - self.origin
        across = math.cos(self.course) * dy - math.sin(self.course) * dx
        # Smooth only the measured yaw error over the gait cycle, never actions.
        self.angle = _wrap(self.angle + _wrap(yaw - self.course - self.angle) * CONTROL_DT / (.08 + CONTROL_DT))
        aim = self.angle + np.clip(across, -.45, .45)  # 1 rad/m of lateral error
        turn = float(np.clip(-4. * aim, -1., 1.))
        self.speed = WALK_SPEED if mode == "walking" else min(RUN_SPEED, self.speed + .5 * CONTROL_DT)
        self.twist = (self.speed, .10 * turn, .65 * turn)
        # The walker responds to twist on its own. Keep its blend symmetric.
        self.mirror_weight = .5 if mode == "walking" else float(np.clip(.5 + .9 * turn, 0., 1.))

    def predict(self, session, obs_batch):
        """Run the same frozen actor on both views of one delayed observation."""
        name = session.get_inputs()[0].name
        outputs = [session.get_outputs()[0].name]
        weight = self.mirror_weight
        if weight < 1.:
            direct = session.run(outputs, {name: obs_batch})[0]
            if weight == 0.:
                return direct
        reflected = obs_batch[:, OBS_PERM] * _OBS_SIGN
        mirrored = session.run(outputs, {name: reflected})[0][:, JOINT_PERM] * _ACT_SIGN
        if weight == 1.:
            return mirrored
        return (1. - weight) * direct + weight * mirrored
