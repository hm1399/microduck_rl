"""Torch-free contract shared by the training tasks and the CPU simulator."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

DT = 0.005
DECIMATION = 4
CONTROL_DT = DT * DECIMATION
PHYSICS_LAG = (3, 6)
JOINTS = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)
HOME = (0., -.0873, -.4579, -.0049, .4530, .3491, .3491, 0., 0.,
        0., .0873, .4579, .0049, -.4530)
OBS = ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel",
       "actions", "command", "head_command", "body_command")
COMMANDS = ("twist", "head_pose", "body_pose")
ACTION_SCALE = 1.0
WALK_SPEED = 0.35
RUN_SPEED = 0.50
RUN_STOP_MIN = 16
RUN_STOP_LIMIT = 24
RUN_STOP_SPEED = .14
RUN_STOP_STREAK = 2
RUN_STOP_ANGULAR = .8


@dataclass
class RunStop:
    """One unassisted stop. Count executed actions, never joystick packets."""

    ticks: int = 0
    slow_ticks: int = 0

    def advance(self, speed_xy):
        self.ticks += 1
        self.slow_ticks = self.slow_ticks + 1 if speed_xy <= RUN_STOP_SPEED else 0

    def ready(self, angular):
        return self.ticks >= RUN_STOP_LIMIT or (
            self.ticks >= RUN_STOP_MIN and self.slow_ticks >= RUN_STOP_STREAK
            and angular <= RUN_STOP_ANGULAR
        )


def check_normalizer(path):
    """Check the exported actor uses its own 61D observation statistics."""
    import onnx

    graph = onnx.load(str(path), load_external_data=False).graph
    # scripts/export.py currently emits (obs - mean) / (std + epsilon).
    # Inspect connected nodes rather than relying on generated tensor names.
    initial = {t.name: t for t in graph.initializer}
    input_name = graph.input[0].name
    for sub in graph.node:
        if sub.op_type != "Sub" or sub.input[0] != input_name or sub.input[1] not in initial:
            continue
        for div in graph.node:
            if div.op_type != "Div" or div.input[0] != sub.output[0] or div.input[1] not in initial:
                continue
            mean, scale = (onnx.numpy_helper.to_array(initial[n.input[1]]) for n in (sub, div))
            if (mean.shape in ((61,), (1, 61)) and scale.shape == mean.shape
                    and np.isfinite(mean).all() and np.isfinite(scale).all() and (scale > 0).all()
                    and any(div.output[0] in node.input for node in graph.node)):
                return
    raise ValueError(f"{path}: missing or invalid exported observation normalizer")


def check_session(session, name, path=None):
    """Reject same-size but semantically incompatible exports before switching."""
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if (len(inputs) != 1 or len(outputs) != 1 or inputs[0].shape != [1, 61]
            or outputs[0].shape != [1, 14]
            or any(node.type != "tensor(float)" for node in inputs + outputs)):
        raise ValueError(f"{name}: expected float32 [1, 61] -> [1, 14]")
    meta = session.get_modelmeta().custom_metadata_map
    for key, expected in (("joint_names", JOINTS), ("observation_names", OBS), ("command_names", COMMANDS)):
        if tuple(meta.get(key, "").split(",")) != expected:
            raise ValueError(f"{name}: incompatible or missing {key}")
    pose = np.fromstring(meta.get("default_joint_pos", ""), sep=",")
    # Official exporter rounds this metadata to three decimal places.
    if pose.shape != (14,) or not np.allclose(pose, HOME, atol=0.00051, rtol=0):
        raise ValueError(f"{name}: incompatible HOME")
    if float(meta.get("action_scale", "nan")) != ACTION_SCALE:
        raise ValueError(f"{name}: incompatible action scale")
    if path is not None:
        check_normalizer(path)
    sample = np.zeros((1, 61), dtype=np.float32)
    sample[0, 5] = -1
    if not np.isfinite(session.run(None, {inputs[0].name: sample})[0]).all():
        raise ValueError(f"{name}: nonfinite output")


@dataclass(frozen=True)
class Skill:
    session: str
    start_at_rest: bool = False


SKILLS = {
    "standing": Skill("standing"),
    "walking": Skill("walking"),
    "running": Skill("running"),
    "braking": Skill("running"),
    "recovering": Skill("standing"),
    "kick_left": Skill("kick_left", True),
    "kick_right": Skill("kick_right", True),
    "roulade": Skill("roulade", True),
    "ground_pick": Skill("ground_pick", True),
    "sit": Skill("sit", True),
    "slope": Skill("slope", True),
}


class SkillGate:
    """Readiness is measured once per policy tick, never per UDP packet."""

    def __init__(self):
        self.rest_ticks = self.upright_ticks = 0
        self.waiting = False
        self.reason = ""
        self.needs_stop = False

    def observe(self, *, height, tilt, speed, angular, supported, idle):
        upright = height >= .10 and tilt <= 15
        self.upright_ticks = self.upright_ticks + 1 if upright else 0
        quiet = upright and speed <= .08 and angular <= .3 and supported and idle
        self.rest_ticks = self.rest_ticks + 1 if quiet else 0

    def permits(self, name, *, busy=False):
        if busy:
            self.reason = "another skill or recovery is active"
        elif SKILLS[name].start_at_rest and self.rest_ticks < 10:
            self.reason = "stop first and hold a stable two-foot stance for 0.20 s"
        elif name == "running" and self.upright_ticks < 3:
            self.reason = "waiting for upright posture"
        else:
            self.reason = ""
        return not self.reason

    def select(self, current, requested, twist, *, active_vx):
        """Walk ↔ run may share momentum. Opposing commands need a stop."""
        if requested == "standing":
            self.needs_stop = False
        elif twist[0] <= 0 and (current == "braking" or (current == "running" and active_vx > 0)):
            self.needs_stop = True
        elif twist[0] > 0 or self.rest_ticks >= 10:
            self.needs_stop = False
        if self.needs_stop:
            self.reason = "waiting for a stable stop before reversing"
            self.waiting = True
        elif requested == "running" and current != "running" and not self.permits("running"):
            self.waiting = True
        else:
            self.reason = ""
            self.waiting = False
        return "standing" if self.waiting else requested


class TrainingLatency:
    """Reproduce the delay distribution in the flat locomotion config.

    Targets use the physics clock. IMU and servo observations use the policy
    clock. No smoothing is applied. Reset history is filled by the first sample.
    """

    def __init__(self, seed=42):
        self.seed = seed
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self.targets = deque(maxlen=PHYSICS_LAG[1] + 1)
        self.observations = deque(maxlen=2)
        self.tick = 0
        self.pending = None

    def physics_target(self):
        if self.pending is None:
            return None
        self.targets.append(self.pending)
        lag = self.rng.integers(PHYSICS_LAG[0], PHYSICS_LAG[1] + 1)
        return self.targets[max(0, len(self.targets) - 1 - lag)]

    def observe(self, current):
        if self.tick % 64 == 0:
            self.imu_lag = self.rng.integers(0, 2, size=2)
        self.tick += 1
        self.observations.append(current.copy())
        previous = self.observations[0]
        for lag, offset in zip(self.imu_lag, (0, 3), strict=True):
            if lag:
                current[offset:offset + 3] = previous[offset:offset + 3]
        # base angular velocity, gravity, joint positions, joint velocities.
        current[20:34] = previous[20:34]
        return current
