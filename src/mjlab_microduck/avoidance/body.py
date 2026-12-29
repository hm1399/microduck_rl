"""Batched execution of the three locked 61 → 14 controllers on the ground-contact duck."""
from __future__ import annotations

from copy import deepcopy

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab_microduck.robot.microduck_constants import MICRODUCK_STANDUP_ROBOT_CFG
from mjlab_microduck.skill_contract import DECIMATION, DT, HOME, JOINTS, PHYSICS_LAG
from mjlab_microduck.tasks.mdp import _servo_joint_ids, _servo_joint_pos, _servo_joint_vel
from mjlab_microduck.tasks.microduck_velocity_env_cfg import make_microduck_velocity_sym_env_cfg


def make_plant(size, device, seed):
    cfg = deepcopy(make_microduck_velocity_sym_env_cfg())
    cfg.seed = seed
    robot = deepcopy(MICRODUCK_STANDUP_ROBOT_CFG)
    actuator, = robot.articulation.actuators
    # Own the mixed delay queues on the two actual clocks below. A second delay
    # inside the actuator would also be advanced by partial resets of other rows.
    actuator.delay_min_lag = actuator.delay_max_lag = 0
    actuator.vin_range = (7.4, 7.4)
    actuator.vin_drop_gain_range = (.1, .1)
    cfg.scene.entities = {"robot": robot}
    cfg.scene.sensors = tuple(s for s in cfg.scene.sensors if s.name == "feet_ground_contact")
    cfg.scene.num_envs = size
    cfg.events = {"expand_bam_friction_fields": cfg.events["expand_bam_friction_fields"]}
    # The upper task owns the observations, commands, scoring and reset. Do not
    # apply a second locomotion task, command resampling or random pushes.
    cfg.observations, cfg.rewards, cfg.commands = {}, {}, {}
    cfg.curriculum, cfg.terminations, cfg.metrics = {}, {}, {}
    cfg.auto_reset = False
    if cfg.decimation != DECIMATION or cfg.sim.mujoco.timestep != DT:
        raise ValueError("Incompatible simulation clock")
    return ManagerBasedRlEnv(cfg, device=device)


class Body:
    def __init__(self, size, device, seed, lower):
        self.size, self.device, self.lower = size, device, lower
        self.env = make_plant(size, device, seed)
        self.robot = self.env.scene["robot"]
        self.d = self.env.sim.data
        m = self.env.sim.mj_model
        self.servos = _servo_joint_ids(self.env, self.robot)
        if tuple(self.robot.joint_names[i] for i in self.servos) != JOINTS or m.nq != 21:
            raise ValueError("Wrong calibrated model or servo order")
        self.head = [JOINTS.index(x) for x in ("neck_pitch", "head_pitch", "head_yaw", "head_roll")]
        self.home = torch.tensor(HOME, device=device)
        self.site, self.trunk = m.site("robot/tof").id, m.body("robot/trunk_base").id
        self.gyro = int(m.sensor("robot/imu_ang_vel").adr[0])
        self.ids = torch.arange(size, device=device)
        self.late = self.ids % 2 == 1
        self.feet = [m.geom("robot/"+side+"_foot_collision").id for side in ("left","right")]
        self.floor = m.geom("terrain").id
        self.qpos_ids = [int(m.joint("robot/"+name).qposadr[0]) for name in JOINTS]
        self.limits = torch.tensor([m.joint("robot/"+name).range.tolist() for name in JOINTS],
                                   device=device)
        # The plane is attached to the static "terrain" body, not to body zero.
        geoms = m.body_rootid[m.geom_bodyid] == m.body_rootid[self.trunk]
        if geoms[self.floor] or not all(geoms[k] for k in self.feet):
            raise ValueError("Wrong calibrated robot geometry")
        self.geoms = torch.tensor(geoms.nonzero()[0], device=device)
        self.local = torch.as_tensor(m.geom_aabb[geoms], device=device, dtype=torch.float32)
        self.history = torch.zeros((size, PHYSICS_LAG[1]+1, len(JOINTS)), device=device)
        self.previous = torch.zeros((size, 34), device=device)
        self.last = torch.zeros((size, len(JOINTS)), device=device)
        self.imu = torch.zeros((size, 2), dtype=torch.bool, device=device)
        self.ticks = torch.zeros_like(self.ids)
        self.rest = torch.zeros_like(self.ids)
        self.last_lags = torch.zeros((size, DECIMATION), device=device, dtype=torch.long)
        self.yaw = torch.zeros(size, device=device)
        self.last_obs = torch.zeros((size, 61), device=device)

    def reset(self, ids, angle, noise):
        e = self.env
        # Calling e.reset() writes *all* actuator targets; reset only the requested rows.
        e.sim.reset(ids)
        e.scene.reset(ids)
        e.action_manager.reset(ids)
        self.d.qpos[ids, :3] = 0.
        self.d.qpos[ids, 2] = .12
        self.d.qpos[ids, 3:7] = 0.
        self.d.qpos[ids, 3] = (angle/2).cos()
        self.d.qpos[ids, 6] = (angle/2).sin()
        self.d.qpos[ids[:, None], self.qpos_ids] = self.home + noise
        self.d.qvel[ids] = 0.
        for field in (self.history, self.previous, self.last, self.imu, self.ticks,
                      self.rest, self.yaw, self.last_obs, self.last_lags):
            field[ids] = 0
        e.sim.forward()

    def read(self):
        angular = self.d.sensordata[:, self.gyro:self.gyro+3]
        gravity = -self.d.xmat[:, self.trunk, 2]
        positions = _servo_joint_pos(self.env, self.robot)-self.home
        speeds = _servo_joint_vel(self.env, self.robot)
        return torch.cat((angular, gravity, positions, speeds), dim=1)

    def lower_action(self, twist, look):
        current = self.read()
        lag = torch.randint(2, (self.size, 2), device=self.device).bool()
        self.imu = torch.where((self.ticks % 64 == 0)[:, None], lag, self.imu)
        delayed = self.late & (self.ticks != 0)
        av = torch.where((delayed & self.imu[:, 0])[:, None], self.previous[:, :3], current[:, :3])
        g = torch.where((delayed & self.imu[:, 1])[:, None], self.previous[:, 3:6], current[:, 3:6])
        speed = torch.where(delayed[:, None], self.previous[:, 20:34], current[:, 20:34])
        self.previous = current
        rest = torch.zeros((self.size, 10), device=self.device)
        rest[:, 2] = look
        obs = torch.cat((av, g, current[:, 6:20], speed, self.last, twist, rest), dim=1)
        self.last_obs = obs
        moving = twist.ne(0.).any(1)
        # A recovery event terminates the upper task before a new movement may run.
        action = torch.where(moving[:, None], self.lower[0](obs), self.lower[1](obs))
        self.last = action
        return action

    def bounds(self):
        rot = self.d.geom_xmat[:, self.geoms, :2]
        center = self.d.geom_xpos[:, self.geoms, :2] + (rot*self.local[:, None, :3]).sum(-1)
        extent = (rot.abs()*self.local[:, None, 3:]).sum(-1)
        # geom_xpos corresponds to the beginning of this 5 ms solve. Both
        # endpoints are considered by the task (including the final forward).
        return torch.cat(((center-extent).amin(1), (center+extent).amax(1)), dim=1)


    def contacts(self):
        c = self.d.contact
        n = self.d.nacon
        valid = torch.arange(c.geom.shape[0], device=self.device) < n[0]
        floor = valid & ((c.geom == self.floor).any(1))
        other = torch.where(c.geom[:, 0] == self.floor, c.geom[:, 1], c.geom[:, 0])
        left = floor & (other == self.feet[0])
        right = floor & (other == self.feet[1])
        hits = torch.stack((left, right, floor & ~(left | right)), 1).int()
        counts = torch.zeros((self.size, 3), device=self.device, dtype=hits.dtype)
        counts.index_add_(0, c.worldid.long().clamp(0, self.size-1), hits)
        return counts[:, :2].gt(0).all(1), counts[:, 2].gt(0) | (n[0] >= c.geom.shape[0])

    def advance(self, twist, look, sensor=None):
        action = self.lower_action(twist, look)
        e = self.env
        fail = torch.zeros_like(self.late)
        both = torch.ones_like(fail)
        for i in range(DECIMATION):
            self.history = torch.roll(self.history, 1, dims=1)
            self.history[:, 0] = action
            lag = torch.randint(PHYSICS_LAG[0], PHYSICS_LAG[1]+1, (self.size,), device=self.device)
            lag = torch.where(self.late, torch.minimum(lag, DECIMATION*self.ticks+i), 0)
            self.last_lags[:, i] = lag
            e.action_manager.process_action(self.history[self.ids, lag])
            e.action_manager.apply_action()
            e.scene.write_data_to_sim()
            e.sim.step()
            e.scene.update(dt=DT)
            supported, impact = self.contacts()
            both &= supported
            # These kinematics are the start of the solve. The integrated joint
            # limits, height and tilt below also include the end of each solve.
            if sensor is not None:
                sensor(i)
            q = self.d.qpos
            joints = q[:, self.qpos_ids]
            violation = ((joints < self.limits[:, 0]) | (joints > self.limits[:, 1])).any(1)
            cosine = 1 - 2*q[:, 4:6].square().sum(-1)
            fail |= impact | violation | (q[:, 2] < .085) | (cosine < .76604444)
            up = self.d.xmat[:, self.trunk, 2, 1:]
            omega = self.d.sensordata[:, self.gyro+1:self.gyro+3]
            self.yaw += DT * (omega*up).sum(-1) / up.square().sum(-1).clamp_min(.5)
        e.sim.forward()
        if sensor is not None:
            sensor(DECIMATION)
        self.ticks.add_(1)
        # Slice the mjlab TorchArray proxies before tensor-list operations.
        q, v = self.d.qpos[:], self.d.qvel[:]
        quiet = (both & (q[:, 2] >= .10) & (self.d.xmat[:, self.trunk, 2, 2] >= .96592583)
                 & (v[:, :2].norm(dim=1) <= .08) & (v[:, 3:6].norm(dim=1) <= .3)
                 & ~twist.ne(0.).any(1) & ~fail)
        self.rest = torch.where(quiet, self.rest+1, 0)
        finite = torch.isfinite(torch.cat((action, q, v, self.last_obs), -1)).all()
        if not finite:
            raise FloatingPointError("Non-finite frozen body transition")
        return fail, both
