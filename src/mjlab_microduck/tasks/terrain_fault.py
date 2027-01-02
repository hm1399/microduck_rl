"""Bounded, device-local history for terrain training. Never drives a reset."""
from __future__ import annotations

import json
import math

import torch
from mjlab.envs.mdp.events import push_by_setting_velocity


class FaultHistory:
    """Store 16 physics samples (80 ms). Read only one row back on failure."""

    capacity = 16

    def __init__(self, env):
        self.feet = tuple(env.sim.mj_model.site("robot/" + name).id
                          for name in ("left_foot", "right_foot"))
        self.push = torch.zeros((env.num_envs, 4), device=env.device)
        self.push[:, 0] = -1
        self.cursor = 0
        self.size = 0

    @torch.no_grad()
    def record(self, env, term):
        sim = env.sim.data
        robot = env.scene["robot"]
        act, = robot.actuators
        contacts = env.scene.sensors["feet_ground_contact"].data
        origin = env.scene.env_origins
        self.append({
            "episode_tick": env.episode_length_buf,
            "origin": origin,
            "column": env.scene.terrain.terrain_types,
            "twist": term.command,
            "action": env.action_manager.action,
            "sampled_lag": act._delay_buffer.current_lags,
            "immediate": act._immediate_rows & act._immediate_gate,
            "target": act.last_terrain_target,
            "ctrl": sim.ctrl,
            "torque": sim.actuator_force,
            "qpos": sim.qpos,
            "qvel": sim.qvel,
            "qacc": sim.qacc,
            "constraint": sim.qfrc_constraint,
            "solver_niter": sim.solver_niter,
            "foot_site_w": sim.site_xpos[:, self.feet],
            "foot_contact": contacts.found,
            "foot_force": contacts.force,
            "gyro": sim.sensordata[:, term.gyro:term.gyro+3],
            "up": sim.xmat[:, term.trunk, 2, :],
            "bad_imu": term.bad_imu,
            "push_tick_dv": self.push,
        })

    def append(self, fields):
        parts = [x.reshape(x.shape[0], -1) for x in fields.values()]
        if not self.size:
            self.widths = {key: x.shape[1] for key, x in zip(fields, parts, strict=True)}
            self.buffer = torch.empty((self.capacity, len(parts[0]), sum(self.widths.values())),
                                      device=parts[0].device, dtype=torch.float32)
            print(f"[terrain-history] armed rows={len(parts[0])} samples={self.capacity}"
                  f" fields={len(parts)}", flush=True)
        torch.cat(parts, dim=1, out=self.buffer[self.cursor])
        self.cursor = (self.cursor + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def frames(self, row, step, decimation):
        history = self.buffer[:, row].cpu().tolist()
        # Stop at the latest reset of this row, even when two one-tick
        # episodes follow each other. Other rows may reset independently.
        frames = []
        for age in range(self.size):
            data = history[(self.cursor - 1 - age) % self.capacity]
            frame = dict(step=step-age//decimation, substep=decimation-age%decimation, row=row)
            start = 0
            for field, width in self.widths.items():
                frame[field] = [v if math.isfinite(v) else str(v)
                                for v in data[start:start+width]]
                start += width
            # Pushes run after a control step, possibly after an automatic
            # reset. A push earlier than this episode must not be attributed
            # to a new spawn on the same row.
            push = frame.get("push_tick_dv")
            if push and push[0] < frame["step"] - 1 - frame["episode_tick"][0]:
                frame["push_tick_dv"] = [-1, 0, 0, 0]
            frames.append(frame)
            if frame["episode_tick"] == [0] and frame["substep"] == 1:
                break
        return frames[::-1]

    def emit(self, row, step, decimation):
        frames = self.frames(row, step, decimation)
        for index, frame in enumerate(frames):
            frame.update(index=index, total=len(frames))
            print("[terrain-history] " + json.dumps(frame, allow_nan=False,
                                                    separators=(",", ":")), flush=True)


def record_heading_sample(env):
    term = env.command_manager.get_term("twist")
    value = term.sample(env.sim.data)
    if not term._reported_fault:
        if not hasattr(term, "fault_history"):
            term.fault_history = FaultHistory(env)
        term.fault_history.record(env, term)
    return value


def recorded_push(env, env_ids, velocity_range, asset_cfg):
    """Preserve the original random draw and measure the actual root velocity change."""
    term = env.command_manager.get_term("twist")
    history = getattr(term, "fault_history", None)
    if history is None or term._reported_fault:
        return push_by_setting_velocity(env, env_ids, velocity_range, asset_cfg)
    robot = env.scene[asset_cfg.name]
    # The derived velocity is stale until the next forward pass. Read the
    # translational DOFs that write_root_velocity actually modifies.
    velocity = env.sim.data.qvel
    xyz = robot.data.indexing.free_joint_v_adr[:3]
    before = velocity[env_ids][:, xyz]
    push_by_setting_velocity(env, env_ids, velocity_range, asset_cfg)
    history.push[env_ids, 0] = env.common_step_counter
    history.push[env_ids, 1:] = velocity[env_ids][:, xyz] - before
