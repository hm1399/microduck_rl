"""Opt-in physical walk-to-run takeovers. The source task is never mutated."""
import json
import os
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from mjlab.managers import RewardTermCfg
from mjlab.managers.recorder_manager import RecorderTerm, RecorderTermCfg

from mjlab_microduck.robot.microduck_constants import MICRODUCK_STANDUP_ROBOT_CFG
from mjlab_microduck.skill_contract import CONTROL_DT, JOINTS, RUN_SPEED

from . import mdp
from .microduck_velocity_env_cfg import (
    MicroduckRunLevelRlCfg, include_nominal_latency, make_microduck_run_level_env_cfg,
)


def load_walk_starts(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"{path}: first run scripts/collect_walk_starts.py --walking <walker.onnx>")
    with np.load(path, allow_pickle=False) as bank:
        pose, velocity, history = (bank[key] for key in ("qpos", "qvel", "actions"))
        support = bank["support"]
        count = len(pose)
        if (tuple(bank["joint_names"]) != JOINTS or float(bank["control_dt"]) != CONTROL_DT
                or not count or pose.shape != (count, 21) or velocity.shape != (count, 20)
                or history.shape != (count, 3, 14) or support.shape != (count,)
                or set(support.tolist()) != {0, 1}
                or not all(np.isfinite(x).all() for x in (pose, velocity, history))
                or not np.allclose(np.linalg.norm(pose[:, 3:7], axis=1), 1., atol=1e-5)
                or not np.allclose(pose[:, :2], 0) or np.any(abs(pose[:, 2] - .12) > .03)
                or np.any(np.linalg.norm(velocity[:, :3], axis=1) > 1.5)):
            raise ValueError("Incompatible walk takeover bank")
        return pose, velocity, history, support, str(bank["source_sha256"])


class WalkHandoffCommand(mdp.LevelRunVelocityCommand):
    """Restore only at episode reset, after action_manager.reset clears history."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        bank = Path(os.environ.get("MICRODUCK_WALK_BANK", cfg.bank_path))
        pose, velocity, history, support, source = load_walk_starts(bank)
        self.poses, self.speeds, self.actions = (
            torch.as_tensor(a, device=self.device, dtype=torch.float32) for a in (pose, velocity, history)
        )
        self.support = torch.as_tensor(support, device=self.device, dtype=torch.long)
        self.start_side = torch.full((env.num_envs,), -1, device=self.device, dtype=torch.long)
        self.straight = torch.zeros(env.num_envs, dtype=torch.bool, device=self.device)
        self.start_heading = torch.zeros(env.num_envs, device=self.device)
        self.joint_ids, names = self.robot.find_joints(list(JOINTS), preserve_order=True)
        if (tuple(names) != JOINTS or set(self.joint_ids) != set(mdp._servo_joint_ids(env, self.robot))
                or not np.isclose(env.step_dt, CONTROL_DT)):
            raise ValueError("Walking bank and simulation disagree on servo order or control rate")
        print(f"[handoff] {len(pose)} walking states, source SHA256 {source}")

    def reset(self, env_ids):
        # mjlab constructs CommandManager before ActionManager.
        actions = self._env.action_manager
        if tuple(actions.get_term("joint_pos").target_names) != JOINTS:
            raise ValueError("Walking bank order differs from action order")
        info = super().reset(env_ids)
        self.straight[env_ids] = False
        self.start_side[env_ids] = -1
        ids = env_ids[torch.rand(len(env_ids), device=self.device) < self.cfg.walk_fraction].long()
        if not len(ids):
            return info
        rows = torch.randint(len(self.poses), (len(ids),), device=self.device)
        self.start_side[ids] = self.support[rows]
        pose, velocity = self.poses[rows], self.speeds[rows]
        root = pose[:, :7].clone()
        root[:, :3] += self._env.scene.env_origins[ids]
        self.robot.write_root_link_pose_to_sim(root, env_ids=ids)
        # Free joint angular qvel is local, whereas the entity API expects world axes.
        world = torch.cat((velocity[:, :3], mdp.quat_apply(root[:, 3:7], velocity[:, 3:6])), dim=1)
        self.robot.write_root_link_velocity_to_sim(world, env_ids=ids)
        self.robot.write_joint_state_to_sim(pose[:, 7:], velocity[:, 6:], joint_ids=self.joint_ids, env_ids=ids)
        for i, buffer in enumerate((actions.action, actions.prev_action, actions.prev_prev_action)):
            buffer[ids] = self.actions[rows, i]
        self.is_standing_env[ids] = False
        self.is_heading_env[ids] = False
        self.is_world_env[ids] = False
        self._raw_vel_command_b[ids] = 0.
        self._raw_vel_command_b[ids, 0] = RUN_SPEED
        self.vel_command_b[ids] = self._raw_vel_command_b[ids]
        return info

    def _ramp_scale(self):
        # No opening stand/ramp when the preceding policy is already in motion.
        return torch.where(self.start_side >= 0, 1., super()._ramp_scale())

    def _update_command(self):
        super()._update_command()
        # This runs after sim.forward() has updated the newly restored trunk.
        # A new reference is taken only after a turn, stop, or reset.
        vx, vy, yaw = self.command.unbind(-1)
        straight = (vx >= .40) & (vy.abs() < .015) & (yaw.abs() < .03)
        self.start_heading.copy_(torch.where(straight & ~self.straight,
                                             self.robot.data.heading_w, self.start_heading))
        self.straight.copy_(straight)


@dataclass(kw_only=True)
class WalkHandoffCommandCfg(mdp.LevelRunVelocityCommandCfg):
    bank_path: str = "build/walk_starts.npz"
    walk_fraction: float = 0.5

    def build(self, env):
        if not 0 < self.walk_fraction < 1:
            raise ValueError("Keep both ordinary and walking resets")
        return WalkHandoffCommand(self, env)


def make_handoff_env_cfg(play=False):
    cfg = make_microduck_run_level_env_cfg(play=play)
    # Same collision geometry as the three-policy CPU scene, including recovery.
    cfg.scene.entities["robot"] = deepcopy(MICRODUCK_STANDUP_ROBOT_CFG)
    level = cfg.rewards["level_head_running"]
    level.weight = 2.5
    level.params.update(fine_width_deg=10., fine_weight=.65)
    if not play:
        cfg.commands["twist"] = WalkHandoffCommandCfg(**vars(cfg.commands["twist"]))
        cfg.rewards["straight_run_progress"] = RewardTermCfg(
            func=mdp.straight_run_progress, weight=1.25,
        )
    return cfg


HandoffRlCfg = deepcopy(MicroduckRunLevelRlCfg)
HandoffRlCfg.experiment_name = HandoffRlCfg.run_name = "microduck_run_handoff"


class RunLineCommand(WalkHandoffCommand):
    """Remember recent direction for scoring only. No change to the policy input."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.heading_residual = torch.zeros((env.num_envs, 2), device=self.device)

    def reset(self, env_ids):
        info = super().reset(env_ids)
        self.heading_residual[env_ids] = 0.
        return info

    def next_residual(self, heading):
        # Average the two Cartesian components, so crossing ±pi cannot produce
        # a false zero error. At 50 Hz this gives about 0.15 s of history.
        delta = heading - self.start_heading
        current = torch.stack((delta.cos() - 1., delta.sin()), dim=-1)
        return torch.lerp(self.heading_residual, current, .125)

    def _update_command(self):
        # mjlab evaluates rewards before command updates. Commit the sample only
        # here, so reading a reward more than once cannot advance the history.
        previous = self.straight.clone()
        super()._update_command()
        keep = (previous & self.straight).unsqueeze(1)
        value = self.next_residual(self.robot.data.heading_w)
        self.heading_residual.copy_(torch.where(keep, value, 0.))


@dataclass(kw_only=True)
class RunLineCommandCfg(WalkHandoffCommandCfg):
    def build(self, env):
        if not 0 < self.walk_fraction < 1:
            raise ValueError("Keep both ordinary and walking resets")
        return RunLineCommand(self, env)


def make_run_line_env_cfg(play=False):
    """Isolate sustained heading precision from the original Run-Handoff task."""
    cfg = make_handoff_env_cfg(play=play)
    if not play:
        cfg.commands["twist"] = RunLineCommandCfg(**vars(cfg.commands["twist"]))
        cfg.rewards["straight_run_precision"] = RewardTermCfg(
            func=mdp.straight_run_precision, weight=1.25, params={"width_deg": 4.},
        )
    return cfg


RunLineRlCfg = deepcopy(HandoffRlCfg)
RunLineRlCfg.experiment_name = RunLineRlCfg.run_name = "microduck_run_line"


class RunStopCommand(WalkHandoffCommand):
    """Rehearse mid-stride 0.50 m/s -> zero-twist braking while keeping full straight runs."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.stop_countdown = torch.full((env.num_envs,), -1.0, device=self.device)
        self.from_run_stop = torch.zeros(env.num_envs, dtype=torch.bool, device=self.device)

    def _schedule_stop(self, env_ids: torch.Tensor) -> None:
        if not len(env_ids):
            return
        self.stop_countdown[env_ids] = -1.0
        self.from_run_stop[env_ids] = False
        raw = self._raw_vel_command_b[env_ids]
        straight_raw = (
            (~self.is_standing_env[env_ids])
            & (raw[:, 0] >= 0.40)
            & (raw[:, 1].abs() < 0.015)
            & (raw[:, 2].abs() < 0.03)
        )
        chosen = straight_raw & (torch.rand(len(env_ids), device=self.device) < self.cfg.stop_prob)
        stop_ids = env_ids[chosen]
        if not len(stop_ids):
            return
        lo, hi = self.cfg.stop_run_s
        delay = torch.empty(len(stop_ids), device=self.device).uniform_(lo, hi)
        self.stop_countdown[stop_ids] = delay
        self.time_left[stop_ids] = torch.maximum(
            self.time_left[stop_ids], delay + self.cfg.stop_hold_s[1] + self._env.step_dt
        )

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        self._schedule_stop(env_ids)

    def reset(self, env_ids):
        info = super().reset(env_ids)
        self._schedule_stop(env_ids)
        return info

    def _update_command(self):
        active = self.stop_countdown >= 0.0
        if active.any():
            self.time_left[active] = torch.maximum(
                self.time_left[active], self.stop_countdown[active] + self.cfg.stop_hold_s[1]
            )
            self.stop_countdown[active] -= self._env.step_dt
            trigger = active & (self.stop_countdown <= 0.0)
            if trigger.any():
                ids = torch.where(trigger)[0]
                self.stop_countdown[ids] = -1.0
                self.from_run_stop[ids] = True
                self.is_standing_env[ids] = True
                self.is_heading_env[ids] = False
                self.is_world_env[ids] = False
                self._raw_vel_command_b[ids] = 0.0
                self._raw_vel_command_w[ids] = 0.0
                self.vel_command_b[ids] = 0.0
                self.vel_command_w[ids] = 0.0
                h_lo, h_hi = self.cfg.stop_hold_s
                self.time_left[ids] = torch.empty(len(ids), device=self.device).uniform_(h_lo, h_hi)
        super()._update_command()


@dataclass(kw_only=True)
class RunStopCommandCfg(WalkHandoffCommandCfg):
    stop_prob: float = 0.5
    stop_run_s: tuple[float, float] = (1.0, 5.2)
    stop_hold_s: tuple[float, float] = (1.5, 3.0)

    def build(self, env):
        if not 0 < self.walk_fraction < 1:
            raise ValueError("Keep both ordinary and walking resets")
        if not 0.0 < self.stop_prob < 1.0:
            raise ValueError("Keep both mid-run stops and uninterrupted straight runs")
        if not (0.5 <= self.stop_run_s[0] <= self.stop_run_s[1]
                and 0.5 <= self.stop_hold_s[0] <= self.stop_hold_s[1]):
            raise ValueError("Invalid run-stop duration range")
        return RunStopCommand(self, env)


def make_run_stop_env_cfg(play=False):
    """Isolate mid-run zero-command braking and world-level head settling from Run-Handoff."""
    cfg = make_handoff_env_cfg(play=play)
    if not play:
        cfg.commands["twist"] = RunStopCommandCfg(**vars(cfg.commands["twist"]))
        cfg.rewards["run_stop_settle"] = RewardTermCfg(
            func=mdp.run_stop_settle_reward,
            weight=3.0,
            params={"fine_width_deg": 10.0, "fine_weight": 0.65},
        )
    return cfg


RunStopRlCfg = deepcopy(HandoffRlCfg)
RunStopRlCfg.experiment_name = RunStopRlCfg.run_name = "microduck_run_stop"


def make_run_stop_v2_env_cfg(play=False):
    """Isolate 0..6 physics-step actuator lag and 0..1 joint_vel lag coverage from Run-Handoff."""
    cfg = make_handoff_env_cfg(play=play)
    if not play:
        include_nominal_latency(cfg)
    return cfg


RunStopV2RlCfg = deepcopy(HandoffRlCfg)
RunStopV2RlCfg.experiment_name = RunStopV2RlCfg.run_name = "microduck_run_stop_v2"


def make_run_stop_v3_env_cfg(play=False):
    """Keep v2's 0..6 delay envelope and add alternating double-flight running reward."""
    cfg = make_run_stop_v2_env_cfg(play=play)
    if not play:
        cfg.rewards["running_flight_phase"] = RewardTermCfg(
            func=mdp.running_flight_phase_reward,
            weight=1.5,
            params={
                "sensor_name": "feet_ground_contact",
                "min_cmd_vx": 0.40,
                "min_alt_air_s": 0.02,
                "fine_width_deg": 10.0,
                "fine_weight": 0.65,
            },
        )
    return cfg


RunStopV3RlCfg = deepcopy(RunStopV2RlCfg)
RunStopV3RlCfg.experiment_name = RunStopV3RlCfg.run_name = "microduck_run_stop_v3"


def make_run_stop_v4_env_cfg(play=False):
    """Scale running_flight_phase weight (1.5 -> 12.0) with an 80 ms flight-burst cap."""
    cfg = make_run_stop_v3_env_cfg(play=play)
    if not play:
        rf = cfg.rewards["running_flight_phase"]
        rf.weight = 12.0
        rf.params["max_flight_s"] = 0.08
    return cfg


RunStopV4RlCfg = deepcopy(RunStopV3RlCfg)
RunStopV4RlCfg.experiment_name = RunStopV4RlCfg.run_name = "microduck_run_stop_v4"


def make_run_stop_v5_env_cfg(play=False):
    """Calibrate v4's running_flight_phase weight (12.0 -> 5.0) to stay in the 15-20% zero-limit-excess flight basin."""
    cfg = make_run_stop_v4_env_cfg(play=play)
    if not play:
        cfg.rewards["running_flight_phase"].weight = 5.0
    return cfg


RunStopV5RlCfg = deepcopy(RunStopV4RlCfg)
RunStopV5RlCfg.experiment_name = RunStopV5RlCfg.run_name = "microduck_run_stop_v5"


class RunBiasCommand(WalkHandoffCommand):
    """Track signed turn bias for scoring only, without changing the command."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.previous_yaw = torch.zeros_like(self.start_heading)
        self.rate = torch.zeros_like(self.start_heading)
        self.bias = torch.zeros_like(self.start_heading)
        self.elapsed = torch.zeros_like(self.start_heading)

    def reset(self, env_ids):
        info = super().reset(env_ids)
        for state in (self.previous_yaw, self.rate, self.bias, self.elapsed):
            state[env_ids] = 0.
        return info

    def next_rates(self, yaw):
        delta = yaw - self.previous_yaw
        velocity = torch.atan2(delta.sin(), delta.cos()) / self._env.step_dt
        alpha = self._env.step_dt / (.40 + self._env.step_dt)
        rate = torch.lerp(self.rate, velocity, alpha)
        return rate, torch.lerp(self.bias, rate, alpha)

    def _update_command(self):
        # Reward runs before the command manager advances. Peek at next_rates
        # in the reward and commit it exactly once in this hook.
        was_straight = self.straight.clone()
        super()._update_command()
        yaw = self.robot.data.heading_w
        rate, bias = self.next_rates(yaw)
        keep = was_straight & self.straight & torch.isfinite(bias)
        self.rate.copy_(torch.where(keep, rate, 0.))
        self.bias.copy_(torch.where(keep, bias, 0.))
        self.elapsed.copy_(torch.where(keep, self.elapsed + self._env.step_dt, 0.))
        self.previous_yaw.copy_(yaw)


@dataclass(kw_only=True)
class RunBiasCommandCfg(WalkHandoffCommandCfg):
    def build(self, env):
        if not 0 < self.walk_fraction < 1:
            raise ValueError("Keep both ordinary and walking resets")
        return RunBiasCommand(self, env)


class RunBiasRewardRecorder(RecorderTerm):
    """Count actual positive rewards, including steps from unfinished episodes."""

    terms = ("straight_run_progress", "running_flight_phase", "stable_run_direction")
    window = 120  # Five PPO rollouts of 24 steps.

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        names = env.reward_manager.active_terms
        self.indices = torch.tensor([names.index(k) for k in self.terms], device=env.device)
        self.counts = torch.zeros_like(self.indices)
        self.steps = 0

    def record_post_step(self):
        if self.steps >= self.window:
            return
        # mjlab 1.3.0 keeps this weighted, pre-dt buffer through partial resets.
        # Read it once. Re-evaluating after reset would score the next episode.
        values = self._env.reward_manager._step_reward.index_select(1, self.indices)
        self.counts += (values > 0).sum(dim=0)
        self.steps += 1
        if self.steps == self.window:
            counts = dict(zip(self.terms, self.counts.tolist(), strict=True))
            print("[run-bias] positive_steps " + json.dumps(dict(
                samples=self.steps * self._env.num_envs, **counts,
            )), flush=True)


def make_run_bias_env_cfg(play=False):
    """Keep the v5 walker bank and delays. Change only the straight-run score."""
    cfg = make_run_stop_v5_env_cfg(play=play)
    if not play:
        cfg.commands["twist"] = RunBiasCommandCfg(**vars(cfg.commands["twist"]))
        cfg.rewards["stable_run_direction"] = RewardTermCfg(
            func=mdp.stable_run_direction, weight=1.0,
            params={"width": .08, "flight_params": deepcopy(cfg.rewards["running_flight_phase"].params)},
        )
        cfg.recorders["run_bias_rewards"] = RecorderTermCfg(func=RunBiasRewardRecorder)
    return cfg


RunBiasRlCfg = deepcopy(RunStopV5RlCfg)
RunBiasRlCfg.experiment_name = RunBiasRlCfg.run_name = "microduck_run_bias"

# Same single forward pass at deployment. Only PPO's training objective changes.
RunBiasV2RlCfg = deepcopy(RunBiasRlCfg)
RunBiasV2RlCfg.experiment_name = RunBiasV2RlCfg.run_name = "microduck_run_bias_v2"
RunBiasV2RlCfg.algorithm.symmetry_cfg["mirror_loss_coeff"] = 2.0
