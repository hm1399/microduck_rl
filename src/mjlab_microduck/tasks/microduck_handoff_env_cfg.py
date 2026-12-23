"""Opt-in physical walk-to-run takeovers. The source task is never mutated."""
import os
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from mjlab.managers import RewardTermCfg

from mjlab_microduck.robot.microduck_constants import MICRODUCK_STANDUP_ROBOT_CFG
from mjlab_microduck.skill_contract import CONTROL_DT, JOINTS, RUN_SPEED

from . import mdp
from .microduck_velocity_env_cfg import MicroduckRunLevelRlCfg, make_microduck_run_level_env_cfg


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
