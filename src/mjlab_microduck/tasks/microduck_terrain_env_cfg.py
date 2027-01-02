"""Transfer the final symmetric flat walker to low, bidirectional terrain."""
from copy import deepcopy
from dataclasses import dataclass
import json

import mujoco
import numpy as np
import torch
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.terrains import BoxFlatTerrainCfg
from mjlab.terrains.terrain_generator import (
    SubTerrainCfg, TerrainGeneratorCfg, TerrainGeometry, TerrainOutput,
)

from mjlab_microduck import heading_feedback as hold
from mjlab_microduck.robot.microduck_constants import MICRODUCK_STANDUP_ROBOT_CFG
from mjlab_microduck.terrain import deck
from . import mdp
from .microduck_velocity_env_cfg import (
    MicroduckVelocitySymRlCfg, include_nominal_latency, make_microduck_velocity_sym_env_cfg,
)
from .microduck_velstand_env_cfg import _collapse_curricula_to_final


@dataclass(kw_only=True)
class WalkStripCfg(SubTerrainCfg):
    """Flat start, then either ramps or low boards across the walking direction."""

    grade: float = 0.0
    rise: float = 0.0

    def function(self, difficulty, spec, rng):
        del difficulty, rng
        length, width = self.size
        center = length / 2
        body = spec.body("terrain")
        surfaces = []

        def add(x0, z0, x1, z1):
            if x1 < x0:
                x0, z0, x1, z1 = x1, z1, x0, z0
            box = deck(center + x0, z0, center + x1, z1, width, width / 2)
            geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, **box)
            surfaces.append(TerrainGeometry(geom=geom))

        # Uniform random yaw makes both approach angles and crossing feet vary.
        start = 0.22
        add(-start, 0, start, 0)
        for sign in (-1, 1):
            x = start
            if self.grade:
                # Opposite signs on either side of the spawn. Each pair
                # returns to ground level, including at the patch boundary.
                for distance in (0.4, 0.6, 0.5):
                    height = sign * self.grade * distance
                    mid, end = x + distance, x + 2 * distance
                    add(sign * x, 0, sign * mid, height)
                    add(sign * mid, height, sign * end, 0)
                    x = end
            else:
                for index, span in enumerate((0.18, 0.16, 0.22, 0.18, 0.20, 0.24, 0.16)):
                    z = sign * self.rise if index % 2 == 0 else 0.0
                    add(sign * x, z, sign * (x + span), z)
                    x += span
            add(sign * x, 0, sign * center, 0)
        return TerrainOutput(origin=np.array([center, width / 2, 0.0]), geometries=surfaces)


def make_microduck_terrain_env_cfg(play: bool = False):
    cfg = make_microduck_velocity_sym_env_cfg(play=play)
    _collapse_curricula_to_final(cfg)
    # Exposed ledges can touch the legs before the sole. Use the same curated
    # shell and limb collisions as the independent ground-contact replay.
    cfg.scene.entities["robot"] = deepcopy(MICRODUCK_STANDUP_ROBOT_CFG)
    if not play:
        include_nominal_latency(cfg)
    # mjlab uses one column per type in curriculum mode. There is just one
    # row and no level advancement or state to lose across Colab sessions.
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        seed=42, size=(14.0, 14.0), border_width=2.0,
        curriculum=True, num_rows=1, num_cols=5,
        sub_terrains={
            "flat": BoxFlatTerrainCfg(proportion=4.0),
            "grade03": WalkStripCfg(proportion=3.0, grade=0.03),
            "grade06": WalkStripCfg(proportion=3.0, grade=0.06),
            "boards04": WalkStripCfg(proportion=3.0, rise=0.004),
            "boards08": WalkStripCfg(proportion=3.0, rise=0.008),
        },
    )
    # Keep the old solver, contact stiffness and DR. Leave room for two
    # simultaneous box contacts per foot without changing the spawn height.
    cfg.sim.nconmax = max(80, cfg.sim.nconmax or 0)
    cfg.events["reset_base"].params["pose_range"]["x"] = (-0.1, 0.1)
    return cfg


MicroduckTerrainRlCfg = deepcopy(MicroduckVelocitySymRlCfg)
MicroduckTerrainRlCfg.experiment_name = "microduck_terrain_walk"
MicroduckTerrainRlCfg.run_name = "microduck_terrain_walk"
MicroduckTerrainRlCfg.max_iterations = 2000


class TerrainReverseCommand(mdp.VelocityCommandCommandOnly):
    """Rehearse straight backing up without replacing reserved command groups."""

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        velocity = self.vel_command_b[env_ids]
        reserved = (self.is_forward_env[env_ids] | self.is_standing_env[env_ids]
                    | self.is_world_env[env_ids] | self.is_heading_env[env_ids])
        moving = (velocity[:, :2] != 0).any(dim=1)
        eligible = moving & ~reserved
        draw = torch.rand(len(env_ids), device=self.device)
        first = len(env_ids) == self._env.num_envs and not getattr(self, "_reported", False)
        self._rehearse(env_ids, eligible, draw, first)
        if first:
            self._reported = True

    def _rehearse(self, env_ids, eligible, draw, first):
        reverse = env_ids[eligible & (draw < self.cfg.reverse_fraction)]
        self.vel_command_b[reverse] = 0.
        self.vel_command_b[reverse, 0] = -.20
        self.vel_command_w[reverse] = self.vel_command_b[reverse]
        if first:
            print(f"[terrain-v2] first draw n={len(env_ids)} eligible={int(eligible.sum())}"
                  f" reverse={len(reverse)}", flush=True)


@dataclass(kw_only=True)
class TerrainReverseCommandCfg(mdp.VelocityCommandCommandOnlyCfg):
    reverse_fraction: float = .20

    def build(self, env):
        if not 0. < self.reverse_fraction < 1. or self.init_velocity_prob != 0.:
            raise ValueError("Keep ordinary draws and start from the unmodified reset velocity")
        return TerrainReverseCommand(self, env)


def make_microduck_terrain_v2_env_cfg(play: bool = False):
    cfg = make_microduck_terrain_env_cfg(play=play)
    if not play:
        cfg.commands["twist"] = TerrainReverseCommandCfg(**vars(cfg.commands["twist"]))
    return cfg


MicroduckTerrainV2RlCfg = deepcopy(MicroduckTerrainRlCfg)
MicroduckTerrainV2RlCfg.experiment_name = MicroduckTerrainV2RlCfg.run_name = "microduck_terrain_walk_v2"


class TerrainStraightForwardCommand(TerrainReverseCommand):
    """Record heading on each resample so straight forward walking can be scored without affecting reverse/turn."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.start_heading = torch.zeros(self.num_envs, device=self.device)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        self._on_new_twist(env_ids)

    def _on_new_twist(self, env_ids):
        # Preserve the original heading capture timing in already trained tasks.
        self.start_heading[env_ids] = self.robot.data.heading_w[env_ids]


@dataclass(kw_only=True)
class TerrainStraightForwardCommandCfg(TerrainReverseCommandCfg):
    def build(self, env):
        if not 0. < self.reverse_fraction < 1. or self.init_velocity_prob != 0.:
            raise ValueError("Keep ordinary draws and start from the unmodified reset velocity")
        return TerrainStraightForwardCommand(self, env)


def make_microduck_terrain_v3_env_cfg(play: bool = False):
    """Keep v2's reverse rehearsal and terrain intact; add forward-only straight_walk_progress (w=1.5, 12 deg)."""
    cfg = make_microduck_terrain_v2_env_cfg(play=play)
    if not play:
        cfg.commands["twist"] = TerrainStraightForwardCommandCfg(**vars(cfg.commands["twist"]))
        cfg.rewards["straight_walk_progress"] = RewardTermCfg(
            func=mdp.straight_walk_progress,
            weight=1.5,
            params={"width_deg": 12.0},
        )
    return cfg


MicroduckTerrainV3RlCfg = deepcopy(MicroduckTerrainV2RlCfg)
MicroduckTerrainV3RlCfg.experiment_name = MicroduckTerrainV3RlCfg.run_name = "microduck_terrain_walk_v3"


def make_microduck_terrain_v4_env_cfg(play: bool = False):
    """Keep v3 verbatim (reverse rehearsal, 5 terrains, delay envelope, straight_walk_progress); isolate 4x mirror loss."""
    return make_microduck_terrain_v3_env_cfg(play=play)


MicroduckTerrainV4RlCfg = deepcopy(MicroduckTerrainV3RlCfg)
MicroduckTerrainV4RlCfg.experiment_name = MicroduckTerrainV4RlCfg.run_name = "microduck_terrain_walk_v4"
MicroduckTerrainV4RlCfg.algorithm.symmetry_cfg = {
    **MicroduckTerrainV4RlCfg.algorithm.symmetry_cfg,
    "mirror_loss_coeff": 2.0,
}


def make_microduck_terrain_v5_env_cfg(play: bool = False):
    """Keep v4 verbatim (reverse rehearsal, 5 terrains, delay envelope, straight_walk_progress, 4x mirror loss); add neutral-command world-frame level_head_walking."""
    cfg = make_microduck_terrain_v4_env_cfg(play=play)
    if not play:
        cfg.rewards["level_head_walking"] = RewardTermCfg(
            func=mdp.level_head_walking_reward,
            weight=2.0,
            params={"broad_deg": 30.0, "fine_deg": 8.0, "fine_weight": 0.5, "vel_std": 0.15},
        )
    return cfg


MicroduckTerrainV5RlCfg = deepcopy(MicroduckTerrainV4RlCfg)
MicroduckTerrainV5RlCfg.experiment_name = MicroduckTerrainV5RlCfg.run_name = "microduck_terrain_walk_v5"


def make_microduck_terrain_v6_env_cfg(play: bool = False):
    """Keep v5 verbatim (reverse rehearsal, 5 terrains, delay envelope, 4x mirror loss, level_head_walking); scale straight_walk_progress weight 1.5 -> 6.0."""
    cfg = make_microduck_terrain_v5_env_cfg(play=play)
    if not play:
        cfg.rewards["straight_walk_progress"].weight = 6.0
    return cfg


MicroduckTerrainV6RlCfg = deepcopy(MicroduckTerrainV5RlCfg)
MicroduckTerrainV6RlCfg.experiment_name = MicroduckTerrainV6RlCfg.run_name = "microduck_terrain_walk_v6"


class TerrainLateralCommand(TerrainStraightForwardCommand):
    """Use two disjoint intervals of the existing draw for pure body-frame strafing."""

    def _rehearse(self, env_ids, eligible, draw, first):
        super()._rehearse(env_ids, eligible, draw, first)
        start = self.cfg.reverse_fraction
        width = self.cfg.side_slot_width
        middle = start + width
        skip = width - self.cfg.fraction_per_side
        left = env_ids[eligible & (draw >= start + skip) & (draw < middle)]
        right = env_ids[eligible & (draw >= middle + skip) & (draw < middle + width)]
        for ids, speed in ((left, .20), (right, -.20)):
            self.vel_command_b[ids] = 0.
            self.vel_command_b[ids, 1] = speed
            self.vel_command_w[ids] = self.vel_command_b[ids]
        if first:
            print(f"[terrain-v7] first draw n={len(env_ids)} left={len(left)} right={len(right)}",
                  flush=True)


@dataclass(kw_only=True)
class TerrainLateralCommandCfg(TerrainStraightForwardCommandCfg):
    fraction_per_side: float = .08
    command_class = TerrainLateralCommand

    @property
    def side_slot_width(self):
        return self.fraction_per_side

    def build(self, env):
        if not (0. < self.fraction_per_side <= self.side_slot_width
                and 0. < self.reverse_fraction < self.reverse_fraction + 2 * self.side_slot_width < 1.
                and self.init_velocity_prob == 0.):
            raise ValueError("Reserve reverse, both sides and ordinary movement without changing reset velocity")
        return self.command_class(self, env)


def make_microduck_terrain_v7_env_cfg(play: bool = False):
    """Compare pure lateral rehearsal with v5 at the original straight-walk weight."""
    cfg = make_microduck_terrain_v5_env_cfg(play=play)
    if not play:
        cfg.commands["twist"] = TerrainLateralCommandCfg(**vars(cfg.commands["twist"]))
    return cfg


MicroduckTerrainV7RlCfg = deepcopy(MicroduckTerrainV5RlCfg)
MicroduckTerrainV7RlCfg.experiment_name = MicroduckTerrainV7RlCfg.run_name = "microduck_terrain_walk_v7"


def make_microduck_terrain_v8_env_cfg(play: bool = False):
    """Keep v7 commands and score lateral progress in the original heading frame."""
    cfg = make_microduck_terrain_v7_env_cfg(play=play)
    if not play:
        cfg.rewards["lateral_walk_progress"] = RewardTermCfg(
            func=mdp.lateral_walk_progress,
            weight=1.5,
            params={"width_deg": 12.0},
        )
    return cfg


MicroduckTerrainV8RlCfg = deepcopy(MicroduckTerrainV7RlCfg)
MicroduckTerrainV8RlCfg.experiment_name = MicroduckTerrainV8RlCfg.run_name = "microduck_terrain_walk_v8"


@dataclass(kw_only=True)
class TerrainReducedLateralCommandCfg(TerrainLateralCommandCfg):
    """Keep the upper half of each v8 slot so neither side can switch direction."""

    fraction_per_side: float = .04

    @property
    def side_slot_width(self):
        return TerrainLateralCommandCfg.fraction_per_side


def make_microduck_terrain_v9_env_cfg(play: bool = False):
    """Return half of v8's pure-side draws to ordinary movement. Keep its rewards."""
    cfg = make_microduck_terrain_v8_env_cfg(play=play)
    if not play:
        opts = vars(cfg.commands["twist"]).copy()
        opts.pop("fraction_per_side")
        cfg.commands["twist"] = TerrainReducedLateralCommandCfg(**opts)
    return cfg


MicroduckTerrainV9RlCfg = deepcopy(MicroduckTerrainV8RlCfg)
MicroduckTerrainV9RlCfg.experiment_name = MicroduckTerrainV9RlCfg.run_name = "microduck_terrain_walk_v9"


class TerrainSyncedLateralCommand(TerrainLateralCommand):
    """Capture command-start heading once the reset pose has reached xquat."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._pending_heading = torch.zeros_like(self.start_heading, dtype=torch.bool)

    def _on_new_twist(self, env_ids):
        # On reset, mjlab samples the twist before sim.forward() refreshes
        # the derived root orientation. Only flag the sampled environments.
        self._pending_heading[env_ids] = True

    def _update_command(self):
        super()._update_command()
        # This hook runs after forward(), also on ordinary command resampling.
        # Never move the reference while an existing command is in progress.
        self.start_heading.copy_(torch.where(
            self._pending_heading, self.robot.data.heading_w, self.start_heading,
        ))
        self._pending_heading.zero_()


@dataclass(kw_only=True)
class TerrainSyncedLateralCommandCfg(TerrainLateralCommandCfg):
    command_class = TerrainSyncedLateralCommand


def make_microduck_terrain_v10_env_cfg(play: bool = False):
    """Use v8 draws and rewards with the post-forward command-start heading."""
    cfg = make_microduck_terrain_v8_env_cfg(play=play)
    if not play:
        cfg.commands["twist"] = TerrainSyncedLateralCommandCfg(**vars(cfg.commands["twist"]))
    return cfg


MicroduckTerrainV10RlCfg = deepcopy(MicroduckTerrainV8RlCfg)
MicroduckTerrainV10RlCfg.experiment_name = MicroduckTerrainV10RlCfg.run_name = "microduck_terrain_walk_v10"


class TerrainRecentLateralCommand(TerrainSyncedLateralCommand):
    """Keep one second of headings for lateral rewards, outside the observations."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if abs(env.step_dt * 50 - 1.) > 1e-6:
            raise ValueError("Terrain v11 requires a 50 Hz control clock")
        self._headings = self.start_heading.repeat(50, 1)
        self._oldest = 0

    @property
    def recent_heading(self):
        return self._headings[self._oldest]

    def _update_command(self):
        # The parent captures the refreshed pose and clears the pending mask.
        # Refill only the affected columns, including partial episode resets.
        pending = self._pending_heading.clone()
        super()._update_command()
        self._headings.copy_(torch.where(pending, self.start_heading, self._headings))
        # The reward has already run for this step. Reading it never advances time.
        self.recent_heading.copy_(self.robot.data.heading_w)
        self._oldest = (self._oldest + 1) % self._headings.shape[0]


@dataclass(kw_only=True)
class TerrainRecentLateralCommandCfg(TerrainSyncedLateralCommandCfg):
    command_class = TerrainRecentLateralCommand


def make_microduck_terrain_v11_env_cfg(play: bool = False):
    """Keep the v10 command frame and supplement only the lateral alignment term."""
    cfg = make_microduck_terrain_v10_env_cfg(play=play)
    if not play:
        cfg.commands["twist"] = TerrainRecentLateralCommandCfg(**vars(cfg.commands["twist"]))
        cfg.rewards["lateral_walk_progress"].params["recent_weight"] = .5
    return cfg


MicroduckTerrainV11RlCfg = deepcopy(MicroduckTerrainV10RlCfg)
MicroduckTerrainV11RlCfg.experiment_name = MicroduckTerrainV11RlCfg.run_name = "microduck_terrain_walk_v11"


def set_terrain_v12_target_period(cfg):
    """Apply to the task-local BAM config, including after a backlash robot swap."""
    act, = cfg.scene.entities["robot"].articulation.actuators
    if (cfg.decimation != 4 or abs(cfg.sim.mujoco.timestep - .005) > 1e-9
            or (act.delay_min_lag, act.delay_max_lag, act.delay_hold_prob,
                act.delay_per_env_phase) != (0, 6, 0., True)):
        raise ValueError("Terrain v12 requires the 200 Hz staggered target delay envelope")
    # Count target writes. Partial episode resets add a batch write, so
    # 1,000 writes take five seconds only without intervening resets.
    act.delay_update_period = 1000


def make_microduck_terrain_v12_env_cfg(play: bool = False):
    """Keep v11 intact except for the training actuator lag refresh interval."""
    cfg = make_microduck_terrain_v11_env_cfg(play=play)
    if not play:
        set_terrain_v12_target_period(cfg)
    return cfg


MicroduckTerrainV12RlCfg = deepcopy(MicroduckTerrainV11RlCfg)
MicroduckTerrainV12RlCfg.experiment_name = MicroduckTerrainV12RlCfg.run_name = "microduck_terrain_walk_v12"


def set_terrain_v13_target_mix(cfg):
    """Keep v11 lag draws but always deliver current targets to one row in eight."""
    act, = cfg.scene.entities["robot"].articulation.actuators
    if (act.delay_min_lag, act.delay_max_lag, act.delay_update_period,
            act.delay_per_env_phase, act.delay_hold_prob) != (0, 6, 200, True, 0.):
        raise ValueError("Terrain v13 requires the v11 actuator delay distribution")
    act.immediate_target_stride = 8


def make_microduck_terrain_v13_env_cfg(play: bool = False):
    """Use a persistent immediate-target subset only during terrain training."""
    cfg = make_microduck_terrain_v11_env_cfg(play=play)
    if not play:
        set_terrain_v13_target_mix(cfg)
    return cfg


MicroduckTerrainV13RlCfg = deepcopy(MicroduckTerrainV11RlCfg)
MicroduckTerrainV13RlCfg.experiment_name = MicroduckTerrainV13RlCfg.run_name = "microduck_terrain_walk_v13"


def make_microduck_terrain_v14_env_cfg(play: bool = False):
    """Use v11 timing and charge persistent yaw on pure side commands only."""
    cfg = make_microduck_terrain_v11_env_cfg(play=play)
    if not play:
        cfg.rewards["lateral_yaw_drift"] = RewardTermCfg(
            func=mdp.lateral_yaw_drift,
            weight=-.5,
            params={"width_deg": 24.},
        )
    return cfg


MicroduckTerrainV14RlCfg = deepcopy(MicroduckTerrainV11RlCfg)
MicroduckTerrainV14RlCfg.experiment_name = MicroduckTerrainV14RlCfg.run_name = "microduck_terrain_walk_v14"

# v15 reuses the v14 environment (including play and backlash) verbatim.
MicroduckTerrainV15RlCfg = deepcopy(MicroduckTerrainV14RlCfg)
MicroduckTerrainV15RlCfg.experiment_name = MicroduckTerrainV15RlCfg.run_name = "microduck_terrain_walk_v15"
MicroduckTerrainV15RlCfg.algorithm.symmetry_cfg["mirror_loss_coeff"] = 4.0


def make_microduck_terrain_v16_env_cfg(play: bool = False):
    """Use v15 training and add a bounded yaw cost on pure forward draws."""
    cfg = make_microduck_terrain_v14_env_cfg(play=play)
    if not play:
        cfg.rewards["forward_yaw_drift"] = RewardTermCfg(
            func=mdp.forward_yaw_drift,
            weight=-.5,
            params={"width_deg": 18.},
        )
    return cfg


MicroduckTerrainV16RlCfg = deepcopy(MicroduckTerrainV15RlCfg)
MicroduckTerrainV16RlCfg.experiment_name = MicroduckTerrainV16RlCfg.run_name = "microduck_terrain_walk_v16"


def make_microduck_terrain_v17_env_cfg(play: bool = False):
    """Keep v16's scale and cost shape, measuring drift from each new forward command."""
    cfg = make_microduck_terrain_v16_env_cfg(play=play)
    if not play:
        cost = cfg.rewards.pop("forward_yaw_drift")
        cost.params["from_command_start"] = True
        cfg.rewards["forward_heading_error"] = cost
    return cfg


MicroduckTerrainV17RlCfg = deepcopy(MicroduckTerrainV16RlCfg)
MicroduckTerrainV17RlCfg.experiment_name = MicroduckTerrainV17RlCfg.run_name = "microduck_terrain_walk_v17"


class TerrainHeadingCommand(TerrainRecentLateralCommand):
    """Keep the original draw and deliver a corrected yaw-rate request."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if env.cfg.decimation != hold.DECIMATION or abs(env.physics_dt - hold.DT) > 1.e-9:
            raise ValueError("Heading hold requires a 200 Hz IMU and 50 Hz commands")
        model = env.sim.mj_model
        self.gyro = int(model.sensor("robot/imu_ang_vel").adr[0])
        self.trunk = model.body("robot/trunk_base").id
        self.active = torch.zeros_like(self._pending_heading)
        self.bad_imu = torch.zeros_like(self.active)
        self.angle = torch.zeros_like(self.start_heading)
        self.delayed = torch.zeros_like(self.angle)
        self.correction = torch.zeros_like(self.angle)
        self._applied = self.vel_command_b.clone()
        self._samples = self._ticks = 0
        self._seen = torch.zeros((), device=self.device, dtype=torch.long)
        self._reported_fault = False

    @property
    def requested_twist(self):
        return self.vel_command_b

    @property
    def command(self):
        return self._applied

    def sample(self, data):
        # Only the two body-frame components of up and angular velocity.
        up = data.xmat[:, self.trunk, 2, 1:]
        omega = data.sensordata[:, self.gyro+1:self.gyro+3]
        rate = (omega * up).sum(-1) / up.square().sum(-1).clamp_min(hold.MIN_DENOM)
        self.bad_imu |= ~torch.isfinite(rate)
        self.angle.add_(torch.where(self.active & ~self.bad_imu, rate * hold.DT, 0.))
        self.bad_imu |= ~torch.isfinite(self.angle)
        self.angle.masked_fill_(self.bad_imu, 0.)
        self._samples += 1
        return self.angle.abs()

    def _update_command(self):
        pending = self._pending_heading.clone()
        super()._update_command()
        x, y, z = self.requested_twist.unbind(-1)
        eligible = (self.is_forward_env & ~self.is_world_env & ~self.is_heading_env
                    & ~self.is_standing_env & (x >= hold.MIN_SPEED) & (y == 0.) & (z == 0.))
        restart = pending | ~eligible | ~self.active | (x != self._applied[:, 0])
        self.active.copy_(eligible)
        self.angle.masked_fill_(restart, 0.)
        self.delayed.masked_fill_(restart, 0.)
        self.bad_imu.masked_fill_(pending, False)
        self.correction.masked_fill_(restart, 0.)
        if self._samples:
            if self._samples != hold.DECIMATION:
                raise RuntimeError("Incomplete heading feedback tick")
            error = torch.atan2(self.delayed.sin(), self.delayed.cos())
            error = error.sign() * (error.abs() - hold.DEADBAND).clamp_min(0.)
            self.correction.copy_((-hold.GAIN * error).clamp(-hold.LIMIT, hold.LIMIT))
            self.delayed.copy_(self.angle)
            self._samples = 0
            self._ticks += 1
            if self._ticks <= 100:
                self._seen.add_((self.correction.abs() > .001).sum())
                if self._ticks == 100:
                    print(f"[terrain-v18] imu_hz=200 delay=1 gain={hold.GAIN} limit={hold.LIMIT}"
                          f" deadband={hold.DEADBAND} corrected={int(self._seen)}", flush=True)
        self._applied.copy_(self.requested_twist)
        self._applied[:, 2].add_(self.correction)


@dataclass(kw_only=True)
class TerrainHeadingCommandCfg(TerrainRecentLateralCommandCfg):
    command_class = TerrainHeadingCommand


def _heading_sample(env):
    return env.command_manager.get_term("twist").sample(env.sim.data)


_V18_REWARDS = ("lateral_yaw_drift", "forward_heading_error", "lateral_walk_progress",
                "straight_walk_progress", "level_head_walking")


def _heading_audit(env):
    """Read actual weighted per-step rewards before reset. Reports only the first 120 ticks."""
    term = env.command_manager.get_term("twist")
    tick = term._ticks + 1  # CommandManager updates after metrics, including after a fall.
    if tick <= 120:
        manager = env.reward_manager
        if tick == 1:
            term._proof_idx = tuple(list(manager.active_terms).index(k) for k in _V18_REWARDS)
            term._proof = torch.zeros(len(_V18_REWARDS)+4, dtype=torch.long, device=env.device)
        values = manager._step_reward[:, term._proof_idx]
        side = mdp._pure_lateral_command(term)
        wrong = (~torch.isfinite(values).all(-1) | (values[:, :2] > 0.).any(-1)
                 | (values[:, 2:] < 0.).any(-1)
                 | (~side & ((values[:, 0] != 0.) | (values[:, 2] != 0.))))
        extra = torch.stack((side, side & env.reset_buf, wrong, term.active), -1)
        term._proof.add_(torch.cat((values != 0., extra), -1).sum(0))
        if tick == 120:
            keys = (*_V18_REWARDS, "side", "side_ended", "invalid", "eligible")
            counts = dict(zip(keys, term._proof.tolist(), strict=True))
            counts["samples"] = tick * env.num_envs
            print("[terrain-v18] step_rewards", json.dumps(counts), flush=True)
    return term.correction.abs()


def _v18_numerical_fault(env, sensor_names=()):
    """Capture the first affected row and fields before the automatic reset."""
    term = env.command_manager.get_term("twist")
    bad = mdp.robot_state_is_nan(env, sensor_names=sensor_names) | term.bad_imu
    if not term._reported_fault and bad.any():
        row = int(bad.nonzero()[0, 0])
        d = env.scene["robot"].data
        names = ("joint_pos", "joint_vel", "root_link_pos_w", "root_link_quat_w",
                 "root_link_lin_vel_w", "root_link_ang_vel_w")
        fields = {k: getattr(d, k)[row] for k in names}
        for name in sensor_names:
            if name in env.scene.sensors:
                force = getattr(env.scene.sensors[name].data, "force", None)
                if force is not None:
                    fields[name + ".force"] = force[row]
        failed = {k: (~torch.isfinite(t)).nonzero().tolist()
                  for k, t in fields.items() if not torch.isfinite(t).all()}
        print(f"[terrain-v18] nonfinite step={env.common_step_counter} row={row}"
              f" count={int(bad.sum())} imu={bool(term.bad_imu[row])} fields={failed}", flush=True)
        term._reported_fault = True
        if hasattr(term, "fault_history"):
            term.fault_history.emit(row, env.common_step_counter, env.cfg.decimation)
    return bad


def make_microduck_terrain_v18_env_cfg(play: bool = False):
    cfg = make_microduck_terrain_v17_env_cfg(play=play)
    cfg.commands["twist"] = TerrainHeadingCommandCfg(**vars(cfg.commands["twist"]))
    cfg.metrics["heading_imu_abs_rad"] = MetricsTermCfg(func=_heading_sample, per_substep=True)
    if not play:
        cfg.metrics["heading_correction_abs"] = MetricsTermCfg(func=_heading_audit)
    cfg.terminations["nan_state"].func = _v18_numerical_fault
    return cfg


MicroduckTerrainV18RlCfg = deepcopy(MicroduckTerrainV17RlCfg)
MicroduckTerrainV18RlCfg.experiment_name = MicroduckTerrainV18RlCfg.run_name = "microduck_terrain_walk_v18"


def make_microduck_terrain_v19_env_cfg(play: bool = False):
    """Keep v18 verbatim (200 Hz delayed IMU heading, v5-1500 warm start, 4x mirror loss); scale level_head_walking 2.0 -> 4.0."""
    cfg = make_microduck_terrain_v18_env_cfg(play=play)
    if not play:
        cfg.rewards["level_head_walking"].weight = 4.0
    return cfg


MicroduckTerrainV19RlCfg = deepcopy(MicroduckTerrainV18RlCfg)
MicroduckTerrainV19RlCfg.experiment_name = MicroduckTerrainV19RlCfg.run_name = "microduck_terrain_walk_v19"


class TerrainCrossTrackCommand(TerrainHeadingCommand):
    """Capture XY alongside v10's heading after forward(), including partial resets."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.start_xy = torch.zeros_like(self.vel_command_b[:, :2])

    def _update_command(self):
        pending = self._pending_heading.clone()
        super()._update_command()
        self.start_xy.copy_(torch.where(
            pending[:, None], self.robot.data.root_link_pos_w[:, :2], self.start_xy,
        ))


@dataclass(kw_only=True)
class TerrainCrossTrackCommandCfg(TerrainHeadingCommandCfg):
    command_class = TerrainCrossTrackCommand


_CROSS_WIDTH_M = .18
_CROSS_WEIGHT = -.35


def _cross_track_audit(env):
    """Preserve the original heading metric and verify the new rate before reset."""
    correction = _heading_audit(env)
    term = env.command_manager.get_term("twist")
    tick = term._ticks + 1
    if tick <= 120:
        manager = env.reward_manager
        if tick == 1:
            cfg = manager.get_term_cfg("forward_cross_track")
            if cfg.weight != _CROSS_WEIGHT or cfg.params != {"width_m": _CROSS_WIDTH_M}:
                raise ValueError("Unexpected terrain v20 cross-track configuration")
            term._cross_idx = list(manager.active_terms).index("forward_cross_track")
            term._cross_counts = torch.zeros(3, dtype=torch.long, device=env.device)
        # mjlab records weight * cost here, independent of reward dt scaling.
        value = manager._step_reward[:, term._cross_idx]
        x, y, yaw = term.requested_twist.unbind(-1)
        eligible = (term.is_forward_env & ~term.is_world_env & ~term.is_heading_env
                    & ~term.is_standing_env & (x >= hold.MIN_SPEED) & (y == 0.) & (yaw == 0.))
        left = torch.stack((-term.start_heading.sin(), term.start_heading.cos()), dim=1)
        offset = term.robot.data.root_link_pos_w[:, :2] - term.start_xy
        distance = (left * offset).sum(-1)
        expected = _CROSS_WEIGHT * (1. - torch.exp(-(distance / _CROSS_WIDTH_M).square()))
        wrong = (~torch.isfinite(value) | ~torch.isfinite(distance) | (eligible != term.active)
                 | (value > 0.) | (value < _CROSS_WEIGHT - 1.e-7)
                 | torch.where(eligible, ~torch.isclose(value, expected, atol=1.e-7), value != 0.))
        term._cross_counts.add_(torch.stack((eligible, value != 0., wrong), dim=1).sum(0))
        if tick == 120:
            count, nonzero, invalid = term._cross_counts.tolist()
            print(f"[terrain-v20] cross_track width_m={_CROSS_WIDTH_M} weight={_CROSS_WEIGHT}"
                  f" samples={tick * env.num_envs} eligible={count} nonzero={nonzero} invalid={invalid}",
                  flush=True)
    return correction


def make_microduck_terrain_v20_env_cfg(play: bool = False):
    """Keep v19 and add one training-only cost for drifting off the requested line."""
    cfg = make_microduck_terrain_v19_env_cfg(play=play)
    if not play:
        cfg.commands["twist"] = TerrainCrossTrackCommandCfg(**vars(cfg.commands["twist"]))
        cfg.rewards["forward_cross_track"] = RewardTermCfg(
            func=mdp.forward_cross_track, weight=_CROSS_WEIGHT, params={"width_m": _CROSS_WIDTH_M},
        )
        cfg.metrics["heading_correction_abs"].func = _cross_track_audit
    return cfg


MicroduckTerrainV20RlCfg = deepcopy(MicroduckTerrainV19RlCfg)
MicroduckTerrainV20RlCfg.experiment_name = MicroduckTerrainV20RlCfg.run_name = "microduck_terrain_walk_v20"


def _side_reference_audit(env):
    """Check the actual weighted turn cost against both references before reset."""
    correction = _cross_track_audit(env)
    term = env.command_manager.get_term("twist")
    tick = term._ticks + 1
    if tick <= 120:
        manager = env.reward_manager
        if tick == 1:
            cfg = manager.get_term_cfg("lateral_yaw_drift")
            if cfg.weight != -.5 or cfg.params != {"width_deg": 24., "onset_weight": .5}:
                raise ValueError("Unexpected v21 side yaw configuration")
            term._side_counts = torch.zeros(2, dtype=torch.long, device=env.device)
        side = mdp._pure_lateral_command(term)
        recent = mdp._yaw_cost(env, term.recent_heading, 24., side)
        initial = mdp._yaw_cost(env, term.start_heading, 24., side)
        actual = manager._step_reward[:, term._proof_idx[0]]
        invalid = ~torch.isclose(actual, -.25 * (recent + initial), atol=1.e-7)
        changed = side & ((recent - initial).abs() > 1.e-5)
        term._side_counts.add_(torch.stack((changed, invalid)).sum(1))
        if tick == 120:
            different, wrong = term._side_counts.tolist()
            print(f"[terrain-v21] side_yaw onset=0.5 different={different} invalid={wrong}", flush=True)
    return correction


def make_microduck_terrain_v21_env_cfg(play: bool = False):
    """Anchor half of the existing side-turn cost to the original command heading."""
    cfg = make_microduck_terrain_v20_env_cfg(play=play)
    if not play:
        cfg.rewards["lateral_yaw_drift"].params["onset_weight"] = .5
        cfg.metrics["heading_correction_abs"].func = _side_reference_audit
    return cfg


MicroduckTerrainV21RlCfg = deepcopy(MicroduckTerrainV20RlCfg)
MicroduckTerrainV21RlCfg.experiment_name = MicroduckTerrainV21RlCfg.run_name = "microduck_terrain_walk_v21"


def _lateral_progress_audit(env):
    """Compare delivered progress with the unweighted v19 term before reset."""
    correction = _heading_audit(env)
    term = env.command_manager.get_term("twist")
    tick = term._ticks + 1
    if tick <= 120:
        manager = env.reward_manager
        if tick == 1:
            cfg = manager.get_term_cfg("lateral_walk_progress")
            if cfg.weight != 3. or cfg.params != {"width_deg": 12., "recent_weight": .5}:
                raise ValueError("Unexpected v22 lateral progress configuration")
            term._progress_errors = torch.zeros((), dtype=torch.long, device=env.device)
        actual = manager._step_reward[:, term._proof_idx[2]]
        reference = mdp.lateral_walk_progress(env, width_deg=12., recent_weight=.5)
        term._progress_errors.add_((~torch.isclose(actual, 3. * reference, atol=1.e-7)).sum())
        if tick == 120:
            print(f"[terrain-v22] lateral_progress weight=3.0 invalid={int(term._progress_errors)}", flush=True)
    return correction


def make_microduck_terrain_v22_env_cfg(play: bool = False):
    """Change only the supported lateral progress weight relative to v19."""
    cfg = make_microduck_terrain_v19_env_cfg(play=play)
    if not play:
        cfg.rewards["lateral_walk_progress"].weight = 3.
        cfg.metrics["heading_correction_abs"].func = _lateral_progress_audit
    return cfg


MicroduckTerrainV22RlCfg = deepcopy(MicroduckTerrainV19RlCfg)
MicroduckTerrainV22RlCfg.experiment_name = MicroduckTerrainV22RlCfg.run_name = "microduck_terrain_walk_v22"


def make_microduck_terrain_v23_env_cfg(play: bool = False):
    """Keep v22 and deliver immediate actuator targets to one in eight training rows."""
    cfg = make_microduck_terrain_v22_env_cfg(play=play)
    if not play:
        set_terrain_v13_target_mix(cfg)
    return cfg


MicroduckTerrainV23RlCfg = deepcopy(MicroduckTerrainV22RlCfg)
MicroduckTerrainV23RlCfg.experiment_name = MicroduckTerrainV23RlCfg.run_name = "microduck_terrain_walk_v23"


def set_terrain_v24_target_mix(cfg):
    """Keep v11 lag draws but always deliver current targets to one row in sixteen."""
    act, = cfg.scene.entities["robot"].articulation.actuators
    if (act.delay_min_lag, act.delay_max_lag, act.delay_update_period,
            act.delay_per_env_phase, act.delay_hold_prob) != (0, 6, 200, True, 0.):
        raise ValueError("Terrain v24 requires the v11 actuator delay distribution")
    act.immediate_target_stride = 16


def make_microduck_terrain_v24_env_cfg(play: bool = False):
    """Keep v22 and deliver immediate actuator targets to one in sixteen training rows."""
    cfg = make_microduck_terrain_v22_env_cfg(play=play)
    if not play:
        set_terrain_v24_target_mix(cfg)
    return cfg


MicroduckTerrainV24RlCfg = deepcopy(MicroduckTerrainV23RlCfg)
MicroduckTerrainV24RlCfg.experiment_name = MicroduckTerrainV24RlCfg.run_name = "microduck_terrain_walk_v24"


class TerrainUnassistedHeadingCommand(TerrainHeadingCommand):
    """Keep v24 IMU observability and step-reward proofs, but inject ZERO yaw-rate feedback."""

    def _update_command(self):
        pending = self._pending_heading.clone()
        TerrainRecentLateralCommand._update_command(self)
        x, y, z = self.requested_twist.unbind(-1)
        eligible = (self.is_forward_env & ~self.is_world_env & ~self.is_heading_env
                    & ~self.is_standing_env & (x >= hold.MIN_SPEED) & (y == 0.) & (z == 0.))
        restart = pending | ~eligible | ~self.active | (x != self._applied[:, 0])
        self.active.copy_(eligible)
        self.angle.masked_fill_(restart, 0.)
        self.delayed.masked_fill_(restart, 0.)
        self.bad_imu.masked_fill_(pending, False)
        self.correction.zero_()
        if self._samples:
            if self._samples != hold.DECIMATION:
                raise RuntimeError("Incomplete heading feedback tick")
            self.delayed.copy_(self.angle)
            self._samples = 0
            self._ticks += 1
        self._applied.copy_(self.requested_twist)
        if self._ticks == 100 and self._samples == 0 and not getattr(self, "_printed_v25", False):
            self._printed_v25 = True
            diff = float((self._applied - self.requested_twist).abs().max().item()) + float(self.correction.abs().max().item())
            print(f"[terrain-v25] imu_feedback=0 applied_diff={diff:.1f}", flush=True)


@dataclass(kw_only=True)
class TerrainUnassistedHeadingCommandCfg(TerrainHeadingCommandCfg):
    command_class = TerrainUnassistedHeadingCommand


def make_microduck_terrain_v25_env_cfg(play: bool = False):
    """Keep v24 verbatim (v5-1500 warm start, lhw=4, mirror=4, lat_progress=3, stride=16); disable training-time IMU heading crutch."""
    cfg = make_microduck_terrain_v24_env_cfg(play=play)
    if not play:
        cfg.commands["twist"] = TerrainUnassistedHeadingCommandCfg(**vars(cfg.commands["twist"]))
    return cfg


MicroduckTerrainV25RlCfg = deepcopy(MicroduckTerrainV24RlCfg)
MicroduckTerrainV25RlCfg.experiment_name = MicroduckTerrainV25RlCfg.run_name = "microduck_terrain_walk_v25"


class TerrainLateralImmediateHeadingCommand(TerrainHeadingCommand):
    """Keep v22 IMU heading feedback intact and gate BAM immediate targets strictly to pure-lateral envs."""

    def _pure_lateral_from_requested(self) -> torch.Tensor:
        x, y, z = self.requested_twist.unbind(-1)
        return ((x == 0.) & (y.abs() == .20) & (z == 0.)
                & ~self.is_standing_env & ~self.is_forward_env
                & ~self.is_heading_env & ~self.is_world_env)

    def _sync_immediate_gate(self) -> None:
        act, = self._env.scene["robot"].actuators
        act.set_immediate_gate(self._pure_lateral_from_requested())

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        self._sync_immediate_gate()

    def _update_command(self):
        super()._update_command()
        self._sync_immediate_gate()


@dataclass(kw_only=True)
class TerrainLateralImmediateHeadingCommandCfg(TerrainHeadingCommandCfg):
    command_class = TerrainLateralImmediateHeadingCommand


def _lateral_immediate_audit(env):
    """Verify v22 lateral progress AND strict lateral-only immediate-target gating across ticks 1..120."""
    correction = _lateral_progress_audit(env)
    term = env.command_manager.get_term("twist")
    tick = term._ticks + 1
    if tick <= 120:
        act, = env.scene["robot"].actuators
        if tick == 1:
            if act.cfg.immediate_target_stride != 2 or not act.cfg.immediate_target_lateral_only:
                raise ValueError("Unexpected v26 lateral-only immediate-target configuration")
            term._lat_imm_counts = torch.zeros(4, dtype=torch.long, device=env.device)
        side = mdp._pure_lateral_command(term)
        gate = act._immediate_gate[:, 0]
        imm = act._immediate_rows[:, 0] & gate
        term._lat_imm_counts.add_(torch.stack((
            side & imm,
            side & ~imm,
            ~side & imm,
            gate != side,
        )).sum(1))
        if tick == 120:
            si, sd, nsi, mm = term._lat_imm_counts.tolist()
            print(f"[terrain-v26] lateral_immediate stride={act.cfg.immediate_target_stride} "
                  f"side_imm={si} side_del={sd} non_side_imm={nsi} mismatch={mm}", flush=True)
    return correction


def set_terrain_v26_target_mix(cfg):
    """Keep v22 lag draws on all non-lateral commands; deliver immediate targets to 50% of pure-lateral envs."""
    act, = cfg.scene.entities["robot"].articulation.actuators
    if (act.delay_min_lag, act.delay_max_lag, act.delay_update_period,
            act.delay_per_env_phase, act.delay_hold_prob) != (0, 6, 200, True, 0.):
        raise ValueError("Terrain v26 requires the v11/v22 actuator delay distribution")
    act.immediate_target_stride = 2
    act.immediate_target_lateral_only = True


def make_microduck_terrain_v26_env_cfg(play: bool = False):
    """Keep v22 verbatim (IMU ON, lhw=4, mirror=4, lat_progress=3, 0-6 lag on all terrain); add lateral-only immediate targets on 50% of pure-lateral commands."""
    cfg = make_microduck_terrain_v22_env_cfg(play=play)
    if not play:
        set_terrain_v26_target_mix(cfg)
        cfg.commands["twist"] = TerrainLateralImmediateHeadingCommandCfg(**vars(cfg.commands["twist"]))
        cfg.metrics["heading_correction_abs"].func = _lateral_immediate_audit
    return cfg


MicroduckTerrainV26RlCfg = deepcopy(MicroduckTerrainV22RlCfg)
MicroduckTerrainV26RlCfg.experiment_name = MicroduckTerrainV26RlCfg.run_name = "microduck_terrain_walk_v26"


class TerrainMixedHeadingLateralImmediateCommand(TerrainLateralImmediateHeadingCommand):
    """Keep v26 lateral-only immediate targets; apply 200 Hz IMU heading feedback to 50% (odd) pure-forward envs only."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._imu_assisted_rows = (torch.arange(env.num_envs, device=self.device) % 2 == 1)
        self._mixed_counts = torch.zeros(4, dtype=torch.long, device=self.device)

    def _update_command(self):
        pending = self._pending_heading.clone()
        TerrainRecentLateralCommand._update_command(self)
        x, y, z = self.requested_twist.unbind(-1)
        eligible = (self.is_forward_env & ~self.is_world_env & ~self.is_heading_env
                    & ~self.is_standing_env & (x >= hold.MIN_SPEED) & (y == 0.) & (z == 0.))
        restart = pending | ~eligible | ~self.active | (x != self._applied[:, 0])
        self.active.copy_(eligible)
        self.angle.masked_fill_(restart, 0.)
        self.delayed.masked_fill_(restart, 0.)
        self.bad_imu.masked_fill_(pending, False)
        self.correction.masked_fill_(restart, 0.)
        if self._samples:
            if self._samples != hold.DECIMATION:
                raise RuntimeError("Incomplete heading feedback tick")
            error = torch.atan2(self.delayed.sin(), self.delayed.cos())
            error = error.sign() * (error.abs() - hold.DEADBAND).clamp_min(0.)
            raw_corr = (-hold.GAIN * error).clamp(-hold.LIMIT, hold.LIMIT)
            self.correction.copy_(torch.where(self._imu_assisted_rows, raw_corr, 0.))
            self.delayed.copy_(self.angle)
            self._samples = 0
            self._ticks += 1
            if self._ticks <= 100:
                assisted = self._imu_assisted_rows
                self._seen.add_((assisted & (self.correction.abs() > .001)).sum())
                self._mixed_counts.add_(torch.stack((
                    eligible & assisted,
                    eligible & ~assisted,
                    assisted & (self.correction.abs() > .001),
                    (~assisted) & (self.correction.abs() > 0.),
                )).sum(1))
                if self._ticks == 100:
                    ae, ue, ac, uc = self._mixed_counts.tolist()
                    print(f"[terrain-v18] imu_hz=200 delay=1 gain={hold.GAIN} limit={hold.LIMIT}"
                          f" deadband={hold.DEADBAND} corrected={int(self._seen)}", flush=True)
                    print(f"[terrain-v27] mixed_imu stride=2 assisted_elig={ae} unassisted_elig={ue}"
                          f" assisted_corr={ac} unassisted_corr={uc}", flush=True)
        self._applied.copy_(self.requested_twist)
        self._applied[:, 2].add_(self.correction)
        self._sync_immediate_gate()


@dataclass(kw_only=True)
class TerrainMixedHeadingLateralImmediateCommandCfg(TerrainLateralImmediateHeadingCommandCfg):
    command_class = TerrainMixedHeadingLateralImmediateCommand


def make_microduck_terrain_v27_env_cfg(play: bool = False):
    """Keep v26 verbatim (v22 + lateral-only immediate targets stride=2); apply IMU heading feedback to 50% (odd) forward envs only."""
    cfg = make_microduck_terrain_v26_env_cfg(play=play)
    if not play:
        from .terrain_fault import recorded_push, record_heading_sample

        cfg.commands["twist"] = TerrainMixedHeadingLateralImmediateCommandCfg(**vars(cfg.commands["twist"]))
        cfg.metrics["heading_imu_abs_rad"].func = record_heading_sample
        cfg.events["push_robot"].func = recorded_push
    return cfg


MicroduckTerrainV27RlCfg = deepcopy(MicroduckTerrainV26RlCfg)
MicroduckTerrainV27RlCfg.experiment_name = MicroduckTerrainV27RlCfg.run_name = "microduck_terrain_walk_v27"


def _v28_timing_audit(env):
    """Verify the training actor's gyro clock on the first real step."""
    term = env.command_manager.get_term("twist")
    if term._ticks == 0:
        gyro = env.cfg.observations["actor"].terms["base_ang_vel"]
        if (gyro.delay_min_lag, gyro.delay_max_lag, gyro.delay_update_period) != (0, 1, 8):
            raise ValueError("Unexpected v28 gyro delay")
        print("[terrain-v28] actor_gyro lag=0-1 period=8", flush=True)
    return _lateral_immediate_audit(env)


def make_microduck_terrain_v28_env_cfg(play: bool = False):
    """Resample only the training actor gyro age more often than in v26."""
    cfg = make_microduck_terrain_v26_env_cfg(play=play)
    if not play:
        from .terrain_fault import recorded_push, record_heading_sample

        gyro = cfg.observations["actor"].terms["base_ang_vel"]
        if (gyro.delay_min_lag, gyro.delay_max_lag, gyro.delay_update_period) != (0, 1, 64):
            raise ValueError("Unexpected v26 gyro baseline")
        gyro.delay_update_period = 8
        cfg.metrics["heading_correction_abs"].func = _v28_timing_audit
        cfg.metrics["heading_imu_abs_rad"].func = record_heading_sample
        cfg.events["push_robot"].func = recorded_push
    return cfg


MicroduckTerrainV28RlCfg = deepcopy(MicroduckTerrainV26RlCfg)
MicroduckTerrainV28RlCfg.experiment_name = MicroduckTerrainV28RlCfg.run_name = "microduck_terrain_walk_v28"
