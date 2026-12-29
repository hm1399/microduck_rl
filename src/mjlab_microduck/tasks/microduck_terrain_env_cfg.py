"""Transfer the final symmetric flat walker to low, bidirectional terrain."""
from copy import deepcopy
from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.terrains import BoxFlatTerrainCfg
from mjlab.terrains.terrain_generator import (
    SubTerrainCfg, TerrainGeneratorCfg, TerrainGeometry, TerrainOutput,
)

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
