"""Microduck *stand* task (v1.5) — specialized: sitting pose → standing.

Episodic policy that gently rises from the sitting keyframe to the standing
keyframe. Companion to the sit env — together they form a clean sit↔stand
pair, each policy doing one direction.

Reset:  sitting keyframe (trunk z ≈ 0.07, knees/ankles bent, head at HOME).
Target: standing keyframe (trunk z ≈ 0.12, HOME joints).
Reward design (mirror of sit env): a single fixed target is rewarded from
t=0 to end of episode; gentleness is enforced via |a_z| only; smoothness is
enforced by the usual sim2real regularisers. No trajectory waypoints, no
episode-progress gating — the policy is free to discover its own rise path.

Body control (reintroduced 2026-07-29): once standing, the policy tracks a
commanded trunk delta [z, roll, pitch] from the nominal stand (the real
body_pose command in the previously zero-padded 6D obs slot). Kicks in at
iter 2500 via the body-control curricula at the bottom of this file, after
the ground_state_mix recovery curriculum has finished ramping.
"""

import math
from copy import deepcopy

# Symmetry
ENABLE_SYMMETRY = False

# ── Domain randomisation (matched to the velocity env for sim2real parity) ────
ENABLE_COM_RANDOMIZATION             = True
ENABLE_HEAD_COM_RANDOMIZATION        = True   # match velocity: randomize head-assembly CoM
ENABLE_KP_RANDOMIZATION              = False  # match velocity (OFF)
ENABLE_KD_RANDOMIZATION              = False  # match velocity (OFF)
ENABLE_MASS_INERTIA_RANDOMIZATION    = True   # match velocity: dr.pseudo_inertia (mass+inertia)
ENABLE_JOINT_FRICTION_RANDOMIZATION  = True   # match velocity: FrictionDRBamActuator.friction_scale
ENABLE_ARMATURE_RANDOMIZATION        = True   # match velocity: reflected rotor inertia
ENABLE_VELOCITY_PUSHES               = True
ENABLE_IMU_ORIENTATION_RANDOMIZATION = True   # match velocity: obs-level per-env misalignment
ENABLE_ENCODER_BIAS                  = True   # match velocity: per-env joint encoder offset (actor obs)

# ── Ranges (matched to the velocity env) ──────────────────────────────────────
COM_RANDOMIZATION_RANGE             = 0.003           # ramped to 0.015 via com_range curriculum (velocity's 2026-07 audit cap; was 0.02 here)
HEAD_COM_RANDOMIZATION_RANGE        = 0.003           # ramped to 0.01 via head_com_range curriculum
MASS_INERTIA_RANDOMIZATION_RANGE    = (0.95, 1.05)
ARMATURE_RANDOMIZATION_RANGE        = (0.9, 1.1)
JOINT_FRICTION_RANDOMIZATION_RANGE  = (0.9, 1.1)
ENCODER_BIAS_RANGE                  = (-0.015, 0.015)
KP_RANDOMIZATION_RANGE              = (0.85, 1.15)    # unused (kp DR off)
KD_RANDOMIZATION_RANGE              = (0.9, 1.1)      # unused (kd DR off)
VELOCITY_PUSH_INTERVAL_S            = (3.0, 6.0)
# Match velocity's ±0.3 (velocity was itself softened from ±0.5 in the 2026-07
# audit). The push curriculum below still ramps 0 → ±0.08 → this final value so
# the sit-rise bootstrap isn't shoved around from step 0 (velocity pushes at
# full strength from step 0, but it starts standing, not seated/prone).
VELOCITY_PUSH_RANGE                 = (-0.3, 0.3)
IMU_ORIENTATION_RANDOMIZATION_ANGLE = 6.0  # match velocity (was 2.0 — pre-audit value; real IMU has ~5° systematic pitch error + estimator drift, 2° trained too narrow a band)

# Episode length: long enough for a gentle rise + brief stabilisation.
EPISODE_LENGTH_S = 6.0

# v6.2 episode contract: 1 s prepare, at most 5 s recovery, then 5 s hold.
# The extra second in the episode budget absorbs control-step/event boundaries.
V62_EPISODE_LENGTH_S = 12.0
V62_PREPARE_S = 1.0
V62_RECOVERY_DEADLINE_S = 5.0
V62_RECOVERY_CONFIRM_S = 0.4
V62_HOLD_S = 5.0
V62_RECOVERY_SUCCESS_BONUS = 5.0
V62_RECOVERY_EARLY_BONUS = 5.0
V62_RECOVERY_TIMEOUT_PENALTY = -5.0
V62_HOLD_SUCCESS_BONUS = 8.0
V62_PUSH_MAGNITUDE_STAGES = [
    {"step": 0, "magnitude_range": (0.0, 0.0)},
    {"step": 500 * 24, "magnitude_range": (0.05, 0.10)},
    {"step": 1500 * 24, "magnitude_range": (0.10, 0.25)},
    {"step": 3000 * 24, "magnitude_range": (0.20, 0.40)},
]

# v6.4 warm-starts from v4-stand: preserve a large standing fraction while
# gradually introducing ground recovery. Unlike v6.3, hard SO(3)/random-joint
# resets and face-up-dominated mixes are not presented from iteration zero.
V64_GROUND_STATE_STAGES = [
    {
        "step": 0,
        "params": {
            "standing_prob": 0.60, "sitting_prob": 0.20, "prone_prob": 0.20,
            "face_down_prob": 1.00, "side_prob": 0.0, "so3_prob": 0.0,
            "joint_random_prob": 0.0, "sitting_joint_noise_std": 0.05,
            "standing_joint_noise_std": 0.03, "sitting_tilt_max": 0.0,
        },
    },
    {
        "step": 500 * 24,
        "params": {
            "standing_prob": 0.45, "sitting_prob": 0.20, "prone_prob": 0.35,
            "face_down_prob": 0.80, "side_prob": 0.10, "so3_prob": 0.05,
            "joint_random_prob": 0.10, "sitting_joint_noise_std": 0.08,
            "standing_joint_noise_std": 0.05, "sitting_tilt_max": math.radians(5),
        },
    },
    {
        "step": 1500 * 24,
        "params": {
            "standing_prob": 0.30, "sitting_prob": 0.20, "prone_prob": 0.50,
            "face_down_prob": 0.65, "side_prob": 0.15, "so3_prob": 0.15,
            "joint_random_prob": 0.35, "sitting_joint_noise_std": 0.12,
            "standing_joint_noise_std": 0.08, "sitting_tilt_max": math.radians(10),
        },
    },
    {
        "step": 3000 * 24,
        "params": {
            "standing_prob": 0.20, "sitting_prob": 0.20, "prone_prob": 0.60,
            "face_down_prob": 0.50, "side_prob": 0.25, "so3_prob": 0.30,
            "joint_random_prob": 0.60, "sitting_joint_noise_std": 0.16,
            "standing_joint_noise_std": 0.12, "sitting_tilt_max": math.radians(15),
        },
    },
]

# v6.5 targets arbitrary grounded orientations, not just four canonical poses.
# Every stage already includes face-up and side falls; uniform SO(3) and random
# servo configurations expand gradually while preserving standing experience.
V65_GROUND_STATE_STAGES = [
    {
        "step": 0,
        "params": {
            "standing_prob": 0.40, "sitting_prob": 0.10, "prone_prob": 0.50,
            "face_down_prob": 0.50, "side_prob": 0.30, "so3_prob": 0.10,
            "joint_random_prob": 0.05, "joint_range_frac": 0.50,
            "sitting_joint_noise_std": 0.05, "standing_joint_noise_std": 0.03,
            "sitting_tilt_max": 0.0,
        },
    },
    {
        "step": 250 * 24,
        "params": {
            "standing_prob": 0.30, "sitting_prob": 0.10, "prone_prob": 0.60,
            "face_down_prob": 0.40, "side_prob": 0.30, "so3_prob": 0.30,
            "joint_random_prob": 0.20, "joint_range_frac": 0.65,
            "sitting_joint_noise_std": 0.08, "standing_joint_noise_std": 0.05,
            "sitting_tilt_max": math.radians(5),
        },
    },
    {
        "step": 500 * 24,
        "params": {
            "standing_prob": 0.20, "sitting_prob": 0.10, "prone_prob": 0.70,
            "face_down_prob": 0.35, "side_prob": 0.30, "so3_prob": 0.60,
            "joint_random_prob": 0.50, "joint_range_frac": 0.80,
            "sitting_joint_noise_std": 0.12, "standing_joint_noise_std": 0.08,
            "sitting_tilt_max": math.radians(10),
        },
    },
    {
        "step": 1500 * 24,
        "params": {
            "standing_prob": 0.15, "sitting_prob": 0.10, "prone_prob": 0.75,
            "face_down_prob": 0.33, "side_prob": 0.33, "so3_prob": 0.85,
            "joint_random_prob": 0.75, "joint_range_frac": 0.90,
            "sitting_joint_noise_std": 0.16, "standing_joint_noise_std": 0.12,
            "sitting_tilt_max": math.radians(15),
        },
    },
    {
        "step": 3000 * 24,
        "params": {
            "standing_prob": 0.10, "sitting_prob": 0.10, "prone_prob": 0.80,
            "face_down_prob": 0.34, "side_prob": 0.33, "so3_prob": 1.0,
            "joint_random_prob": 0.90, "joint_range_frac": 1.0,
            "sitting_joint_noise_std": 0.20, "standing_joint_noise_std": 0.15,
            "sitting_tilt_max": math.radians(15),
        },
    },
]

# v6.6 reverse curriculum: the maximum fall angle grows, but every later stage
# keeps the complete earlier 5°..max range. Standing and old recovery states are
# therefore rehearsed rather than replaced when new difficulty is introduced.
V66_GROUND_STATE_STAGES = [
    {
        "step": 0,
        "params": {
            "standing_prob": 0.50, "sitting_prob": 0.10, "prone_prob": 0.40,
            "face_down_prob": 0.34, "side_prob": 0.33,
            "tilt_min_deg": 5.0, "tilt_max_deg": 15.0, "tilt_aware_z": True,
            "so3_prob": 0.0, "joint_random_prob": 0.0, "joint_range_frac": 0.50,
            "sitting_joint_noise_std": 0.05, "standing_joint_noise_std": 0.03,
            "sitting_tilt_max": 0.0,
        },
    },
    {
        "step": 250 * 24,
        "params": {
            "standing_prob": 0.40, "sitting_prob": 0.10, "prone_prob": 0.50,
            "face_down_prob": 0.34, "side_prob": 0.33,
            "tilt_min_deg": 5.0, "tilt_max_deg": 30.0, "tilt_aware_z": True,
            "so3_prob": 0.0, "joint_random_prob": 0.05, "joint_range_frac": 0.60,
            "sitting_joint_noise_std": 0.06, "standing_joint_noise_std": 0.04,
            "sitting_tilt_max": math.radians(3),
        },
    },
    {
        "step": 500 * 24,
        "params": {
            "standing_prob": 0.30, "sitting_prob": 0.10, "prone_prob": 0.60,
            "face_down_prob": 0.34, "side_prob": 0.33,
            "tilt_min_deg": 5.0, "tilt_max_deg": 60.0, "tilt_aware_z": True,
            "so3_prob": 0.05, "joint_random_prob": 0.10, "joint_range_frac": 0.70,
            "sitting_joint_noise_std": 0.08, "standing_joint_noise_std": 0.05,
            "sitting_tilt_max": math.radians(5),
        },
    },
    {
        "step": 1000 * 24,
        "params": {
            "standing_prob": 0.20, "sitting_prob": 0.10, "prone_prob": 0.70,
            "face_down_prob": 0.34, "side_prob": 0.33,
            "tilt_min_deg": 5.0, "tilt_max_deg": 90.0, "tilt_aware_z": True,
            "so3_prob": 0.15, "joint_random_prob": 0.25, "joint_range_frac": 0.80,
            "sitting_joint_noise_std": 0.10, "standing_joint_noise_std": 0.08,
            "sitting_tilt_max": math.radians(8),
        },
    },
    {
        "step": 2000 * 24,
        "params": {
            "standing_prob": 0.15, "sitting_prob": 0.10, "prone_prob": 0.75,
            "face_down_prob": 0.34, "side_prob": 0.33,
            "tilt_min_deg": 5.0, "tilt_max_deg": 90.0, "tilt_aware_z": True,
            "so3_prob": 0.40, "joint_random_prob": 0.50, "joint_range_frac": 0.90,
            "sitting_joint_noise_std": 0.14, "standing_joint_noise_std": 0.10,
            "sitting_tilt_max": math.radians(12),
        },
    },
    {
        "step": 4000 * 24,
        "params": {
            "standing_prob": 0.10, "sitting_prob": 0.10, "prone_prob": 0.80,
            "face_down_prob": 0.34, "side_prob": 0.33,
            "tilt_min_deg": 5.0, "tilt_max_deg": 90.0, "tilt_aware_z": True,
            "so3_prob": 1.0, "joint_random_prob": 0.90, "joint_range_frac": 1.0,
            "sitting_joint_noise_std": 0.20, "standing_joint_noise_std": 0.15,
            "sitting_tilt_max": math.radians(15),
        },
    },
]

# ── Sitting source pose (asset.data.joint_pos index → angle in rad) ───────────
# Must match the *actual end-state* of the sit policy. Mirrors the sit env's
# SITTING_TARGET_OVERRIDES (microduck_sit_env_cfg.py) — the swept stable
# equilibrium pose (knee ±1.35 ≈ 77°, hip_pitch ∓0.4079 = slight fwd lean,
# ankles 0). Keep the two in sync: this reset IS the sit→stand hand-off.
# Neck/head intentionally omitted → reset stays at HOME so the standup policy
# starts from exactly where the sit policy converges.
# Articulation joint indices under mjlab 1.3.0 + canonical BAM. The passive jaw
# joints are NO LONGER part of the articulation (excluded from qpos), so the
# layout is the clean 14-joint order: 0-4 left leg, 5-8 neck/head, 9-13 right leg.
# (Previously passive_1/passive_2 sat at 9,10 and shifted the right leg to 11-15.)
SITTING_JOINT_OVERRIDES = {
    1:   0.0,      # left  hip_roll   (HOME -0.0873)
    2:  -0.4079,   # left  hip_pitch  (HOME -0.4579; +0.05 = slight fwd lean)
    3:   1.35,     # left  knee       (HOME -0.0049)
    4:   0.0,      # left  ankle      (HOME +0.4530)
    10:  0.0,      # right hip_roll   (HOME +0.0873)
    11:  0.4079,   # right hip_pitch  (HOME +0.4579)
    12: -1.35,     # right knee       (HOME +0.0049)
    13:  0.0,      # right ankle      (HOME -0.4530)
}

_LEG_JOINTS  = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]
_NECK_JOINTS = [5, 6, 7, 8]

# Trunk height targets (m).
# SIT_Z matches the sit env's measured seated equilibrium (trunk z at rest in
# the swept stable pose above). Was 0.07 (old robot); keep in sync with
# microduck_sit_env_cfg.py.
SIT_Z = 0.060
# STAND_Z = empirically-measured trunk z at the natural standing equilibrium
# (HOME joint pose, vertical trunk). Previously was 0.120 — 5 mm above
# what's mechanically reachable at HOME — which forced the policy into a
# back-lean compromise to satisfy the impossible height target. Measured
# via the velocity policy holding the robot still at zero command: 115 mm.
STAND_Z = 0.115

# ── Body pose command (reintroduced 2026-07-29) ───────────────────────────────
# Master toggle. OFF restores the previous env exactly: no body_pose command,
# zero-padded body_command obs slot (obs stays 61D either way), no tracking
# reward, no body-control curricula (including the conflict-relax stages on
# height_stand_sharp / upright_sharp / standing_composite).
ENABLE_BODY_CONTROL = True
# 6D command slot [x, y, z, roll, pitch, yaw] for obs parity with velocity/
# velstand, but only z/roll/pitch are tracked (axis_weights below) — the same
# 3 axes as the original standup body control and the runtime interface.
# x/y/yaw stay at a tiny "alive" range forever: the policy learns to ignore
# them (they're reward-uncorrelated noise) instead of leaving dead weights.
# z range is ASYMMETRIC: STAND_Z is the natural equilibrium at HOME, so there
# is plenty of crouch below it but only ~1 cm of leg extension above it.
# Angles capped at ±15°: velocity body-control run 1 showed ±20° trains
# twitchy/overdriven tilting.
BODY_CMD_MAX_Z_DOWN  = 0.04             # m, crouch below STAND_Z
BODY_CMD_MAX_Z_UP    = 0.030             # m, extend above STAND_Z
BODY_CMD_MAX_ANGLE   = math.radians(15)  # rad, trunk pitch/roll
BODY_CMD_ALIVE_XY    = 0.005             # m, permanent x/y noise range
BODY_CMD_ALIVE_ANGLE = 0.05              # rad, stage-0 / permanent-yaw range
# Exact-zero command probability at resample: keeps the deployment idle case
# ("stand at nominal, no command") trained (velocity run-1 lesson — uniform
# sampling never produces the all-zero command).
BODY_CMD_ZERO_PROB   = 0.3

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlModelCfg,
)
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from mjlab_microduck.robot.microduck_constants import MICRODUCK_STANDUP_ROBOT_CFG
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    MICRODUCK_ROUGH_TERRAINS_CFG,
    HEAD_BODY_NAMES,
    HEAD_POSE_CMD_RESAMPLE_S,
    BODY_POSE_CMD_RESAMPLE_S,
)
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg, SYMMETRY_CFG


def make_microduck_standup_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Create Microduck stand environment configuration (sit-keyframe start)."""

    site_names = ["left_foot", "right_foot"]

    feet_ground_cfg = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=r"^(left_foot_collision|right_foot_collision)$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )

    self_collision_cfg = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )

    foot_frictions_geom_names = ("left_foot_collision", "right_foot_collision")

    # ── Base config ───────────────────────────────────────────────────────────
    cfg = make_velocity_env_cfg()

    cfg.scene.entities = {"robot": MICRODUCK_STANDUP_ROBOT_CFG}
    cfg.scene.sensors  = (feet_ground_cfg, self_collision_cfg)
    cfg.viewer.body_name = "trunk_base"

    cfg.episode_length_s = EPISODE_LENGTH_S

    # ── Actions ───────────────────────────────────────────────────────────────
    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = 1.0

    # ── Rewards: drop walking-specific terms ──────────────────────────────────
    for name in [
        "track_linear_velocity",
        "track_angular_velocity",
        "air_time",
        "foot_clearance",
        "foot_swing_height",
        "foot_slip",
        "pose",
    ]:
        if name in cfg.rewards:
            del cfg.rewards[name]

    # ── Rewards: minimum-viable set for an organic standup policy ────────────
    # Single fixed target (STAND = HOME pose + STAND_Z), active from t=0. No
    # trajectory, no waypoints, no episode-progress gating. The policy is free
    # to discover any rise path that satisfies:
    #   (1) end-state matches the HOME pose + STAND_Z
    #   (2) rise is gentle (low |a_z| throughout)
    #   (3) trunk stays upright throughout (failure mode: tip backward while
    #       extending legs; no "low z is safe" regime as in sit)
    #   (4) joint/action motion stays smooth (sim2real regularisers)
    #
    # 2026-07 TRANSFER FIX (violent/shaky on the real robot): ALL task weights
    # below divided by 4 (8→2, 30→7.5, 15→3.75, …) so the total task mass
    # (~12) matches velocity's (~11) and the shared sim2real regularisers act
    # at the same RELATIVE strength as in the well-transferring velocity env.
    # Previously the task mass was ~49, so nominally-identical regulariser
    # weights were effectively ~4× weaker here → jitter/limit-cycle around the
    # standing point was nearly free. Internal ratios between task terms are
    # unchanged (uniform scaling), so the per-term rationale comments below
    # still hold — just read their absolute reward numbers ×4. PPO normalises
    # advantages, so the global scale itself doesn't matter; only the
    # task↔regulariser ratio does.

    # Pose target — legs+hips+knees+ankles. target_overrides=None → HOME.
    cfg.rewards["pose_stand_legs"] = RewardTermCfg(
        func=microduck_mdp.pose_target_match,
        weight=2.0,
        params={
            "std": 0.5,
            "joint_indices": _LEG_JOINTS,
            "target_overrides": None,   # HOME = standing
        },
    )

    # Head pose tracking (commandable head control, like the velocity env).
    # Replaces the old pose_stand_neck reward (which pinned the neck/head to HOME)
    # — the neck/head are now steered by the head_pose command instead. Removed
    # from pose_stand_l1 / standing_composite below for the same reason, so no
    # reward fights head_pose_tracking's gradient.
    cfg.rewards["head_pose_tracking"] = RewardTermCfg(
        func=microduck_mdp.head_pose_tracking,
        weight=0.75,
        params={"command_name": "head_pose", "std": 0.5},
    )

    # Head DC-droop penalty (velocity's fix, standup-adapted). L1 on a 1 s EMA
    # of the head tracking error — prices only the sustained gravity sag the
    # policy can cancel by biasing the neck command up; transient motion
    # averages out. TWO standup-specific safeties, both mandatory here:
    #  - UPRIGHT GATE (same values as arrival_damping): the gate multiplies the
    #    error feeding the EMA, so the ground/rising phase accumulates NOTHING
    #    — no reward wall at the finish line, no tax on the head-pivot flip
    #    (the retired head_impact_penalty froze the policy exactly that way).
    #  - STARTS AT 0, introduced at iter 3000 by the curriculum below — same
    #    discovery-vs-refinement timing as arrival_damping/torque_rate.
    cfg.rewards["head_pose_bias"] = RewardTermCfg(
        func=microduck_mdp.head_pose_bias_penalty,
        weight=0.0,  # ramped by head_pose_bias_weight curriculum
        params={
            "command_name":       "head_pose",
            "tau_s":              1.0,
            "gate_height_low":    0.09,
            "gate_height_high":   0.11,
            "gate_tilt_full_deg": 20.0,
            "gate_tilt_zero_deg": 45.0,
        },
    )

    # L1 bootstrap — constant gradient even when far from HOME.
    # Bumped 2 → 5: at convergence the policy parks ~0.18 rad off-HOME (mostly
    # bent knees) costing only -0.35/step at weight 2 — cheap enough to ignore.
    # At weight 5 that error costs -0.9/step, forcing the policy to actually
    # close the gap on the remaining joints.
    cfg.rewards["pose_stand_l1"] = RewardTermCfg(
        func=microduck_mdp.pose_l1_penalty,
        weight=1.25,
        params={
            # Legs only — neck/head are steered by head_pose_tracking.
            "joint_indices": _LEG_JOINTS,
            "target_overrides": None,
        },
    )

    # Trunk height target — two-layer Gaussian to get both bootstrap reach
    # AND a sharp peak at STAND_Z.
    #  - ``height_stand``: wide std (0.04), for the bootstrap pull from sit.
    #  - ``height_stand_sharp``: narrow std (0.015), creates a strong gradient
    #    in the final cm. Earlier runs converged at z ≈ 0.109 because the
    #    wide-std Gaussian was already saturated (0.93/1.0) — no gradient to
    #    pull the last cm. The sharp layer adds 0.36→1.0 reward jump in that
    #    same range, ~3× the marginal pull.
    cfg.rewards["height_stand"] = RewardTermCfg(
        func=microduck_mdp.height_target_gaussian,
        weight=1.0,
        params={
            "std":           0.04,
            "target_height": STAND_Z,
            "asset_cfg":     SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )
    cfg.rewards["height_stand_sharp"] = RewardTermCfg(
        func=microduck_mdp.height_target_gaussian,
        weight=1.0,
        params={
            "std":           0.015,
            "target_height": STAND_Z,
            "asset_cfg":     SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )
    # L1 bumped 10 → 30: previous run plateaued sitting still because the
    # static-sit basin (-0.5 reward from L1 + everything else positive) was
    # net positive. At weight 30, sitting still costs -1.5/step — net cost
    # of "stay sitting" forces exploration.
    cfg.rewards["height_stand_l1"] = RewardTermCfg(
        func=microduck_mdp.height_l1_penalty,
        weight=7.5,
        params={
            "target_height": STAND_Z,
            "asset_cfg":     SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )

    # Reward upward CoM velocity below STAND_Z — pays for the *motion* of
    # rising, not just for the destination. Critical bootstrap: with only
    # destination rewards, "stay sitting upright collecting most-of-pose +
    # upright" was the dominant local optimum. Rewarding vz > 0 directly
    # makes any rise attempt immediately positive. Gates off above
    # max_height so the policy can't farm it by bobbing.
    # max_height set just above STAND_Z (0.12 → 0.125) so the reward stays
    # active through the final cm of rise. Earlier 0.11 caused the policy to
    # park at ~0.108 (gate-off altitude) and never finish the climb.
    # NO max_vz cap (reverted 2026-07-24, second broken run): capping the
    # rewarded rise speed — even at a generous 0.30 — shrinks the payoff of
    # noisy recovery ATTEMPTS during the discovery phase, and face-up/face-down
    # recovery never got learned. Both broken runs shared the same wandb
    # signature regardless of cap value (0.15 or 0.30) and gate tuning:
    # standing metrics drop at the ground_state_mix stages (1500/2500) instead
    # of recovering like the reference run. Smoothing is now done by the
    # LATE-phased penalty curricula below instead (see arrival_damping /
    # smoothness_polish comments).
    cfg.rewards["com_upward_velocity"] = RewardTermCfg(
        func=microduck_mdp.com_upward_velocity,
        weight=0.75,
        params={
            "asset_cfg":  SceneEntityCfg("robot", body_names=("trunk_base",)),
            "max_height": 0.125,
        },
    )

    # Gentle rise — penalty on |a_z|. Compatible with com_upward_velocity:
    # constant positive vz collects upward-velocity reward AND has a_z = 0,
    # so the two pressures together select for smooth constant-velocity rise.
    # NOTE this term is GLOBAL (not phase-gated): prone flips pay it in full
    # (impacts + push-off are |a_z| spikes). The 2026-07-24 attempt to double
    # it to -0.01 contributed to the face-up freeze; -0.005 is the ceiling
    # unless it gets a height/tilt gate like arrival_damping.
    # ⚠️ POSITIVE weight: trunk_vertical_accel_penalty ALREADY returns -|a_z|.
    # The previous -0.005 double-negated into a (small) reward for vertical
    # shocks — the same sign bug roller_standup found and fixed in its
    # gentle_rise, confirmed again on the sitstand run 7ev90yd9 (its
    # Episode_Reward/gentle_motion logged POSITIVE). Keep magnitude small:
    # |a_z| is unavoidable during prone flips, a big weight is a motion-blocker.
    cfg.rewards["gentle_rise"] = RewardTermCfg(
        func=microduck_mdp.trunk_vertical_accel_penalty,
        weight=0.005,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",))},
    )

    # Arrival damper — trunk ω_xy², gated on height AND tilt (zero above 45°
    # tilt / below 0.09 m, full below 20° tilt / above 0.11 m). Targets the
    # real-robot failure loop: rise → overshoot vertical → tip → retry.
    #
    # STARTS AT WEIGHT 0 — introduced at iter 3000 by the arrival_damping
    # curriculum below. Two broken runs (2026-07-24) proved that ANY
    # attempt-tax active during the recovery DISCOVERY phase (ground_state_mix
    # ramps face-down/face-up until iter 2500) prevents the flip from being
    # found at all: exploration of the hard poses is noisy thrash, taxing it
    # makes attempts net-negative, "do nothing" wins. Gate refinement (tilt
    # gating, halved weight, generous vz cap) did NOT change the failure
    # signature — the fix is timing, not magnitude. From iter 3000 the skills
    # already exist and keep being exercised by prone resets, so the damping
    # fine-tunes their execution instead of blocking their discovery.
    cfg.rewards["arrival_damping"] = RewardTermCfg(
        func=microduck_mdp.body_ang_vel_at_height,
        weight=0.0,
        params={
            "height_low":    0.09,
            "height_high":   0.11,
            "tilt_full_deg": 20.0,
            "tilt_zero_deg": 45.0,
            "asset_cfg":     SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )

    # Upright — two-layer like the height reward.
    #  - ``upright_linear``: cos(tilt). Strong gradient at high tilt (e.g.,
    #    while inverted at the start of a recovery), weak near vertical.
    #    Provides bootstrap pull from any orientation.
    #  - ``upright_sharp``: exp(-tilt²/std²) with std ≈ 6°. Gradient is
    #    STRONGEST in the near-vertical regime where the linear version
    #    runs out of steam. Previous run converged at ~37° back-lean because
    #    the linear pull at small tilt becomes weak; this term punishes that
    #    exact regime.
    cfg.rewards["upright_linear"] = RewardTermCfg(
        func=microduck_mdp.body_upright_linear,
        weight=1.5,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",))},
    )
    # Sharp Gaussian upright, gated by trunk z. Pays only when the robot is
    # actually at the standing height — prevents the "crouch low and vertical"
    # exploit. Broadened std 0.1 → 0.3 (≈17°): too sharp before, scored
    # near-zero at the lean basin (no gradient). With 0.3, the lean basin
    # at z=0.111 (smoothstep ~0.91) and tilt 37° (gaussian ~0.11) scores
    # ~0.1 = visible gradient that pulls toward vertical.
    cfg.rewards["upright_sharp"] = RewardTermCfg(
        func=microduck_mdp.upright_gaussian_at_height,
        weight=1.5,
        params={
            "std":         0.3,
            "height_low":  SIT_Z,
            "height_high": STAND_Z,
            "asset_cfg":   SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )

    # Smooth multiplicative goal-state score (broad stds).
    # The previous tight stds (height=0.015, upright=0.15, pose=0.20) had
    # the composite at ~5e-5 at the lean basin — invisible to the policy,
    # zero gradient. Broadening so the lean basin scores ~0.2 (visible
    # gradient) while the goal still scores ~1.0 (clear attractor).
    cfg.rewards["standing_composite"] = RewardTermCfg(
        func=microduck_mdp.standing_composite_score,
        weight=3.75,
        params={
            "target_height":    STAND_Z,
            "height_std":       0.04,    # 4cm — broad, covers the climb
            "upright_std":      0.40,    # ≈ 23° — lean basin scores ~0.3
            "pose_std":         0.40,    # joint-RMS, broad enough for partial pose
            "joint_indices":    _LEG_JOINTS,   # neck/head steered by head_pose_tracking
            "target_overrides": None,
            "asset_cfg":        SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )

    # Body pose tracking — z/roll/pitch only (axis_weights), the runtime
    # body-control axes. Locomotion variant (not body_pose_tracking_6d) so the
    # unused x/y axes wouldn't reference the spawn origin, which the robot
    # leaves during prone flips. Weight starts at 0; body_pose_tracking_weight
    # ramps it in from iter 2500 (after ground_state_mix finishes) so recovery
    # discovery is untouched. While prone/rising the reward is ≈0 on all
    # tracked axes, so before the robot stands it is just another standing
    # attractor — unlike motion penalties, it can't tax flip/rise attempts.
    # Tight stds on purpose (standup phase-2 lesson): at 1 cm z error with
    # z_std=0.01 the axis reward drops to 0.37 (real gradient); 0.02 → 0.78.
    if ENABLE_BODY_CONTROL:
        cfg.rewards["body_pose_tracking"] = RewardTermCfg(
            func=microduck_mdp.body_pose_tracking_locomotion,
            weight=0.0,
            params={
                "command_name": "body_pose",
                "nominal_height": STAND_Z,
                "z_std": 0.01,
                "angle_std": math.radians(5),
                "axis_weights": (0.0, 0.0, 1.0, 1.0, 1.0, 0.0),
                "vel_gate_command_name": None,
            },
        )

    # ── Sim2real regularisers — MATCHED to velocity (2026-07) ───────────────
    # velocity's exact set and absolute weights:
    #   • action_rate_l2: -0.1 at stage 0, ramped -0.1 → -1.0 by iter 1500
    #     (action_rate_weight curriculum below, velocity's exact stages)
    #   • body_ang_vel -0.05, angular_momentum -0.02
    #   • microduck-only extras DROPPED, like velocity drops them:
    #     neck_action_rate_l2, joint_torques_l2, joint_torque_rate_l2, soft_landing
    # Parity is made REAL by the ÷4 task-stack scaling above — previously the
    # same absolute weights were ~4× weaker relative to the ~49 task mass.
    #
    # HISTORY / RISK: at the OLD task scale, raising body_ang_vel to -0.15 and
    # the action_rate end to -1.2 killed back-recovery (both are motion-blockers
    # for the flip). At the new ÷4 scale, body_ang_vel -0.05 ≈ -0.2 old-units —
    # WATCH face-down/face-up recovery as ground_state_mix ramps them in
    # (iters 600–2500). If recovery freezes: halve body_ang_vel to -0.025
    # first, then soften the action_rate curriculum end to -0.6.
    #
    # 2026-07 smoothness polish (rise violent + overshoot-retry loop on the
    # real robot after the ÷4 rescale): joint_torque_rate_l2 (anti-jitter:
    # penalizes torque CHANGE, not magnitude/rotation) + arrival_damping
    # (rewards block above). BOTH start at weight 0 and are introduced at iter
    # 3000 by the smoothness-polish curricula below — the reward set is
    # IDENTICAL to the working 2026-07-23 run until then. See the
    # arrival_damping comment for why timing (discovery vs fine-tuning), not
    # magnitude, is what decides whether these terms break recovery.
    cfg.rewards["action_rate_l2"] = RewardTermCfg(func=mdp.action_rate_l2, weight=-0.1)
    cfg.rewards["joint_torque_rate_l2"] = RewardTermCfg(
        func=microduck_mdp.joint_torque_rate_l2, weight=0.0
    )

    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["body_ang_vel"].weight = -0.05      # motion-blocker: kept LIGHT (velocity value)
    cfg.rewards["angular_momentum"].weight = -0.02  # velocity value
    cfg.rewards.pop("soft_landing", None)           # velocity removes it

    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost,
        weight=-1.0,
        params={"sensor_name": self_collision_cfg.name},
    )

    # Drop only the base "upright" Gaussian — standup uses its own
    # upright_linear/upright_sharp instead. (angular_momentum kept above to match
    # velocity; soft_landing/hip_yaw_roll_deviation dropped to match velocity.)
    if "upright" in cfg.rewards:
        del cfg.rewards["upright"]

    # ── Observations (identical layout to walking / sit policies) ─────────────
    del cfg.observations["actor"].terms["base_lin_vel"]

    cfg.observations["critic"].terms["base_lin_vel"] = ObservationTermCfg(
        func=mdp.base_lin_vel, scale=1.0,
    )
    # mjlab 1.3.0 base template adds sensor-based foot_height + height_scan obs.
    # Standup has no terrain-height sensor (and drops the walking foot rewards),
    # so remove these terms. foot_air_time/foot_contact(_forces) use the
    # feet_ground_contact sensor, which standup does define, so they stay.
    del cfg.observations["critic"].terms["foot_height"]
    del cfg.observations["actor"].terms["height_scan"]
    del cfg.observations["critic"].terms["height_scan"]
    # The retained sensor-derived critic terms get the NaN-safe wrappers: a
    # non-finite contact force slips past robot_state_is_nan (it checks joint +
    # root state only) and a single NaN here kills the run via rsl_rl's
    # check_nan — the 2026-08-21 Velocity2-Rough-Backlash crash. Standup lands
    # and flips constantly, so degenerate contacts are MORE likely here.
    for _term, _safe in (
        ("foot_contact_forces", microduck_mdp.foot_contact_forces_safe),
        ("foot_air_time", microduck_mdp.foot_air_time_safe),
    ):
        if _term in cfg.observations["critic"].terms:
            cfg.observations["critic"].terms[_term].func = _safe

    gravity_term_name = "projected_gravity"
    cfg.observations["actor"].terms[gravity_term_name] = deepcopy(
        cfg.observations["actor"].terms[gravity_term_name]
    )
    cfg.observations["actor"].terms["base_ang_vel"] = deepcopy(
        cfg.observations["actor"].terms["base_ang_vel"]
    )

    # IMU obs delay: max_lag 1 (was 3 = 60 ms worst case) — match velocity's
    # 2026-07 audit value; the real dxl IMU path is fast (±20 ms envelope).
    cfg.observations["actor"].terms["base_ang_vel"].delay_min_lag = 0
    cfg.observations["actor"].terms["base_ang_vel"].delay_max_lag = 1
    cfg.observations["actor"].terms["base_ang_vel"].delay_update_period = 64
    cfg.observations["actor"].terms[gravity_term_name].delay_min_lag = 0
    cfg.observations["actor"].terms[gravity_term_name].delay_max_lag = 1
    cfg.observations["actor"].terms[gravity_term_name].delay_update_period = 64

    # Obs noise matched to the velocity env.
    cfg.observations["actor"].terms["base_ang_vel"].noise    = Unoise(n_min=-0.03, n_max=0.03)
    cfg.observations["actor"].terms[gravity_term_name].noise = Unoise(n_min=-0.01, n_max=0.01)
    cfg.observations["actor"].terms["joint_pos"].noise       = Unoise(n_min=-0.001, n_max=0.001)
    cfg.observations["actor"].terms["joint_vel"].noise       = Unoise(n_min=-0.25, n_max=0.25)

    # IMU mounting-misalignment DR (match velocity): per-env constant rotation of
    # the IMU-derived actor obs; critic keeps the true values.
    if ENABLE_IMU_ORIENTATION_RANDOMIZATION:
        av = cfg.observations["actor"].terms["base_ang_vel"]
        av.func = microduck_mdp.base_ang_vel_imu_misaligned
        av.params = {"max_angle_deg": IMU_ORIENTATION_RANDOMIZATION_ANGLE}
        g = cfg.observations["actor"].terms[gravity_term_name]
        g.func = microduck_mdp.projected_gravity_imu_misaligned
        g.params = {"max_angle_deg": IMU_ORIENTATION_RANDOMIZATION_ANGLE}

    cfg.observations["actor"].terms["joint_vel"] = deepcopy(
        cfg.observations["actor"].terms["joint_vel"]
    )
    cfg.observations["actor"].terms["joint_vel"].delay_min_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_max_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_update_period = 0

    # Deepcopy joint_pos/joint_vel per group (they share base-template objects) so
    # the encoder-bias `biased` flag below applies to the actor only.
    passive_excluded = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",))
    for grp in ("actor", "critic"):
        for term in ("joint_pos", "joint_vel"):
            cfg.observations[grp].terms[term] = deepcopy(cfg.observations[grp].terms[term])
            cfg.observations[grp].terms[term].params["asset_cfg"] = deepcopy(passive_excluded)

    # Encoder-bias DR (match velocity): actor sees joint_pos + per-env bias; critic
    # keeps the true joint pos. Requires the base-template encoder_bias event.
    if ENABLE_ENCODER_BIAS:
        cfg.events["encoder_bias"].params["bias_range"] = ENCODER_BIAS_RANGE
        cfg.observations["actor"].terms["joint_pos"].params["biased"] = True
        cfg.observations["critic"].terms["joint_pos"].params["biased"] = False
    else:
        cfg.events.pop("encoder_bias", None)

    # ── Head pose command (commandable head control, like the velocity env) ───
    # 4D deltas-from-HOME on neck/head joints: [neck_pitch, head_pitch, head_yaw,
    # head_roll]. Tracked by head_pose_tracking below; ranges widened by the
    # head_pose_range curriculum. Same per-joint caps as the velocity env.
    cfg.commands["head_pose"] = microduck_mdp.UniformPoseCommandCfg(
        resampling_time_range=HEAD_POSE_CMD_RESAMPLE_S,
        ranges=(
            (-0.05, 0.05),    # neck_pitch
            (-0.05, 0.05),    # head_pitch
            (-0.07, 0.07),    # head_yaw
            (-0.015, 0.015),  # head_roll
        ),
    )

    # ── Body pose command (6D delta from nominal standing) ───────────────────
    # [x, y, z, roll, pitch, yaw]. Only z/roll/pitch are tracked (see
    # body_pose_tracking below); x/y/yaw are permanent alive-range noise.
    # Ranges start tiny; the body_pose_range curriculum widens z/roll/pitch
    # once the recovery skills exist (ground_state_mix final at 2500).
    if ENABLE_BODY_CONTROL:
        cfg.commands["body_pose"] = microduck_mdp.UniformPoseCommandCfg(
            resampling_time_range=BODY_POSE_CMD_RESAMPLE_S,
            zero_command_prob=BODY_CMD_ZERO_PROB,
            ranges=(
                (-BODY_CMD_ALIVE_XY, BODY_CMD_ALIVE_XY),        # x (m)
                (-BODY_CMD_ALIVE_XY, BODY_CMD_ALIVE_XY),        # y (m)
                (-0.005, 0.005),                                # z (m)
                (-BODY_CMD_ALIVE_ANGLE, BODY_CMD_ALIVE_ANGLE),  # roll
                (-BODY_CMD_ALIVE_ANGLE, BODY_CMD_ALIVE_ANGLE),  # pitch
                (-BODY_CMD_ALIVE_ANGLE, BODY_CMD_ALIVE_ANGLE),  # yaw
            ),
        )

    # Command obs slots. head_command is the real head_pose command; the
    # body_command slot carries the real body_pose command when body control is
    # enabled, and zero padding otherwise (obs shape identical either way).
    # Layout parity with velocity/velstand: [twist(3), head_pose(4), body_pose(6)].
    for group in ("actor", "critic"):
        cfg.observations[group].terms["head_command"] = ObservationTermCfg(
            func=mdp.generated_commands, params={"command_name": "head_pose"},
        )
        if ENABLE_BODY_CONTROL:
            cfg.observations[group].terms["body_command"] = ObservationTermCfg(
                func=mdp.generated_commands, params={"command_name": "body_pose"},
            )
        else:
            cfg.observations[group].terms["body_command"] = ObservationTermCfg(
                func=microduck_mdp.zero_command_padding, params={"dim": 6},
            )

    # ── Command: tiny noise around zero (kept for obs-shape parity) ──────────
    command = cfg.commands["twist"]
    command.rel_standing_envs = 0.0
    command.rel_heading_envs  = 0.0
    command.heading_command   = False
    command.ranges.heading    = None
    command.resampling_time_range = (EPISODE_LENGTH_S, EPISODE_LENGTH_S * 2)
    command.debug_vis = False
    command.ranges.lin_vel_x = (-0.01, 0.01)
    command.ranges.lin_vel_y = (-0.01, 0.01)
    command.ranges.ang_vel_z = (-0.05, 0.05)
    cfg.commands["twist"] = microduck_mdp.VelocityCommandCommandOnlyCfg(**vars(command))

    # ── Terminations ──────────────────────────────────────────────────────────
    # Robot starts seated — tilt-based fall termination doesn't apply here.
    if "fell_over" in cfg.terminations:
        del cfg.terminations["fell_over"]
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=microduck_mdp.robot_state_is_nan,
        time_out=False,
        params={"sensor_names": ("feet_ground_contact",)},
    )

    # ── Events ────────────────────────────────────────────────────────────────
    # BAM (mjlab_frictionloss branch) writes per-env dof_frictionloss/dof_damping
    # every step; this no-op event registers those fields for per-world expansion.
    cfg.events["expand_bam_friction_fields"] = EventTermCfg(
        func=microduck_mdp.expand_bam_friction_fields,
        mode="startup",
    )

    cfg.events["reset_action_history"] = EventTermCfg(
        func=microduck_mdp.reset_action_history,
        mode="reset",
    )
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = foot_frictions_geom_names
    cfg.events["foot_friction"].params["ranges"] = (0.7, 1.3)  # match velocity

    # Start in the sitting keyframe with noise on joints + trunk tilt. Real
    # deployment hand-off from the sit policy won't reproduce the SIT
    # keyframe exactly — the standup policy must be robust to a band of
    # plausible "sit-ish" starts. Without noise the policy was overfitting
    # to the exact canonical SIT pose.
    cfg.events["set_ground_state"] = EventTermCfg(
        func=microduck_mdp.set_random_ground_state,
        mode="reset",
        params={
            # Initialize from any pose, 25% each: front (face-down), back
            # (face-up), sitting keyframe, and already-standing (so the policy
            # also learns to *hold* a stand, not only to rise).
            # Initial mix = curriculum stage 0 (easy); the ground_state_mix
            # curriculum ramps these easy→hard over training. Face-up (back) starts
            # at 0 and is introduced late (hardest recovery).
            "face_down_prob":            0.20,  # belly to floor (+90° pitch)
            "face_up_prob":              0.00,  # back to floor (-90° pitch) — introduced late
            "sitting_prob":              0.40,  # sit keyframe (deployment hand-off)
            "standing_prob":             0.40,  # already upright at standing height
            # Prone reset height: trunk rests at ~0.044 m face-down (measured), so
            # spawn just above the ground rather than the 0.20–0.25 default (which
            # would free-fall ~15 cm before landing).
            "prone_z_min":               0.05,
            "prone_z_max":               0.09,
            # Partial-roll noise on face-up spawns (±90° about the body long
            # axis): back-recovery was seed-lucky (1 success / 3 failures with
            # equivalent rewards) because the reward landscape from flat
            # supine to prone is flat — no gradient until the roll completes.
            # Near-on-side spawns put starts partway along the roll → built-in
            # reverse curriculum. See set_random_ground_state in mdp.py.
            "face_up_roll_max":          math.radians(90),
            "sitting_joint_overrides":   SITTING_JOINT_OVERRIDES,
            "sitting_joint_noise_std":   0.12,           # ≈ 7° per joint
            "sitting_tilt_max":          math.radians(10),  # ±10° pitch/roll
            # Seated equilibrium is SIT_Z=0.060 — band is −1cm/+3cm around it
            # (same spread as when equilibrium was 0.07 with 0.06–0.10).
            "sitting_z_min":             0.05,
            "sitting_z_max":             0.09,
            # Standing init: trunk just above the measured equilibrium (STAND_Z=0.115).
            "standing_z_min":            0.11,
            "standing_z_max":            0.12,
        },
    )

    if ENABLE_VELOCITY_PUSHES:
        interval = (0.5, 1.0) if play else VELOCITY_PUSH_INTERVAL_S
        cfg.events["push_robot"] = EventTermCfg(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=interval,
            params={
                "velocity_range": {
                    "x": VELOCITY_PUSH_RANGE,
                    "y": VELOCITY_PUSH_RANGE,
                },
                "asset_cfg": SceneEntityCfg("robot"),
            },
        )

    if ENABLE_COM_RANDOMIZATION:
        # mjlab 1.3.0: stock dr.body_ipos (operation="add") reads the compile-time
        # default each reset → non-accumulating natively.
        cfg.events["randomize_com"] = EventTermCfg(
            func=dr.body_ipos,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
                "operation": "add",
                "ranges": (-COM_RANDOMIZATION_RANGE, COM_RANDOMIZATION_RANGE),
            },
        )

    if ENABLE_HEAD_COM_RANDOMIZATION:
        # Match velocity: randomize the CoM of the head-assembly bodies.
        cfg.events["randomize_head_com"] = EventTermCfg(
            func=dr.body_ipos,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=HEAD_BODY_NAMES),
                "operation": "add",
                "ranges": (-HEAD_COM_RANDOMIZATION_RANGE, HEAD_COM_RANDOMIZATION_RANGE),
            },
        )

    if ENABLE_ARMATURE_RANDOMIZATION:
        # Match velocity: reflected rotor inertia (non-accumulating, affects BAM).
        cfg.events["randomize_armature"] = EventTermCfg(
            func=dr.joint_armature,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*",)),
                "operation": "scale",
                "ranges": ARMATURE_RANDOMIZATION_RANGE,
            },
        )

    if ENABLE_KP_RANDOMIZATION or ENABLE_KD_RANDOMIZATION:
        kp_range = KP_RANDOMIZATION_RANGE if ENABLE_KP_RANDOMIZATION else (1.0, 1.0)
        kd_range = KD_RANDOMIZATION_RANGE if ENABLE_KD_RANDOMIZATION else (1.0, 1.0)
        cfg.events["randomize_motor_gains"] = EventTermCfg(
            func=microduck_mdp.randomize_delayed_actuator_gains,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "operation": "scale",
                "kp_range": kp_range,
                "kd_range": kd_range,
            },
        )

    if ENABLE_MASS_INERTIA_RANDOMIZATION:
        # match velocity: physics-consistent mass+inertia via pseudo_inertia
        # (alpha scales both by e^(2α), CoM untouched). Startup mode. The old
        # custom randomize_mass_and_inertia was a no-op under mjlab 1.3.0.
        _mi_lo, _mi_hi = MASS_INERTIA_RANDOMIZATION_RANGE
        cfg.events["randomize_mass_inertia"] = EventTermCfg(
            func=dr.pseudo_inertia,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
                "alpha_range": (math.log(_mi_lo) / 2.0, math.log(_mi_hi) / 2.0),
            },
        )

    if ENABLE_JOINT_FRICTION_RANDOMIZATION:
        # match velocity: scale BAM's friction budget per-env via the
        # FrictionDRBamActuator hook (dof_frictionloss is zeroed under BAM).
        cfg.events["randomize_joint_friction"] = EventTermCfg(
            func=microduck_mdp.randomize_bam_friction,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "scale_range": JOINT_FRICTION_RANDOMIZATION_RANGE,
            },
        )

    # NOTE: IMU mounting-misalignment is applied at the OBSERVATION level below
    # (matching velocity) — the old event-based randomize_imu_orientation wrote
    # site_quat, which under mjlab 1.3.0 is neither per-env nor read by the obs.

    # ── Terrain ───────────────────────────────────────────────────────────────
    if not rough:
        cfg.scene.terrain.terrain_type = "plane"
        cfg.scene.terrain.terrain_generator = None
    else:
        cfg.scene.terrain.terrain_type = "generator"
        cfg.scene.terrain.terrain_generator = MICRODUCK_ROUGH_TERRAINS_CFG
        if play:
            cfg.scene.terrain.terrain_generator.curriculum = False
            cfg.scene.terrain.terrain_generator.num_cols = 5
            cfg.scene.terrain.terrain_generator.num_rows = 5

    # ── Curriculum ────────────────────────────────────────────────────────────
    if not rough:
        del cfg.curriculum["terrain_levels"]
    del cfg.curriculum["command_vel"]

    # Init-pose curriculum: ramp the set_ground_state mix from EASY → HARD instead
    # of a flat 25/25/25/25 from step 0. With the flat split the policy optimized
    # the easy majority (hold-stand + sit-rise) and left the hard poses under-
    # trained — front only partially rose and face-up (back) froze into "do
    # nothing". This introduces standing/sitting first, then face-down, then
    # face-up last, and biases toward the hard poses late so they get the most
    # practice. (event_param_curriculum shallow-merges these keys into the live
    # set_ground_state event; the z-ranges / joint overrides are left untouched.)
    cfg.curriculum["ground_state_mix"] = CurriculumTermCfg(
        func=microduck_mdp.event_param_curriculum,
        params={
            "event_name": "set_ground_state",
            "param_stages": [
                # step,          standing, sitting, face_down(front), face_up(back)
                {"step": 0,          "params": {"standing_prob": 0.40, "sitting_prob": 0.40, "face_down_prob": 0.20, "face_up_prob": 0.00}},
                {"step": 600 * 24,   "params": {"standing_prob": 0.25, "sitting_prob": 0.30, "face_down_prob": 0.35, "face_up_prob": 0.10}},
                {"step": 1500 * 24,  "params": {"standing_prob": 0.20, "sitting_prob": 0.25, "face_down_prob": 0.30, "face_up_prob": 0.25}},
                {"step": 2500 * 24,  "params": {"standing_prob": 0.15, "sitting_prob": 0.20, "face_down_prob": 0.30, "face_up_prob": 0.35}},
            ],
        },
    )

    # Head pose command range curriculum — same per-joint widening as the velocity
    # env (5% → 100% of each joint's reachable delta from HOME over ~2000 iters).
    cfg.curriculum["head_pose_range"] = CurriculumTermCfg(
        func=microduck_mdp.pose_command_range_curriculum,
        params={
            "command_name": "head_pose",
            "range_stages": [
                {"step": 0,         "ranges": ((-0.05, 0.05),  (-0.05, 0.05),  (-0.07, 0.07),  (-0.015, 0.015))},
                {"step": 500 * 24,  "ranges": ((-0.17, 0.17),  (-0.17, 0.17),  (-0.21, 0.21),  (-0.047, 0.047))},
                {"step": 1000 * 24, "ranges": ((-0.39, 0.39),  (-0.39, 0.39),  (-0.49, 0.49),  (-0.11, 0.11))},
                {"step": 1500 * 24, "ranges": ((-0.72, 0.72),  (-0.72, 0.72),  (-0.91, 0.91),  (-0.20, 0.20))},
                {"step": 2000 * 24, "ranges": ((-1.10, 1.10),  (-1.10, 1.10),  (-1.40, 1.40),  (-0.31, 0.31))},
            ],
        },
    )

    # NOTE: the earlier head_pose_std / head_pose_weight curricula (band-aids for
    # the head-droop) were removed — the droop was a backward-CoM balance crutch,
    # fixed at the source by the STAND2 forward-shifted standing pose. head_pose
    # tracking stays at its baseline (weight 3.0, std 0.5) + head_pose_range.

    # CoM-randomization range curricula — match velocity (ramp 0.003 → 0.015 trunk,
    # 0.003 → 0.01 head over the first ~1500 / ~1000 iters). Trunk capped at
    # ±15 mm per velocity's 2026-07 audit: beyond that the randomized CoM can
    # leave the foot support polygon entirely, which trains hyper-reactive
    # correction. (The old 0.02 final stage here exceeded that cap.)
    if ENABLE_COM_RANDOMIZATION:
        cfg.curriculum["com_range"] = CurriculumTermCfg(
            func=microduck_mdp.com_range_curriculum,
            params={
                "event_name": "randomize_com",
                "range_stages": [
                    {"step": 0,         "range": 0.003},
                    {"step": 500 * 24,  "range": 0.005},
                    {"step": 1000 * 24, "range": 0.01},
                    {"step": 1500 * 24, "range": 0.015},
                ],
            },
        )

    if ENABLE_HEAD_COM_RANDOMIZATION:
        cfg.curriculum["head_com_range"] = CurriculumTermCfg(
            func=microduck_mdp.com_range_curriculum,
            params={
                "event_name": "randomize_head_com",
                "range_stages": [
                    {"step": 0,         "range": 0.003},
                    {"step": 500 * 24,  "range": 0.005},
                    {"step": 1000 * 24, "range": 0.01},
                ],
            },
        )

    if ENABLE_VELOCITY_PUSHES:
        cfg.curriculum["push_magnitude"] = CurriculumTermCfg(
            func=microduck_mdp.push_curriculum,
            params={
                "event_name": "push_robot",
                "push_stages": [
                    {"step": 0,         "velocity_range": {"x": (0.0, 0.0),    "y": (0.0, 0.0)}},
                    {"step": 500 * 24,  "velocity_range": {"x": (-0.08, 0.08), "y": (-0.08, 0.08)}},
                    {"step": 1000 * 24, "velocity_range": {"x": VELOCITY_PUSH_RANGE, "y": VELOCITY_PUSH_RANGE}},
                ],
            },
        )

    # action_rate curriculum — velocity's exact ramp (-0.1 → -1.0 by iter 1500).
    # Gentler early stages than the old -0.4/-0.8/-1.0-by-500 ramp: the rise
    # skill gets discovered under light smoothing, then damping tightens.
    # (Old note, still relevant: a -1.2 end once blocked back-recovery; -1.0 is
    # the ceiling. With the ÷4 task scale this -1.0 now actually bites.)
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name":   "action_rate_l2",
            "weight_stages": [
                {"step": 0,          "weight": -0.1},
                {"step": 500 * 24,   "weight": -0.2},
                {"step": 750 * 24,   "weight": -0.4},
                {"step": 1000 * 24,  "weight": -0.6},
                {"step": 1250 * 24,  "weight": -0.8},
                {"step": 1500 * 24,  "weight": -1.0},
            ],
        },
    )

    # Smoothness-polish curricula — introduce the anti-violence terms only
    # AFTER the recovery skills exist. ground_state_mix finishes ramping the
    # hard poses at iter 2500; from 3000 on, prone resets keep exercising the
    # learned flips while these penalties fine-tune their execution (brake at
    # arrival, less jitter). Two runs proved the same weights active from
    # step 0 prevent the flips from ever being DISCOVERED (attempt-tax on
    # exploration). If recovery degrades after 3000, soften the last stage,
    # do NOT move the introduction earlier.
    cfg.curriculum["arrival_damping_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name":   "arrival_damping",
            "weight_stages": [
                {"step": 0,          "weight": 0.0},
                {"step": 3000 * 24,  "weight": -0.025},
                {"step": 4000 * 24,  "weight": -0.05},
            ],
        },
    )
    # head_pose_bias: same introduction timing as arrival_damping (see its
    # comment — timing, not magnitude, is what protects recovery discovery).
    # Dosage: standup runs head_pose_tracking at 0.75 vs velocity's 2.0 (task
    # weights ÷4 rebalance), so the bias lands at 1.5 vs velocity's 3.0. At
    # 1.5 a 15° standing droop costs 0.39/step, 5° costs 0.13/step. If the
    # standing head is still down after a run, raise the last stage — do NOT
    # move the introduction earlier.
    cfg.curriculum["head_pose_bias_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name":   "head_pose_bias",
            "weight_stages": [
                {"step": 0,          "weight": 0.0},
                {"step": 3000 * 24,  "weight": 0.5},
                {"step": 4000 * 24,  "weight": 1.5},
            ],
        },
    )
    cfg.curriculum["torque_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name":   "joint_torque_rate_l2",
            "weight_stages": [
                {"step": 0,          "weight": 0.0},
                {"step": 3000 * 24,  "weight": -1e-3},
            ],
        },
    )

    # ── Body-control curricula ────────────────────────────────────────────────
    # Everything below is body-control only — NOTE the early return; add any
    # unrelated cfg above this line.
    if not ENABLE_BODY_CONTROL:
        return cfg

    # Tracking weight ramps in at 2500 — exactly when ground_state_mix reaches
    # its final (hardest) mix, so the recovery-discovery phase trains without
    # any body-command pressure. Final weight 4.0: at full command the fixed-
    # stand terms oppose tracking by ~2/step AFTER the relax stages below, and
    # tracking's marginal gain is ~0.65/step per unit weight → 4.0 wins with
    # margin. (Without the relax stages the opposition is ~4.3/step and even
    # the old design's weight 5 loses — the phase-2 lesson.)
    cfg.curriculum["body_pose_tracking_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name":   "body_pose_tracking",
            "weight_stages": [
                {"step": 0,          "weight": 0.0},
                {"step": 2500 * 24,  "weight": 1.5},
                {"step": 3000 * 24,  "weight": 3.0},
                {"step": 4000 * 24,  "weight": 4.0},
            ],
        },
    )

    # Command range widening, synced to the weight ramp. x/y/yaw stay at their
    # alive ranges (untracked); only z/roll/pitch widen. z asymmetric — see the
    # BODY_CMD constants block.
    _alive_xy  = (-BODY_CMD_ALIVE_XY, BODY_CMD_ALIVE_XY)
    _alive_ang = (-BODY_CMD_ALIVE_ANGLE, BODY_CMD_ALIVE_ANGLE)
    cfg.curriculum["body_pose_range"] = CurriculumTermCfg(
        func=microduck_mdp.pose_command_range_curriculum,
        params={
            "command_name": "body_pose",
            "range_stages": [
                # ranges = (x, y, z, roll, pitch, yaw)
                {"step": 0, "ranges": (
                    _alive_xy, _alive_xy, (-0.005, 0.005),
                    _alive_ang, _alive_ang, _alive_ang,
                )},
                {"step": 2500 * 24, "ranges": (
                    _alive_xy, _alive_xy, (-0.010, 0.005),
                    (-math.radians(8), math.radians(8)),
                    (-math.radians(8), math.radians(8)),
                    _alive_ang,
                )},
                {"step": 3000 * 24, "ranges": (
                    _alive_xy, _alive_xy, (-0.018, 0.008),
                    (-math.radians(12), math.radians(12)),
                    (-math.radians(12), math.radians(12)),
                    _alive_ang,
                )},
                {"step": 4000 * 24, "ranges": (
                    _alive_xy, _alive_xy,
                    (-BODY_CMD_MAX_Z_DOWN, BODY_CMD_MAX_Z_UP),
                    (-BODY_CMD_MAX_ANGLE, BODY_CMD_MAX_ANGLE),
                    (-BODY_CMD_MAX_ANGLE, BODY_CMD_MAX_ANGLE),
                    _alive_ang,
                )},
            ],
        },
    )

    # Conflict relax — the standup phase-2 lesson applied to THIS reward set:
    # the sharp fixed-stand attractors directly out-bid commanded deviations
    # (at Δz=−2cm/15° tilt: height_stand_sharp −0.83, upright_sharp −0.79,
    # standing_composite −1.9 per step). Their bootstrap/polish job is done by
    # 3000; body_pose_tracking at cmd=0 (30% of resamples) takes over the
    # "sharp peak at nominal stand" role with even tighter stds. The broad
    # bootstrap layers (height_stand, upright_linear, height_stand_l1,
    # pose_stand_*) are left untouched — they're what recovery leans on, and
    # their opposition at full command is mild (~0.9/step total). Standing-
    # attractor mass is roughly conserved: 6.25 before → 2.2 + tracking 4.0.
    cfg.curriculum["height_stand_sharp_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name":   "height_stand_sharp",
            "weight_stages": [
                {"step": 0,          "weight": 1.0},
                {"step": 3000 * 24,  "weight": 0.5},
                {"step": 4000 * 24,  "weight": 0.2},
            ],
        },
    )
    cfg.curriculum["upright_sharp_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name":   "upright_sharp",
            "weight_stages": [
                {"step": 0,          "weight": 1.5},
                {"step": 3000 * 24,  "weight": 1.0},
                {"step": 4000 * 24,  "weight": 0.5},
            ],
        },
    )
    cfg.curriculum["standing_composite_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name":   "standing_composite",
            "weight_stages": [
                {"step": 0,          "weight": 3.75},
                {"step": 3000 * 24,  "weight": 2.5},
                {"step": 4000 * 24,  "weight": 1.5},
            ],
        },
    )

    return cfg


def make_microduck_v6_standup_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Create v6 stand-up training with progressively broader reset states."""
    cfg = make_microduck_standup_env_cfg(play=play, rough=rough)

    cfg.events["set_ground_state"] = EventTermCfg(
        func=microduck_mdp.set_random_v6_standup_state,
        mode="reset",
        params={
            "standing_prob": 0.35,
            "sitting_prob": 0.35,
            "prone_prob": 0.30,
            "face_down_prob": 0.65,
            "side_prob": 0.05,
            "so3_prob": 0.0,
            "joint_random_prob": 0.0,
            "joint_range_frac": 0.8,
            "prone_z_min": 0.06,
            "prone_z_max": 0.10,
            "joint_random_extra_z": 0.04,
            "so3_extra_z": 0.04,
            "sitting_z_min": 0.05,
            "sitting_z_max": 0.09,
            "standing_z_min": 0.11,
            "standing_z_max": 0.12,
            "sitting_joint_overrides": SITTING_JOINT_OVERRIDES,
            "sitting_joint_noise_std": 0.08,
            "standing_joint_noise_std": 0.05,
            "sitting_tilt_max": math.radians(5),
        },
    )

    cfg.curriculum["ground_state_mix"] = CurriculumTermCfg(
        func=microduck_mdp.event_param_curriculum,
        params={
            "event_name": "set_ground_state",
            "param_stages": [
                {
                    "step": 0,
                    "params": {
                        "standing_prob": 0.35,
                        "sitting_prob": 0.35,
                        "prone_prob": 0.30,
                        "face_down_prob": 0.65,
                        "side_prob": 0.05,
                        "so3_prob": 0.0,
                        "joint_random_prob": 0.0,
                        "sitting_joint_noise_std": 0.08,
                        "standing_joint_noise_std": 0.05,
                        "sitting_tilt_max": math.radians(5),
                    },
                },
                {
                    "step": 600 * 24,
                    "params": {
                        "standing_prob": 0.25,
                        "sitting_prob": 0.30,
                        "prone_prob": 0.45,
                        "face_down_prob": 0.55,
                        "side_prob": 0.10,
                        "so3_prob": 0.05,
                        "joint_random_prob": 0.20,
                        "sitting_joint_noise_std": 0.12,
                        "standing_joint_noise_std": 0.08,
                        "sitting_tilt_max": math.radians(10),
                    },
                },
                {
                    "step": 1500 * 24,
                    "params": {
                        "standing_prob": 0.20,
                        "sitting_prob": 0.25,
                        "prone_prob": 0.55,
                        "face_down_prob": 0.50,
                        "side_prob": 0.20,
                        "so3_prob": 0.15,
                        "joint_random_prob": 0.45,
                        "sitting_joint_noise_std": 0.16,
                        "standing_joint_noise_std": 0.12,
                        "sitting_tilt_max": math.radians(12),
                    },
                },
                {
                    "step": 3000 * 24,
                    "params": {
                        "standing_prob": 0.15,
                        "sitting_prob": 0.20,
                        "prone_prob": 0.65,
                        "face_down_prob": 0.45,
                        "side_prob": 0.30,
                        "so3_prob": 0.30,
                        "joint_random_prob": 0.70,
                        "sitting_joint_noise_std": 0.20,
                        "standing_joint_noise_std": 0.15,
                        "sitting_tilt_max": math.radians(15),
                    },
                },
            ],
        },
    )
    return cfg


def make_microduck_v61_standup_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    """v6.1 — v6 基础上强制"标准站姿"：头颈不许下垂 + 站稳 5s 加成。

    动机（v6/23750 仿真回放实测）：v6 的 HOME 参考头本是抬起的，但头颈被排除
    在所有固定姿势奖励之外，head_pose_tracking 容差 29° 过松，策略学会了
    "头下垂当配重 + 弯腿省功"的省电站姿。本版本不改 HOME（质心已居中），
    只加强执行：

      1. pose_stand_neck —— 头颈 4 关节对 HOME 的 Gaussian（std 6°），
         3000 轮后由课程引入（保护恢复技能发现期，arrival_damping 节奏）。
      2. standing_hold —— 全门控（高度/倾斜/静止/腿+颈姿势）通过时计数，
         连续站稳每秒线性加奖、5s 封顶、掉门清零。正向奖励，全程可用。
      3. head_pose_tracking 启用窄容差分量（fine_std=0.1, fine_weight=0.5，
         函数原生支持，v6 配置未开）——小下垂从免费变昂贵。
      4. head_pose_bias 末段 1.5 → 2.5。
      5. standing_composite 的关节覆盖扩到全身（腿+颈）。
    """
    cfg = make_microduck_v6_standup_env_cfg(play=play, rough=rough)

    # (1) 头颈对 HOME 的 Gaussian。权重 0 起步，3000 轮后拉入。
    cfg.rewards["pose_stand_neck"] = RewardTermCfg(
        func=microduck_mdp.pose_target_match,
        weight=0.0,  # 由 pose_stand_neck_weight 课程引入
        params={"std": 0.1, "joint_indices": _NECK_JOINTS, "target_overrides": None},
    )
    # (2) 站稳 5s 线性加成。
    cfg.rewards["standing_hold"] = RewardTermCfg(
        func=microduck_mdp.standing_hold_bonus,
        weight=2.0,
        params={
            "hold_s": 5.0,
            "height_low": 0.10,
            "height_high": 0.115,
            "tilt_full_deg": 10.0,
            "tilt_zero_deg": 25.0,
            "pose_std": 0.15,
            "joint_indices": _LEG_JOINTS + _NECK_JOINTS,
            "lin_vel_max": 0.1,
            "ang_vel_max": 0.3,
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )
    # (3) 头部跟踪窄容差分量。
    cfg.rewards["head_pose_tracking"].params["fine_std"] = 0.1
    cfg.rewards["head_pose_tracking"].params["fine_weight"] = 0.5
    # (5) 综合站姿分扩到全身（含头颈）。
    cfg.rewards["standing_composite"].params["joint_indices"] = (
        _LEG_JOINTS + _NECK_JOINTS
    )
    # (4) head_pose_bias 末段加强。
    cfg.curriculum["head_pose_bias_weight"].params["weight_stages"] = [
        {"step": 0, "weight": 0.0},
        {"step": 3000 * 24, "weight": 0.5},
        {"step": 4000 * 24, "weight": 2.5},
    ]
    # (1) 的引入时机：与 arrival_damping/head_pose_bias 同节奏。
    cfg.curriculum["pose_stand_neck_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "pose_stand_neck",
            "weight_stages": [
                {"step": 0, "weight": 0.0},
                {"step": 3000 * 24, "weight": 1.0},
                {"step": 4000 * 24, "weight": 2.0},
            ],
        },
    )
    return cfg


def make_microduck_v62_standup_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    """v6.2: deadline-based recovery followed by a strict five-second hold."""
    cfg = make_microduck_v61_standup_env_cfg(play=play, rough=rough)
    cfg.episode_length_s = V62_EPISODE_LENGTH_S
    required_s = V62_PREPARE_S + V62_RECOVERY_DEADLINE_S + V62_HOLD_S
    if cfg.episode_length_s < required_s:
        raise ValueError(
            f"v6.2 episode needs at least {required_s:.1f}s for prepare/recovery/hold"
        )
    cfg.commands["twist"].resampling_time_range = (
        V62_EPISODE_LENGTH_S,
        2.0 * V62_EPISODE_LENGTH_S,
    )

    # This policy has one deployment goal: recover to the nominal idle pose.
    # Wide head/body command curricula conflict with that goal and with the
    # fixed HOME-pose acceptance test, so v6.2 trains exact zero commands.
    head_command = cfg.commands["head_pose"]
    head_command.ranges = ((0.0, 0.0),) * 4
    head_command.zero_command_prob = 1.0
    body_command = cfg.commands.get("body_pose")
    if body_command is not None:
        body_command.ranges = ((0.0, 0.0),) * 6
        body_command.zero_command_prob = 1.0
    cfg.curriculum.pop("head_pose_range", None)
    cfg.curriculum.pop("body_pose_range", None)

    # The reset event tells the state machine whether this episode should wait
    # for a kick (standing reset) or recover immediately (sit/prone reset).
    cfg.events["set_ground_state"].params["track_v62_episode_type"] = True
    cfg.events.pop("push_robot", None)
    cfg.curriculum.pop("push_magnitude", None)
    push_range = (
        V62_PUSH_MAGNITUDE_STAGES[-1]["magnitude_range"]
        if play
        else V62_PUSH_MAGNITUDE_STAGES[0]["magnitude_range"]
    )
    cfg.events["v62_push_once"] = EventTermCfg(
        func=microduck_mdp.apply_v62_push_once,
        mode="interval",
        interval_range_s=(V62_PREPARE_S, V62_PREPARE_S),
        params={
            "magnitude_range": push_range,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    if not play:
        cfg.curriculum["v62_push_magnitude"] = CurriculumTermCfg(
            func=microduck_mdp.v62_push_magnitude_curriculum,
            params={
                "event_name": "v62_push_once",
                "magnitude_stages": V62_PUSH_MAGNITUDE_STAGES,
            },
        )

    # A dedicated head-ground sensor makes "head clear" a hard success gate.
    # HEAD_BODY_NAMES also contains the historical, misnamed hip bearing_roll;
    # exclude it here so hip contact cannot be mistaken for head contact.
    v62_head_bodies = tuple(name for name in HEAD_BODY_NAMES if name != "bearing_roll")
    head_ground_cfg = ContactSensorCfg(
        name="head_ground_contact",
        primary=ContactMatch(
            mode="body",
            pattern=rf"^({'|'.join(v62_head_bodies)})$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )
    cfg.scene.sensors = tuple(cfg.scene.sensors) + (head_ground_cfg,)

    state_params = {
        "recovery_deadline_s": V62_RECOVERY_DEADLINE_S,
        "recovery_confirm_s": V62_RECOVERY_CONFIRM_S,
        "hold_s": V62_HOLD_S,
        "recovery_success_bonus": V62_RECOVERY_SUCCESS_BONUS,
        "recovery_early_bonus": V62_RECOVERY_EARLY_BONUS,
        "recovery_timeout_penalty": V62_RECOVERY_TIMEOUT_PENALTY,
        "hold_success_bonus": V62_HOLD_SUCCESS_BONUS,
        "height_min": 0.10,
        "tilt_max_deg": 15.0,
        "neck_error_max_deg": 30.0,
        "lin_vel_max": 0.08,
        "ang_vel_max": 0.20,
        "feet_sensor_name": "feet_ground_contact",
        "head_sensor_name": "head_ground_contact",
        "neck_joint_indices": _NECK_JOINTS,
        "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
    }
    cfg.rewards["v62_recovery_deadline"] = RewardTermCfg(
        func=microduck_mdp.v62_recovery_deadline_reward,
        weight=1.0,
        params=deepcopy(state_params),
    )
    cfg.terminations["v62_recovery_timeout"] = TerminationTermCfg(
        func=microduck_mdp.v62_recovery_timeout,
        time_out=False,
        params=deepcopy(state_params),
    )
    cfg.terminations["v62_hold_complete"] = TerminationTermCfg(
        func=microduck_mdp.v62_hold_complete,
        time_out=False,
        params=deepcopy(state_params),
    )
    cfg.rewards["head_contact_near_stand"] = RewardTermCfg(
        func=microduck_mdp.head_ground_contact_near_standing,
        weight=-2.0,
        params={
            "sensor_name": "head_ground_contact",
            "height_low": 0.08,
            "height_high": 0.10,
            "tilt_full_deg": 20.0,
            "tilt_zero_deg": 45.0,
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )

    # Tight final-pose rewards remain gated/late so they refine a discovered
    # recovery instead of making exploratory floor contact too expensive.
    cfg.rewards["pose_stand_neck"].params["std"] = 0.07
    cfg.rewards["head_pose_tracking"].params["fine_std"] = 0.07
    cfg.rewards["standing_composite"].params["pose_std"] = 0.25
    cfg.rewards["standing_composite"].params["upright_std"] = 0.25
    cfg.rewards["standing_hold"].params.update(
        {
            "hold_s": V62_HOLD_S,
            "height_low": 0.10,
            "height_high": 0.120,
            "tilt_full_deg": 8.0,
            "tilt_zero_deg": 15.0,
            "pose_std": 0.10,
            "lin_vel_max": 0.08,
            "ang_vel_max": 0.20,
        }
    )
    cfg.curriculum["pose_stand_neck_weight"].params["weight_stages"][-1]["weight"] = 3.0
    cfg.curriculum["head_pose_bias_weight"].params["weight_stages"][-1]["weight"] = 3.0
    cfg.curriculum["action_rate_weight"].params["weight_stages"] = [
        {"step": 0, "weight": -0.1},
        {"step": 500 * 24, "weight": -0.2},
        {"step": 1000 * 24, "weight": -0.4},
        {"step": 1500 * 24, "weight": -0.6},
    ]
    return cfg


def make_microduck_v63_standup_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    """v6.3: nonlinear fast recovery, linear hold, and signed near-stand pose.

    The 1 s prepare + 5 s recovery + 5 s hold budget is unchanged: v6.2 W&B
    showed recovery-deadline terminations, not 12 s episode truncation, and a
    10 s replay did not improve the final policy's 6/17 acceptance result.
    """
    cfg = make_microduck_v62_standup_env_cfg(play=play, rough=rough)

    # Remove absolute standing-state rewards that v6.2 could farm from a stable
    # head tripod. Ground recovery keeps only potential-based progress: holding
    # any bad pose pays zero, while rising/rotating toward upright pays progress.
    for name in [
        "pose_stand_legs", "pose_stand_l1", "pose_stand_neck",
        "height_stand", "height_stand_sharp", "height_stand_l1",
        "upright_linear", "upright_sharp", "standing_composite",
        "body_pose_tracking", "head_pose_tracking", "head_pose_bias",
        "standing_hold", "head_contact_near_stand", "com_upward_velocity",
        "v62_recovery_deadline",
    ]:
        cfg.rewards.pop(name, None)
    for name in [
        "height_stand_sharp_weight", "upright_sharp_weight",
        "standing_composite_weight", "body_pose_tracking_weight",
        "pose_stand_neck_weight", "head_pose_bias_weight",
    ]:
        cfg.curriculum.pop(name, None)
    for name in ["v62_recovery_timeout", "v62_hold_complete"]:
        cfg.terminations.pop(name, None)

    cfg.rewards["upright_progress"] = RewardTermCfg(
        func=microduck_mdp.upright_progress,
        weight=5.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",))},
    )
    cfg.rewards["height_progress"] = RewardTermCfg(
        func=microduck_mdp.height_progress,
        weight=30.0,
        params={
            "ceiling": 0.115,
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )
    pose_params = {
        "feet_sensor_name": "feet_ground_contact",
        "head_sensor_name": "head_ground_contact",
        "leg_joint_indices": _LEG_JOINTS,
        "neck_joint_indices": _NECK_JOINTS,
        "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
    }
    cfg.rewards["v63_signed_pose"] = RewardTermCfg(
        func=microduck_mdp.v63_signed_pose_reward,
        weight=1.0,
        params=deepcopy(pose_params),
    )
    state_params = {
        **pose_params,
        "recovery_deadline_s": V62_RECOVERY_DEADLINE_S,
        "recovery_confirm_s": V62_RECOVERY_CONFIRM_S,
        "hold_s": V62_HOLD_S,
        "session_deadline_s": V62_EPISODE_LENGTH_S,
        "height_min": 0.10,
        "tilt_max_deg": 15.0,
        "neck_error_max_deg": 30.0,
        "lin_vel_max": 0.08,
        "ang_vel_max": 0.20,
    }
    cfg.rewards["v63_recovery"] = RewardTermCfg(
        func=microduck_mdp.v63_recovery_reward,
        weight=1.0,
        params=deepcopy(state_params),
    )
    cfg.terminations["v63_recovery_timeout"] = TerminationTermCfg(
        func=microduck_mdp.v63_recovery_timeout,
        time_out=False,
        params=deepcopy(state_params),
    )
    cfg.terminations["v63_hold_complete"] = TerminationTermCfg(
        func=microduck_mdp.v63_hold_complete,
        time_out=False,
        params=deepcopy(state_params),
    )
    cfg.terminations["v63_session_timeout"] = TerminationTermCfg(
        func=microduck_mdp.v63_session_timeout,
        time_out=False,
        params=deepcopy(state_params),
    )
    return cfg


def make_microduck_v631_standup_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    """v6.3.1: cover the observed low tripod and preserve potential reward mass."""
    cfg = make_microduck_v63_standup_env_cfg(play=play, rough=rough)
    cfg.rewards["upright_progress"].func = microduck_mdp.v63_upright_progress_reward
    cfg.rewards["height_progress"].func = microduck_mdp.v63_height_progress_reward

    # v6.3 short-run replay produced z≈0.068 m / tilt≈43° head tripods,
    # which bypassed the old 0.08 m gate in all 17 cases. The tilt ceiling
    # still excludes roughly 90° prone recovery contact from this penalty.
    for name in ["v63_signed_pose", "v63_recovery"]:
        cfg.rewards[name].params.update(
            {"tripod_height_min": 0.055, "tripod_tilt_max_deg": 60.0}
        )
    for name in ["v63_recovery_timeout", "v63_hold_complete", "v63_session_timeout"]:
        cfg.terminations[name].params.update(
            {"tripod_height_min": 0.055, "tripod_tilt_max_deg": 60.0}
        )
    return cfg


def make_microduck_v64_standup_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    """v6.4: v4-stand warm-start recovery with standing-preserving curricula."""
    cfg = make_microduck_v631_standup_env_cfg(play=play, rough=rough)
    cfg.events["set_ground_state"].params.update(
        deepcopy(V64_GROUND_STATE_STAGES[0]["params"])
    )
    cfg.curriculum["ground_state_mix"].params["param_stages"] = deepcopy(
        V64_GROUND_STATE_STAGES
    )
    return cfg


def make_microduck_v65_standup_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    """v6.5: arbitrary grounded SO(3) and joint-limit recovery curriculum."""
    cfg = make_microduck_v64_standup_env_cfg(play=play, rough=rough)
    cfg.events["set_ground_state"].params.update(
        deepcopy(V65_GROUND_STATE_STAGES[0]["params"])
    )
    cfg.curriculum["ground_state_mix"].params["param_stages"] = deepcopy(
        V65_GROUND_STATE_STAGES
    )
    return cfg


def make_microduck_v66_standup_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    """v6.6: near-fall reverse curriculum with rehearsal of every old angle."""
    cfg = make_microduck_v65_standup_env_cfg(play=play, rough=rough)
    cfg.events["set_ground_state"].params.update(
        deepcopy(V66_GROUND_STATE_STAGES[0]["params"])
    )
    cfg.curriculum["ground_state_mix"].params["param_stages"] = deepcopy(
        V66_GROUND_STATE_STAGES
    )
    return cfg


def make_microduck_v67_standup_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    """v6.7: hold the 5–15° stage until measured acceptance allows promotion."""
    cfg = make_microduck_v66_standup_env_cfg(play=play, rough=rough)
    cfg.curriculum["ground_state_mix"].params["param_stages"] = deepcopy(
        V66_GROUND_STATE_STAGES[:1]
    )
    return cfg


# Scheme C v3 (all-direction native standup): fixes both standup-native-v1's tripod
# local optima AND standup-alldir-v2's iter 0-478 entropy-farming / bootstrap failure:
#   1. Iter 0-500: strong 80% standing+sitting bootstrap + standard entropy_coef=0.01
#      + head-clear gated pose_stand_legs (1.5 when upright, 0 when head touches floor).
#   2. Iter 500+: introduce all 4 ground directions (face_down, left/right side, face_up)
#      while action_rate_l2 is still light (-0.05) and body_ang_vel is halved (-0.025).
#   3. Disable body_pose_tracking distraction; keep head_tripod_contact (-3.5),
#      head_near_standing_contact (-2.0), upright_progress (+2.0), level_head_standing (+1.0),
#      pushes up to ±0.80 m/s, and bilateral symmetry mirror loss (0.5).
ALLDIR_GROUND_STATE_STAGES = [
    {
        "step": 0,
        "params": {
            "standing_prob": 0.45, "sitting_prob": 0.35, "prone_prob": 0.20,
            "face_down_prob": 1.00, "side_prob": 0.00,
            "so3_prob": 0.0, "joint_random_prob": 0.0, "joint_range_frac": 0.50,
            "sitting_joint_noise_std": 0.08, "standing_joint_noise_std": 0.04,
            "sitting_tilt_max": math.radians(5),
        },
    },
    {
        "step": 500 * 24,
        "params": {
            "standing_prob": 0.25, "sitting_prob": 0.15, "prone_prob": 0.60,
            "face_down_prob": 0.40, "side_prob": 0.35,
            "so3_prob": 0.0, "joint_random_prob": 0.0, "joint_range_frac": 0.60,
            "sitting_joint_noise_std": 0.10, "standing_joint_noise_std": 0.05,
            "sitting_tilt_max": math.radians(6),
        },
    },
    {
        "step": 1500 * 24,
        "params": {
            "standing_prob": 0.20, "sitting_prob": 0.10, "prone_prob": 0.70,
            "face_down_prob": 0.35, "side_prob": 0.35,
            "so3_prob": 0.25, "joint_random_prob": 0.25, "joint_range_frac": 0.75,
            "sitting_joint_noise_std": 0.12, "standing_joint_noise_std": 0.07,
            "sitting_tilt_max": math.radians(8),
        },
    },
    {
        "step": 3000 * 24,
        "params": {
            "standing_prob": 0.15, "sitting_prob": 0.10, "prone_prob": 0.75,
            "face_down_prob": 0.34, "side_prob": 0.33,
            "so3_prob": 0.55, "joint_random_prob": 0.50, "joint_range_frac": 0.90,
            "sitting_joint_noise_std": 0.14, "standing_joint_noise_std": 0.10,
            "sitting_tilt_max": math.radians(10),
        },
    },
]


def make_microduck_standup_alldir_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Scheme C v3: single-network all-direction stand-up with solid standing bootstrap."""
    cfg = make_microduck_standup_env_cfg(play=play, rough=rough)
    cfg.episode_length_s = 8.0

    # 1. Remove body-pose & wide head-pose distractions; preserve 61D obs contract with
    #    tiny alive noise + explicit exact-zero sampling for deployment idle parity.
    cfg.rewards.pop("body_pose_tracking", None)
    for cur_name in (
        "body_pose_tracking_weight",
        "body_pose_range",
        "height_stand_sharp_weight",
        "upright_sharp_weight",
        "standing_composite_weight",
        "head_pose_range",
    ):
        cfg.curriculum.pop(cur_name, None)

    cfg.commands["head_pose"] = microduck_mdp.UniformPoseCommandCfg(
        resampling_time_range=HEAD_POSE_CMD_RESAMPLE_S,
        zero_command_prob=0.50,
        ranges=(
            (-0.05, 0.05),
            (-0.05, 0.05),
            (-0.07, 0.07),
            (-0.015, 0.015),
        ),
    )
    if "body_pose" in cfg.commands:
        cfg.commands["body_pose"].zero_command_prob = 0.50

    # 2. Add head_ground_contact sensor + tripod-breaker & level-standing rewards.
    head_bodies = ("neck", "neck_pitch", "yaw_roll_motion", "jaw_soft")
    head_ground_cfg = ContactSensorCfg(
        name="head_ground_contact",
        primary=ContactMatch(
            mode="body",
            pattern=rf"^({'|'.join(head_bodies)})$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )
    existing_sensors = {s.name for s in cfg.scene.sensors}
    if "head_ground_contact" not in existing_sensors:
        cfg.scene.sensors = tuple(cfg.scene.sensors) + (head_ground_cfg,)

    # Gate leg-pose reward to head-off-floor frames: keeps fast standing bootstrap
    # (1.5 when upright/sitting) while paying 0.0 in 30°/63° head-feet tripods.
    cfg.rewards["pose_stand_legs"] = RewardTermCfg(
        func=microduck_mdp.pose_target_match_head_clear,
        weight=1.5,
        params={
            "head_sensor_name": "head_ground_contact",
            "std": 0.5,
            "joint_indices": _LEG_JOINTS,
            "target_overrides": None,
        },
    )
    cfg.rewards["head_tripod_contact"] = RewardTermCfg(
        func=microduck_mdp.head_tripod_contact_cost,
        weight=-3.5,
        params={
            "head_sensor_name": "head_ground_contact",
            "feet_sensor_name": "feet_ground_contact",
            "max_tilt_deg": 75.0,
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )
    cfg.rewards["head_near_standing_contact"] = RewardTermCfg(
        func=microduck_mdp.head_ground_contact_near_standing,
        weight=-2.0,
        params={
            "sensor_name": "head_ground_contact",
            "height_low": 0.08,
            "height_high": 0.10,
            "tilt_full_deg": 20.0,
            "tilt_zero_deg": 45.0,
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )
    cfg.rewards["upright_progress"] = RewardTermCfg(
        func=microduck_mdp.upright_progress,
        weight=2.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",))},
    )
    cfg.rewards["level_head_standing"] = RewardTermCfg(
        func=microduck_mdp.level_head_standing_reward,
        weight=1.0,
        params={},
    )

    # 3. Unblock flip discovery: halve body_ang_vel, soften & delay action_rate_l2 ramp.
    cfg.rewards["body_ang_vel"].weight = -0.025
    cfg.rewards["action_rate_l2"].weight = -0.05
    cfg.curriculum["action_rate_weight"].params["weight_stages"] = [
        {"step": 0,         "weight": -0.05},
        {"step": 1500 * 24, "weight": -0.15},
        {"step": 2500 * 24, "weight": -0.35},
        {"step": 3500 * 24, "weight": -0.60},
    ]
    cfg.curriculum["head_pose_bias_weight"].params["weight_stages"] = [
        {"step": 0,         "weight": 0.0},
        {"step": 2000 * 24, "weight": 0.5},
        {"step": 3500 * 24, "weight": 1.5},
    ]

    # 4. All-direction ground reset curriculum (all 4 directions from step 0) + stronger pushes.
    stage0 = deepcopy(ALLDIR_GROUND_STATE_STAGES[0]["params"])
    cfg.events["set_ground_state"] = EventTermCfg(
        func=microduck_mdp.set_random_v6_standup_state,
        mode="reset",
        params={
            **stage0,
            "prone_z_min": 0.05,
            "prone_z_max": 0.09,
            "joint_random_extra_z": 0.03,
            "so3_extra_z": 0.03,
            "sitting_z_min": 0.05,
            "sitting_z_max": 0.08,
            "standing_z_min": 0.11,
            "standing_z_max": 0.12,
            "sitting_joint_overrides": SITTING_JOINT_OVERRIDES,
        },
    )
    cfg.curriculum["ground_state_mix"].params["param_stages"] = deepcopy(
        ALLDIR_GROUND_STATE_STAGES
    )
    if "push_magnitude" in cfg.curriculum:
        cfg.curriculum["push_magnitude"].params["push_stages"] = [
            {"step": 0,         "velocity_range": {"x": (0.0, 0.0),    "y": (0.0, 0.0)}},
            {"step": 1000 * 24, "velocity_range": {"x": (-0.25, 0.25), "y": (-0.25, 0.25)}},
            {"step": 2000 * 24, "velocity_range": {"x": (-0.50, 0.50), "y": (-0.50, 0.50)}},
            {"step": 3000 * 24, "velocity_range": {"x": (-0.80, 0.80), "y": (-0.80, 0.80)}},
        ]

    return cfg


# ── RL runner config ──────────────────────────────────────────────────────────

MicroduckStandUpRlCfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,  # matches velocity; normalizer MUST be baked into ONNX by export.py
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
        },
    ),
    critic=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
    ),
    algorithm=PpoWithSymmetryCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=SYMMETRY_CFG if ENABLE_SYMMETRY else None,
    ),
    wandb_project="mjlab_microduck",
    experiment_name="microduck_stand",
    run_name="microduck_stand",
    save_interval=250,
    num_steps_per_env=24,
    max_iterations=15_000,
)

MicroduckV6StandUpRlCfg = deepcopy(MicroduckStandUpRlCfg)
MicroduckV6StandUpRlCfg.experiment_name = "v6-StandUp"
MicroduckV6StandUpRlCfg.run_name = "v6-StandUp"

MicroduckV61StandUpRlCfg = deepcopy(MicroduckV6StandUpRlCfg)
MicroduckV61StandUpRlCfg.experiment_name = "v6.1-StandUp"
MicroduckV61StandUpRlCfg.run_name = "v6.1-StandUp"

MicroduckV62StandUpRlCfg = deepcopy(MicroduckV61StandUpRlCfg)
MicroduckV62StandUpRlCfg.experiment_name = "v6.2-StandUp"
MicroduckV62StandUpRlCfg.run_name = "v6.2-StandUp"

MicroduckV63StandUpRlCfg = deepcopy(MicroduckV62StandUpRlCfg)
MicroduckV63StandUpRlCfg.experiment_name = "v6.3-StandUp"
MicroduckV63StandUpRlCfg.run_name = "v6.3-StandUp"

MicroduckV631StandUpRlCfg = deepcopy(MicroduckV63StandUpRlCfg)
MicroduckV631StandUpRlCfg.experiment_name = "v6.3.1-StandUp"
MicroduckV631StandUpRlCfg.run_name = "v6.3.1-StandUp"

MicroduckV64StandUpRlCfg = deepcopy(MicroduckV631StandUpRlCfg)
MicroduckV64StandUpRlCfg.experiment_name = "v6.4-StandUp"
MicroduckV64StandUpRlCfg.run_name = "v6.4-StandUp"

MicroduckV65StandUpRlCfg = deepcopy(MicroduckV64StandUpRlCfg)
MicroduckV65StandUpRlCfg.experiment_name = "v6.5-StandUp"
MicroduckV65StandUpRlCfg.run_name = "v6.5-StandUp"

MicroduckV66StandUpRlCfg = deepcopy(MicroduckV65StandUpRlCfg)
MicroduckV66StandUpRlCfg.experiment_name = "v6.6-StandUp"
MicroduckV66StandUpRlCfg.run_name = "v6.6-StandUp"

MicroduckV67StandUpRlCfg = deepcopy(MicroduckV66StandUpRlCfg)
MicroduckV67StandUpRlCfg.experiment_name = "v6.7-StandUp"
MicroduckV67StandUpRlCfg.run_name = "v6.7-StandUp"

MicroduckStandUpAllDirRlCfg = deepcopy(MicroduckStandUpRlCfg)
MicroduckStandUpAllDirRlCfg.experiment_name = "microduck_stand_alldir"
MicroduckStandUpAllDirRlCfg.run_name = "microduck_stand_alldir"
MicroduckStandUpAllDirRlCfg.algorithm.entropy_coef = 0.01
MicroduckStandUpAllDirRlCfg.algorithm.symmetry_cfg = deepcopy(SYMMETRY_CFG)
MicroduckStandUpAllDirRlCfg.max_iterations = 5_000
