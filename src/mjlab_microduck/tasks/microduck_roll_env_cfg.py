"""Microduck v6.8 — face-up to strict standing with standing rehearsal."""

from copy import deepcopy
from dataclasses import asdict
import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.ground_imitation import GroundImitationCfg
from mjlab_microduck.tasks.microduck_standup_env_cfg import (
    V66_GROUND_STATE_STAGES,
    MicroduckV67StandUpRlCfg,
    make_microduck_v67_standup_env_cfg,
)


def make_microduck_v68_roll_env_cfg(play: bool = False, rough: bool = False) -> ManagerBasedRlEnvCfg:
    """Train only face-up starts and standing rehearsal, not face-down or side starts."""
    cfg = make_microduck_v67_standup_env_cfg(play=play, rough=rough)
    stage = deepcopy(V66_GROUND_STATE_STAGES[:1])
    stage[0]["params"].update(
        {
            "standing_prob": 0.50,
            "sitting_prob": 0.0,
            "prone_prob": 0.50,
            "face_down_prob": 0.0,
            "side_prob": 0.0,
        }
    )
    cfg.events["set_ground_state"].params.update(deepcopy(stage[0]["params"]))
    cfg.curriculum["ground_state_mix"].params["param_stages"] = stage
    return cfg


MicroduckV68RollRlCfg = deepcopy(MicroduckV67StandUpRlCfg)
MicroduckV68RollRlCfg.experiment_name = "v6.8-FaceUpStand"
MicroduckV68RollRlCfg.run_name = "v6.8-FaceUpStand"
MicroduckV68RollRlCfg.max_iterations = 250


def make_microduck_v69_roll_env_cfg(play: bool = False, rough: bool = False) -> ManagerBasedRlEnvCfg:
    """v6.9: hold the face-up 3–5° gate until recovery and action checks pass."""
    cfg = make_microduck_v68_roll_env_cfg(play=play, rough=rough)
    cfg.events["set_ground_state"].params.update({"tilt_min_deg": 3.0, "tilt_max_deg": 5.0})
    cfg.curriculum["ground_state_mix"].params["param_stages"][0]["params"].update(
        {"tilt_min_deg": 3.0, "tilt_max_deg": 5.0}
    )
    return cfg


MicroduckV69RollRlCfg = deepcopy(MicroduckV68RollRlCfg)
MicroduckV69RollRlCfg.experiment_name = "v6.9-FaceUpStand"
MicroduckV69RollRlCfg.run_name = "v6.9-FaceUpStand"
MicroduckV69RollRlCfg.max_iterations = 250


def make_microduck_v610_roll_env_cfg(play: bool = False, rough: bool = False) -> ManagerBasedRlEnvCfg:
    """v6.10: a short 5–15° increment from the verified v6.9 early base."""
    cfg = make_microduck_v69_roll_env_cfg(play=play, rough=rough)
    cfg.events["set_ground_state"].params.update({"tilt_min_deg": 5.0, "tilt_max_deg": 15.0})
    cfg.curriculum["ground_state_mix"].params["param_stages"][0]["params"].update(
        {"tilt_min_deg": 5.0, "tilt_max_deg": 15.0}
    )
    return cfg


MicroduckV610RollRlCfg = deepcopy(MicroduckV69RollRlCfg)
MicroduckV610RollRlCfg.experiment_name = "v6.10-FaceUpStand"
MicroduckV610RollRlCfg.run_name = "v6.10-FaceUpStand"
MicroduckV610RollRlCfg.max_iterations = 50
MicroduckV610RollRlCfg.save_interval = 50


def apply_faceup_frontier_resets(cfg: ManagerBasedRlEnvCfg) -> None:
    """Change only the v6.10 starting poses when comparing the original v6 actor."""
    # The other 50% remain standing/push episodes. Among tilted starts,
    # 3/8 rehearse three directions, 1/8 rehearse 20–21°, and 1/2 train 21–22.5°.
    bands = (
        dict(weight=3/8, tilt_min_deg=3.0, tilt_max_deg=15.0, face_down_prob=0.5, side_prob=1/3),
        dict(weight=1/8, tilt_min_deg=20.0, tilt_max_deg=21.0, face_down_prob=0.0, side_prob=0.0),
        dict(weight=1/2, tilt_min_deg=21.0, tilt_max_deg=22.5, face_down_prob=0.0, side_prob=0.0),
    )
    cfg.events["set_ground_state"].params["prone_orientation_bands"] = bands
    cfg.curriculum["ground_state_mix"].params["param_stages"][0]["params"]["prone_orientation_bands"] = deepcopy(bands)


def make_microduck_v611_roll_env_cfg(play: bool = False, rough: bool = False) -> ManagerBasedRlEnvCfg:
    """Score confirmed recovery around 3 s and the episode's longest valid stand."""
    cfg = make_microduck_v610_roll_env_cfg(play=play, rough=rough)
    apply_faceup_frontier_resets(cfg)
    cfg.rewards["height_progress"].params["quadratic_height"] = True
    cfg.rewards["v63_signed_pose"].params["quadratic_positive"] = True

    params = cfg.rewards.pop("v63_recovery").params
    params["timing_target_s"] = 3.0
    for name, func in (
        ("recovery_time", mdp.recovery_time_score),
        ("standing_duration", mdp.standing_duration_score),
        ("recovery_timeout_cost", mdp.recovery_timeout_score),
    ):
        cfg.rewards[name] = RewardTermCfg(func=func, weight=1.0, params=deepcopy(params))
    # Terminations run first. Every consumer of the once-per-step state machine
    # must use the same timing rule, including when evaluating in play mode.
    for name in ("v63_recovery_timeout", "v63_hold_complete", "v63_session_timeout"):
        cfg.terminations[name].params = deepcopy(params)
    return cfg


MicroduckV611RollRlCfg = deepcopy(MicroduckV610RollRlCfg)
MicroduckV611RollRlCfg.experiment_name = "v6.11-FaceUpStand"
MicroduckV611RollRlCfg.run_name = "v6.11-FaceUpStand"
MicroduckV611RollRlCfg.algorithm.learning_rate = 1e-5
MicroduckV611RollRlCfg.algorithm.schedule = "fixed"


def make_microduck_v612_roll_env_cfg(play: bool = False, rough: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_v611_roll_env_cfg(play=play, rough=rough)
    cfg.curriculum.pop("ground_state_mix")
    cfg.curriculum.pop("v62_push_magnitude", None)
    cfg.events.pop("v62_push_once", None)
    term = cfg.events["set_ground_state"]
    term.func = mdp.reset_settled_faceup
    term.params = {"bank_path": os.environ.get("MICRODUCK_GROUND_DEMOS")}
    return cfg


MicroduckV612RollRlCfg = deepcopy(MicroduckV611RollRlCfg)
MicroduckV612RollRlCfg.experiment_name = "v6.12-GroundedFaceUp"
MicroduckV612RollRlCfg.run_name = "v6.12-GroundedFaceUp"
MicroduckV612RollRlCfg.actor.class_name = "mjlab_microduck.tasks.ground_imitation.GroundedActor"
_ground_ppo = asdict(MicroduckV611RollRlCfg.algorithm)
_ground_ppo.pop("class_name")
_ground_ppo["num_mini_batches"] = 16
MicroduckV612RollRlCfg.algorithm = GroundImitationCfg(**_ground_ppo, demonstration_file=os.environ.get("MICRODUCK_GROUND_DEMOS"))
MicroduckV612RollRlCfg.num_steps_per_env = 600
MicroduckV612RollRlCfg.max_iterations = 64
MicroduckV612RollRlCfg.save_interval = 1


def make_microduck_v613_roll_env_cfg(play: bool = False, rough: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_v612_roll_env_cfg(play=play, rough=rough)
    cfg.rewards["level_standing_head"] = RewardTermCfg(func=mdp.level_head_standing_reward, weight=2.0)
    return cfg


MicroduckV613RollRlCfg = deepcopy(MicroduckV612RollRlCfg)
MicroduckV613RollRlCfg.experiment_name = MicroduckV613RollRlCfg.run_name = "v6.13-LevelFaceUp"
MicroduckV613RollRlCfg.actor.class_name = "mjlab_microduck.tasks.level_recovery.LevelRecoveryActor"
MicroduckV613RollRlCfg.algorithm.class_name = "mjlab_microduck.tasks.level_recovery.LevelImitationPpo"
MicroduckV613RollRlCfg.algorithm.imitation_lr = .001
MicroduckV613RollRlCfg.max_iterations = 24
