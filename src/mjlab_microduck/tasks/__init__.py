from mjlab_microduck.train_hook import maybe_submit_to_hf_jobs

# `train <task> ... --hf-jobs` submits to HF Jobs and exits here, before any
# of the cfg imports below: this module is what mjlab's plugin loader pulls
# in, and it is the only train path no install order can take from us (see
# train_hook.py). A no-op without the flag.
maybe_submit_to_hf_jobs()

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner
from mjlab_microduck.continuation import SegmentSaved, TrainingSegment


class MicroduckOnPolicyRunner(VelocityOnPolicyRunner):
    _segment = None

    def __init__(self, env, train_cfg: dict, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        experiment = train_cfg.get("experiment_name")
        if experiment in ("microduck_terrain_walk_v15", "microduck_terrain_walk_v16", "microduck_terrain_walk_v17",
                          "microduck_terrain_walk_v18", "microduck_terrain_walk_v19", "microduck_terrain_walk_v20",
                          "microduck_terrain_walk_v21", "microduck_terrain_walk_v22", "microduck_terrain_walk_v23", "microduck_terrain_walk_v24", "microduck_terrain_walk_v25", "microduck_terrain_walk_v26", "microduck_terrain_walk_v27", "microduck_terrain_walk_v28"):
            version = experiment.rsplit("_", 1)[1]
            # Verify the live PPO setting, since the logged MSE is unweighted.
            live = self.alg.symmetry
            if (not live or not live["use_mirror_loss"] or live["use_data_augmentation"]
                    or live["mirror_loss_coeff"] != 4.0):
                raise ValueError(f"Terrain {version} requires only the 4.0 mirror loss")
            print(f"[terrain-{version}] mirror_loss_coeff={live['mirror_loss_coeff']}", flush=True)
        # resolve_symmetry_config injects _env into train_cfg["algorithm"]["symmetry_cfg"]
        # in-place, sharing the same dict object with self.alg.symmetry.  Replace the
        # train_cfg reference with a copy that omits _env so dump_yaml can serialize the
        # config (MjSpec is not picklable), without touching the PPO's internal reference.
        alg = train_cfg.get("algorithm", {})
        sym = alg.get("symmetry_cfg") if isinstance(alg, dict) else None
        if isinstance(sym, dict) and "_env" in sym:
            alg["symmetry_cfg"] = {k: v for k, v in sym.items() if k != "_env"}

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        import json
        import os

        raw = os.getenv("MICRODUCK_TRAINING_SEGMENT")
        if not raw:
            return super().learn(num_learning_iterations, init_at_random_ep_len)
        segment = TrainingSegment(self, num_learning_iterations, json.loads(raw))
        self._segment = segment
        # Check the clock at each post-update boundary. The hook below
        # retains the configured checkpoint interval for actual writes.
        self.cfg["save_interval"] = 1
        try:
            super().learn(num_learning_iterations, init_at_random_ep_len)
        except SegmentSaved:
            self.logger.stop_logging_writer()
        finally:
            self.cfg["save_interval"] = segment.interval
            self._segment = None

    def save(self, path, infos=None):
        if self._segment is None:
            return super().save(path, infos)
        self._segment.save(self, super().save, path, infos)


from .microduck_velocity_env_cfg import (
    include_nominal_latency,
    make_microduck_velocity_env_cfg,
    make_microduck_velocity_sym_env_cfg,
    make_microduck_run_sym_env_cfg,
    make_microduck_run_level_env_cfg,
    MicroduckRunLevelRlCfg,
    MicroduckRlCfg,
    MicroduckVelocitySymRlCfg,
    MicroduckRunSymRlCfg,
)
from .microduck_terrain_env_cfg import (
    MicroduckTerrainRlCfg,
    MicroduckTerrainV2RlCfg,
    MicroduckTerrainV3RlCfg,
    MicroduckTerrainV4RlCfg,
    MicroduckTerrainV5RlCfg,
    MicroduckTerrainV6RlCfg,
    MicroduckTerrainV7RlCfg,
    MicroduckTerrainV8RlCfg,
    MicroduckTerrainV9RlCfg,
    MicroduckTerrainV10RlCfg,
    MicroduckTerrainV11RlCfg,
    MicroduckTerrainV12RlCfg,
    MicroduckTerrainV13RlCfg,
    MicroduckTerrainV14RlCfg,
    MicroduckTerrainV15RlCfg,
    MicroduckTerrainV16RlCfg,
    MicroduckTerrainV17RlCfg,
    MicroduckTerrainV18RlCfg,
    MicroduckTerrainV19RlCfg,
    MicroduckTerrainV20RlCfg,
    MicroduckTerrainV21RlCfg,
    MicroduckTerrainV22RlCfg,
    MicroduckTerrainV23RlCfg,
    MicroduckTerrainV24RlCfg,
    MicroduckTerrainV25RlCfg,
    MicroduckTerrainV26RlCfg,
    MicroduckTerrainV27RlCfg,
    MicroduckTerrainV28RlCfg,
    make_microduck_terrain_env_cfg,
    make_microduck_terrain_v2_env_cfg,
    make_microduck_terrain_v3_env_cfg,
    make_microduck_terrain_v4_env_cfg,
    make_microduck_terrain_v5_env_cfg,
    make_microduck_terrain_v6_env_cfg,
    make_microduck_terrain_v7_env_cfg,
    make_microduck_terrain_v8_env_cfg,
    make_microduck_terrain_v9_env_cfg,
    make_microduck_terrain_v10_env_cfg,
    make_microduck_terrain_v11_env_cfg,
    make_microduck_terrain_v12_env_cfg,
    make_microduck_terrain_v13_env_cfg,
    make_microduck_terrain_v14_env_cfg,
    make_microduck_terrain_v16_env_cfg,
    make_microduck_terrain_v17_env_cfg,
    make_microduck_terrain_v18_env_cfg,
    make_microduck_terrain_v19_env_cfg,
    make_microduck_terrain_v20_env_cfg,
    make_microduck_terrain_v21_env_cfg,
    make_microduck_terrain_v22_env_cfg,
    make_microduck_terrain_v23_env_cfg,
    make_microduck_terrain_v24_env_cfg,
    make_microduck_terrain_v25_env_cfg,
    make_microduck_terrain_v26_env_cfg,
    make_microduck_terrain_v27_env_cfg,
    make_microduck_terrain_v28_env_cfg,
    set_terrain_v12_target_period,
    set_terrain_v13_target_mix,
    set_terrain_v24_target_mix,
    set_terrain_v26_target_mix,
)
from .microduck_handoff_env_cfg import (
    HandoffRlCfg,
    RunLineRlCfg,
    RunStopRlCfg,
    RunStopV2RlCfg,
    RunStopV3RlCfg,
    RunStopV4RlCfg,
    RunStopV5RlCfg,
    RunBiasRlCfg,
    RunBiasV2RlCfg,
    make_handoff_env_cfg,
    make_run_line_env_cfg,
    make_run_stop_env_cfg,
    make_run_stop_v2_env_cfg,
    make_run_stop_v3_env_cfg,
    make_run_stop_v4_env_cfg,
    make_run_stop_v5_env_cfg,
    make_run_bias_env_cfg,
)
from .microduck_stand_env_cfg import (
    make_microduck_v4_stand_env_cfg,
    MicroduckV4StandRlCfg,
)
from .microduck_roll_env_cfg import (
    make_microduck_v68_roll_env_cfg,
    make_microduck_v69_roll_env_cfg,
    make_microduck_v610_roll_env_cfg,
    make_microduck_v611_roll_env_cfg,
    make_microduck_v612_roll_env_cfg,
    make_microduck_v613_roll_env_cfg,
    MicroduckV68RollRlCfg,
    MicroduckV69RollRlCfg,
    MicroduckV610RollRlCfg,
    MicroduckV611RollRlCfg,
    MicroduckV612RollRlCfg,
    MicroduckV613RollRlCfg,
)
from .microduck_standup_env_cfg import (
    make_microduck_standup_env_cfg,
    make_microduck_standup_alldir_env_cfg,
    make_microduck_v6_standup_env_cfg,
    make_microduck_v61_standup_env_cfg,
    make_microduck_v62_standup_env_cfg,
    make_microduck_v63_standup_env_cfg,
    make_microduck_v631_standup_env_cfg,
    make_microduck_v64_standup_env_cfg,
    make_microduck_v65_standup_env_cfg,
    make_microduck_v66_standup_env_cfg,
    make_microduck_v67_standup_env_cfg,
    MicroduckStandUpRlCfg,
    MicroduckStandUpAllDirRlCfg,
    MicroduckV6StandUpRlCfg,
    MicroduckV61StandUpRlCfg,
    MicroduckV62StandUpRlCfg,
    MicroduckV63StandUpRlCfg,
    MicroduckV631StandUpRlCfg,
    MicroduckV64StandUpRlCfg,
    MicroduckV65StandUpRlCfg,
    MicroduckV66StandUpRlCfg,
    MicroduckV67StandUpRlCfg,
)
from .microduck_velstand_env_cfg import (
    make_microduck_velstand_env_cfg,
    MicroduckVelStandRlCfg,
)
from .microduck_run_env_cfg import (
    make_microduck_run_env_cfg,
    MicroduckRunRlCfg,
)
from .microduck_ground_pick_env_cfg import (
    make_microduck_ground_pick_env_cfg,
    MicroduckGroundPickRlCfg,
)
from .microduck_ball_kick_env_cfg import (
    make_microduck_ball_kick_env_cfg,
    MicroduckBallKickRlCfg,
)
from .microduck_sitstand_env_cfg import (
    make_microduck_sitstand_env_cfg,
    make_microduck_sitstand_level_env_cfg,
    make_microduck_sitstand_level_v2_env_cfg,
    make_microduck_sitstand_level_v3_env_cfg,
    make_microduck_sitstand_level_v4_env_cfg,
    make_microduck_sitstand_level_v5_env_cfg,
    make_microduck_sitstand_level_v6_env_cfg,
    MicroduckSitStandRlCfg,
    MicroduckSitStandLevelRlCfg,
    MicroduckSitStandLevelV2RlCfg,
    MicroduckSitStandLevelV3RlCfg,
    MicroduckSitStandLevelV4RlCfg,
    MicroduckSitStandLevelV5RlCfg,
    MicroduckSitStandLevelV6RlCfg,
)
from .microduck_velocity_rollers_env_cfg import (
    make_microduck_velocity_rollers_env_cfg,
    MicroduckRollersRlCfg,
)
from .microduck_velocity_swizzle_env_cfg import (
    make_microduck_velocity_swizzle_env_cfg,
    MicroduckSwizzleRlCfg,
)
from .microduck_roller_crouch_env_cfg import (
    make_microduck_roller_crouch_env_cfg,
    MicroduckRollerCrouchRlCfg,
)
from .microduck_roller_slope_env_cfg import (
    make_microduck_roller_slope_env_cfg,
    MicroduckRollerSlopeRlCfg,
)
from .microduck_roller_standup_env_cfg import (
    make_microduck_roller_standup_env_cfg,
    MicroduckRollerStandUpRlCfg,
)
from .microduck_spin_env_cfg import (
    make_microduck_spin_env_cfg,
    MicroduckSpinRlCfg,
)
from .microduck_roulade_env_cfg import (
    make_microduck_roulade_env_cfg,
    MicroduckRouladeRlCfg,
)
from .backlash import make_backlash_variant

# Standard velocity task
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-MicroDuck",
    env_cfg=make_microduck_velocity_env_cfg(),
    play_env_cfg=make_microduck_velocity_env_cfg(play=True),
    rl_cfg=MicroduckRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Rough-MicroDuck",
    env_cfg=make_microduck_velocity_env_cfg(rough=True),
    play_env_cfg=make_microduck_velocity_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Flat-MicroDuck",
    env_cfg=make_microduck_velocity_sym_env_cfg(),
    play_env_cfg=make_microduck_velocity_sym_env_cfg(play=True),
    rl_cfg=MicroduckVelocitySymRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-MicroDuck",
    env_cfg=make_microduck_terrain_env_cfg(),
    play_env_cfg=make_microduck_terrain_env_cfg(play=True),
    rl_cfg=MicroduckTerrainRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-V2-MicroDuck",
    env_cfg=make_microduck_terrain_v2_env_cfg(),
    play_env_cfg=make_microduck_terrain_v2_env_cfg(play=True),
    rl_cfg=MicroduckTerrainV2RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-V3-MicroDuck",
    env_cfg=make_microduck_terrain_v3_env_cfg(),
    play_env_cfg=make_microduck_terrain_v3_env_cfg(play=True),
    rl_cfg=MicroduckTerrainV3RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-V4-MicroDuck",
    env_cfg=make_microduck_terrain_v4_env_cfg(),
    play_env_cfg=make_microduck_terrain_v4_env_cfg(play=True),
    rl_cfg=MicroduckTerrainV4RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-V5-MicroDuck",
    env_cfg=make_microduck_terrain_v5_env_cfg(),
    play_env_cfg=make_microduck_terrain_v5_env_cfg(play=True),
    rl_cfg=MicroduckTerrainV5RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-V6-MicroDuck",
    env_cfg=make_microduck_terrain_v6_env_cfg(),
    play_env_cfg=make_microduck_terrain_v6_env_cfg(play=True),
    rl_cfg=MicroduckTerrainV6RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-V7-MicroDuck",
    env_cfg=make_microduck_terrain_v7_env_cfg(),
    play_env_cfg=make_microduck_terrain_v7_env_cfg(play=True),
    rl_cfg=MicroduckTerrainV7RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-V8-MicroDuck",
    env_cfg=make_microduck_terrain_v8_env_cfg(),
    play_env_cfg=make_microduck_terrain_v8_env_cfg(play=True),
    rl_cfg=MicroduckTerrainV8RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-V9-MicroDuck",
    env_cfg=make_microduck_terrain_v9_env_cfg(),
    play_env_cfg=make_microduck_terrain_v9_env_cfg(play=True),
    rl_cfg=MicroduckTerrainV9RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-V10-MicroDuck",
    env_cfg=make_microduck_terrain_v10_env_cfg(),
    play_env_cfg=make_microduck_terrain_v10_env_cfg(play=True),
    rl_cfg=MicroduckTerrainV10RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-V11-MicroDuck",
    env_cfg=make_microduck_terrain_v11_env_cfg(),
    play_env_cfg=make_microduck_terrain_v11_env_cfg(play=True),
    rl_cfg=MicroduckTerrainV11RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-V12-MicroDuck",
    env_cfg=make_microduck_terrain_v12_env_cfg(),
    play_env_cfg=make_microduck_terrain_v12_env_cfg(play=True),
    rl_cfg=MicroduckTerrainV12RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-V13-MicroDuck",
    env_cfg=make_microduck_terrain_v13_env_cfg(),
    play_env_cfg=make_microduck_terrain_v13_env_cfg(play=True),
    rl_cfg=MicroduckTerrainV13RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-V14-MicroDuck",
    env_cfg=make_microduck_terrain_v14_env_cfg(),
    play_env_cfg=make_microduck_terrain_v14_env_cfg(play=True),
    rl_cfg=MicroduckTerrainV14RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-V15-MicroDuck",
    env_cfg=make_microduck_terrain_v14_env_cfg(),
    play_env_cfg=make_microduck_terrain_v14_env_cfg(play=True),
    rl_cfg=MicroduckTerrainV15RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-V16-MicroDuck",
    env_cfg=make_microduck_terrain_v16_env_cfg(),
    play_env_cfg=make_microduck_terrain_v16_env_cfg(play=True),
    rl_cfg=MicroduckTerrainV16RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-V17-MicroDuck",
    env_cfg=make_microduck_terrain_v17_env_cfg(),
    play_env_cfg=make_microduck_terrain_v17_env_cfg(play=True),
    rl_cfg=MicroduckTerrainV17RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-V18-MicroDuck",
    env_cfg=make_microduck_terrain_v18_env_cfg(),
    play_env_cfg=make_microduck_terrain_v18_env_cfg(play=True),
    rl_cfg=MicroduckTerrainV18RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-V19-MicroDuck",
    env_cfg=make_microduck_terrain_v19_env_cfg(),
    play_env_cfg=make_microduck_terrain_v19_env_cfg(play=True),
    rl_cfg=MicroduckTerrainV19RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-V20-MicroDuck",
    env_cfg=make_microduck_terrain_v20_env_cfg(),
    play_env_cfg=make_microduck_terrain_v20_env_cfg(play=True),
    rl_cfg=MicroduckTerrainV20RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-V21-MicroDuck",
    env_cfg=make_microduck_terrain_v21_env_cfg(),
    play_env_cfg=make_microduck_terrain_v21_env_cfg(play=True),
    rl_cfg=MicroduckTerrainV21RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-V22-MicroDuck",
    env_cfg=make_microduck_terrain_v22_env_cfg(),
    play_env_cfg=make_microduck_terrain_v22_env_cfg(play=True),
    rl_cfg=MicroduckTerrainV22RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-V23-MicroDuck",
    env_cfg=make_microduck_terrain_v23_env_cfg(),
    play_env_cfg=make_microduck_terrain_v23_env_cfg(play=True),
    rl_cfg=MicroduckTerrainV23RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-V24-MicroDuck",
    env_cfg=make_microduck_terrain_v24_env_cfg(),
    play_env_cfg=make_microduck_terrain_v24_env_cfg(play=True),
    rl_cfg=MicroduckTerrainV24RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-V25-MicroDuck",
    env_cfg=make_microduck_terrain_v25_env_cfg(),
    play_env_cfg=make_microduck_terrain_v25_env_cfg(play=True),
    rl_cfg=MicroduckTerrainV25RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-V26-MicroDuck",
    env_cfg=make_microduck_terrain_v26_env_cfg(),
    play_env_cfg=make_microduck_terrain_v26_env_cfg(play=True),
    rl_cfg=MicroduckTerrainV26RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-V27-MicroDuck",
    env_cfg=make_microduck_terrain_v27_env_cfg(),
    play_env_cfg=make_microduck_terrain_v27_env_cfg(play=True),
    rl_cfg=MicroduckTerrainV27RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Sym-Rough-V28-MicroDuck",
    env_cfg=make_microduck_terrain_v28_env_cfg(),
    play_env_cfg=make_microduck_terrain_v28_env_cfg(play=True),
    rl_cfg=MicroduckTerrainV28RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Run-Sym-Flat-MicroDuck",
    env_cfg=make_microduck_run_sym_env_cfg(),
    play_env_cfg=make_microduck_run_sym_env_cfg(play=True),
    rl_cfg=MicroduckRunSymRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Run-Level-Flat-MicroDuck",
    env_cfg=make_microduck_run_level_env_cfg(),
    play_env_cfg=make_microduck_run_level_env_cfg(play=True),
    rl_cfg=MicroduckRunLevelRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Run-Handoff-Flat-MicroDuck",
    env_cfg=make_handoff_env_cfg(),
    play_env_cfg=make_handoff_env_cfg(play=True),
    rl_cfg=HandoffRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Run-Line-Flat-MicroDuck",
    env_cfg=make_run_line_env_cfg(),
    play_env_cfg=make_run_line_env_cfg(play=True),
    rl_cfg=RunLineRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Run-Stop-Flat-MicroDuck",
    env_cfg=make_run_stop_env_cfg(),
    play_env_cfg=make_run_stop_env_cfg(play=True),
    rl_cfg=RunStopRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Run-Stop-V2-Flat-MicroDuck",
    env_cfg=make_run_stop_v2_env_cfg(),
    play_env_cfg=make_run_stop_v2_env_cfg(play=True),
    rl_cfg=RunStopV2RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Run-Stop-V3-Flat-MicroDuck",
    env_cfg=make_run_stop_v3_env_cfg(),
    play_env_cfg=make_run_stop_v3_env_cfg(play=True),
    rl_cfg=RunStopV3RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Run-Stop-V4-Flat-MicroDuck",
    env_cfg=make_run_stop_v4_env_cfg(),
    play_env_cfg=make_run_stop_v4_env_cfg(play=True),
    rl_cfg=RunStopV4RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Run-Stop-V5-Flat-MicroDuck",
    env_cfg=make_run_stop_v5_env_cfg(),
    play_env_cfg=make_run_stop_v5_env_cfg(play=True),
    rl_cfg=RunStopV5RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Run-Bias-Flat-MicroDuck",
    env_cfg=make_run_bias_env_cfg(),
    play_env_cfg=make_run_bias_env_cfg(play=True),
    rl_cfg=RunBiasRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Run-Bias-V2-Flat-MicroDuck",
    env_cfg=make_run_bias_env_cfg(),
    play_env_cfg=make_run_bias_env_cfg(play=True),
    rl_cfg=RunBiasV2RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# VelStand — walking + fall recovery + body pose control in one policy.
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-MicroDuck",
    env_cfg=make_microduck_velstand_env_cfg(),
    play_env_cfg=make_microduck_velstand_env_cfg(play=True),
    rl_cfg=MicroduckVelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Run — v4 (velstand) + running via staged velocity-range curriculum.
register_mjlab_task(
    task_id="Mjlab-Run-Flat-MicroDuck",
    env_cfg=make_microduck_run_env_cfg(),
    play_env_cfg=make_microduck_run_env_cfg(play=True),
    rl_cfg=MicroduckRunRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-VelStand-Rough-MicroDuck",
    env_cfg=make_microduck_velstand_env_cfg(rough=True),
    play_env_cfg=make_microduck_velstand_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckVelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# v6.8-FaceUpStand — learn the isolated face-up to strict-standing skill.
register_mjlab_task(
    task_id="v6.8-FaceUpStand",
    env_cfg=make_microduck_v68_roll_env_cfg(),
    play_env_cfg=make_microduck_v68_roll_env_cfg(play=True),
    rl_cfg=MicroduckV68RollRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="v6.9-FaceUpStand",
    env_cfg=make_microduck_v69_roll_env_cfg(),
    play_env_cfg=make_microduck_v69_roll_env_cfg(play=True),
    rl_cfg=MicroduckV69RollRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="v6.10-FaceUpStand",
    env_cfg=make_microduck_v610_roll_env_cfg(),
    play_env_cfg=make_microduck_v610_roll_env_cfg(play=True),
    rl_cfg=MicroduckV610RollRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="v6.11-FaceUpStand",
    env_cfg=make_microduck_v611_roll_env_cfg(),
    play_env_cfg=make_microduck_v611_roll_env_cfg(play=True),
    rl_cfg=MicroduckV611RollRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Grounded face-up skill with independent rollouts and offline demonstrations.
register_mjlab_task(
    task_id="v6.12-GroundedFaceUp",
    env_cfg=make_microduck_v612_roll_env_cfg(),
    play_env_cfg=make_microduck_v612_roll_env_cfg(play=True),
    rl_cfg=MicroduckV612RollRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Grounded recovery with a learned state-based motion selector and level standing head.
register_mjlab_task(
    task_id="v6.13-LevelFaceUp",
    env_cfg=make_microduck_v613_roll_env_cfg(),
    play_env_cfg=make_microduck_v613_roll_env_cfg(play=True),
    rl_cfg=MicroduckV613RollRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# v4-stand — dedicated zero-command standing base, not fall recovery.
register_mjlab_task(
    task_id="v4-stand",
    env_cfg=make_microduck_v4_stand_env_cfg(),
    play_env_cfg=make_microduck_v4_stand_env_cfg(play=True),
    rl_cfg=MicroduckV4StandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Stand-up task — robot starts inverted (lying on back) and must stand up
register_mjlab_task(
    task_id="Mjlab-StandUp-Flat-MicroDuck",
    env_cfg=make_microduck_standup_env_cfg(),
    play_env_cfg=make_microduck_standup_env_cfg(play=True),
    rl_cfg=MicroduckStandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-StandUp-Rough-MicroDuck",
    env_cfg=make_microduck_standup_env_cfg(rough=True),
    play_env_cfg=make_microduck_standup_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckStandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Scheme C v2: all-direction native stand-up (anti-tripod + symmetry + delayed smoothing)
register_mjlab_task(
    task_id="Mjlab-StandUp-AllDir-Flat-MicroDuck",
    env_cfg=make_microduck_standup_alldir_env_cfg(),
    play_env_cfg=make_microduck_standup_alldir_env_cfg(play=True),
    rl_cfg=MicroduckStandUpAllDirRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# v6-StandUp — broad randomized reset states, widened by curriculum.
register_mjlab_task(
    task_id="v6-StandUp",
    env_cfg=make_microduck_v6_standup_env_cfg(),
    play_env_cfg=make_microduck_v6_standup_env_cfg(play=True),
    rl_cfg=MicroduckV6StandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="v6.1-StandUp",
    env_cfg=make_microduck_v61_standup_env_cfg(),
    play_env_cfg=make_microduck_v61_standup_env_cfg(play=True),
    rl_cfg=MicroduckV61StandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="v6.1-StandUp-Rough",
    env_cfg=make_microduck_v61_standup_env_cfg(rough=True),
    play_env_cfg=make_microduck_v61_standup_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckV61StandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="v6.2-StandUp",
    env_cfg=make_microduck_v62_standup_env_cfg(),
    play_env_cfg=make_microduck_v62_standup_env_cfg(play=True),
    rl_cfg=MicroduckV62StandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="v6.2-StandUp-Rough",
    env_cfg=make_microduck_v62_standup_env_cfg(rough=True),
    play_env_cfg=make_microduck_v62_standup_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckV62StandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="v6.3-StandUp",
    env_cfg=make_microduck_v63_standup_env_cfg(),
    play_env_cfg=make_microduck_v63_standup_env_cfg(play=True),
    rl_cfg=MicroduckV63StandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="v6.3-StandUp-Rough",
    env_cfg=make_microduck_v63_standup_env_cfg(rough=True),
    play_env_cfg=make_microduck_v63_standup_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckV63StandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="v6.3.1-StandUp",
    env_cfg=make_microduck_v631_standup_env_cfg(),
    play_env_cfg=make_microduck_v631_standup_env_cfg(play=True),
    rl_cfg=MicroduckV631StandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="v6.3.1-StandUp-Rough",
    env_cfg=make_microduck_v631_standup_env_cfg(rough=True),
    play_env_cfg=make_microduck_v631_standup_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckV631StandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="v6.4-StandUp",
    env_cfg=make_microduck_v64_standup_env_cfg(),
    play_env_cfg=make_microduck_v64_standup_env_cfg(play=True),
    rl_cfg=MicroduckV64StandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="v6.4-StandUp-Rough",
    env_cfg=make_microduck_v64_standup_env_cfg(rough=True),
    play_env_cfg=make_microduck_v64_standup_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckV64StandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="v6.5-StandUp",
    env_cfg=make_microduck_v65_standup_env_cfg(),
    play_env_cfg=make_microduck_v65_standup_env_cfg(play=True),
    rl_cfg=MicroduckV65StandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="v6.5-StandUp-Rough",
    env_cfg=make_microduck_v65_standup_env_cfg(rough=True),
    play_env_cfg=make_microduck_v65_standup_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckV65StandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="v6.6-StandUp",
    env_cfg=make_microduck_v66_standup_env_cfg(),
    play_env_cfg=make_microduck_v66_standup_env_cfg(play=True),
    rl_cfg=MicroduckV66StandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="v6.6-StandUp-Rough",
    env_cfg=make_microduck_v66_standup_env_cfg(rough=True),
    play_env_cfg=make_microduck_v66_standup_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckV66StandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="v6.7-StandUp",
    env_cfg=make_microduck_v67_standup_env_cfg(),
    play_env_cfg=make_microduck_v67_standup_env_cfg(play=True),
    rl_cfg=MicroduckV67StandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="v6.7-StandUp-Rough",
    env_cfg=make_microduck_v67_standup_env_cfg(rough=True),
    play_env_cfg=make_microduck_v67_standup_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckV67StandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="v6-StandUp-Rough",
    env_cfg=make_microduck_v6_standup_env_cfg(rough=True),
    play_env_cfg=make_microduck_v6_standup_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckV6StandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# SitStand task — commanded sit ↔ stand in one policy, gently, head commandable
register_mjlab_task(
    task_id="Mjlab-SitStand-Flat-MicroDuck",
    env_cfg=make_microduck_sitstand_env_cfg(),
    play_env_cfg=make_microduck_sitstand_env_cfg(play=True),
    rl_cfg=MicroduckSitStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-SitStand-Level-Flat-MicroDuck",
    env_cfg=make_microduck_sitstand_level_env_cfg(),
    play_env_cfg=make_microduck_sitstand_level_env_cfg(play=True),
    rl_cfg=MicroduckSitStandLevelRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-SitStand-Level-V2-Flat-MicroDuck",
    env_cfg=make_microduck_sitstand_level_v2_env_cfg(),
    play_env_cfg=make_microduck_sitstand_level_v2_env_cfg(play=True),
    rl_cfg=MicroduckSitStandLevelV2RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-SitStand-Level-V3-Flat-MicroDuck",
    env_cfg=make_microduck_sitstand_level_v3_env_cfg(),
    play_env_cfg=make_microduck_sitstand_level_v3_env_cfg(play=True),
    rl_cfg=MicroduckSitStandLevelV3RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-SitStand-Level-V4-Flat-MicroDuck",
    env_cfg=make_microduck_sitstand_level_v4_env_cfg(),
    play_env_cfg=make_microduck_sitstand_level_v4_env_cfg(play=True),
    rl_cfg=MicroduckSitStandLevelV4RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-SitStand-Level-V5-Flat-MicroDuck",
    env_cfg=make_microduck_sitstand_level_v5_env_cfg(),
    play_env_cfg=make_microduck_sitstand_level_v5_env_cfg(play=True),
    rl_cfg=MicroduckSitStandLevelV5RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-SitStand-Level-V6-Flat-MicroDuck",
    env_cfg=make_microduck_sitstand_level_v6_env_cfg(),
    play_env_cfg=make_microduck_sitstand_level_v6_env_cfg(play=True),
    rl_cfg=MicroduckSitStandLevelV6RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-SitStand-Rough-MicroDuck",
    env_cfg=make_microduck_sitstand_env_cfg(rough=True),
    play_env_cfg=make_microduck_sitstand_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckSitStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Ground-pick task — crouch, touch the ground with the mouth tip, return to stand
register_mjlab_task(
    task_id="Mjlab-GroundPick-Flat-MicroDuck",
    env_cfg=make_microduck_ground_pick_env_cfg(),
    play_env_cfg=make_microduck_ground_pick_env_cfg(play=True),
    rl_cfg=MicroduckGroundPickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# BallKick task — kick a 70mm/15g ball forward hard with the right foot from a
# standing start (flat terrain only — a ball on rough terrain is another task).
register_mjlab_task(
    task_id="Mjlab-BallKick-Flat-MicroDuck",
    env_cfg=make_microduck_ball_kick_env_cfg(),
    play_env_cfg=make_microduck_ball_kick_env_cfg(play=True),
    rl_cfg=MicroduckBallKickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-GroundPick-Rough-MicroDuck",
    env_cfg=make_microduck_ground_pick_env_cfg(rough=True),
    play_env_cfg=make_microduck_ground_pick_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckGroundPickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roller skate velocity task (passive-wheel model; historical task id kept)
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-MicroDuck-Rollers",
    env_cfg=make_microduck_velocity_rollers_env_cfg(),
    play_env_cfg=make_microduck_velocity_rollers_env_cfg(play=True),
    rl_cfg=MicroduckRollersRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roller SWIZZLE task — clean classic swizzle (symmetric, feet grounded).
register_mjlab_task(
    task_id="Mjlab-Velocity-Swizzle-MicroDuck",
    env_cfg=make_microduck_velocity_swizzle_env_cfg(),
    play_env_cfg=make_microduck_velocity_swizzle_env_cfg(play=True),
    rl_cfg=MicroduckSwizzleRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-RollerCrouch-Flat-MicroDuck",
    env_cfg=make_microduck_roller_crouch_env_cfg(),
    play_env_cfg=make_microduck_roller_crouch_env_cfg(play=True),
    rl_cfg=MicroduckRollerCrouchRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-RollerSlope-Flat-MicroDuck",
    env_cfg=make_microduck_roller_slope_env_cfg(),
    play_env_cfg=make_microduck_roller_slope_env_cfg(play=True),
    rl_cfg=MicroduckRollerSlopeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roller STANDUP — se relever sur rollers (policy dédiée, départ au sol).
register_mjlab_task(
    task_id="Mjlab-RollerStandUp-Flat-MicroDuck",
    env_cfg=make_microduck_roller_standup_env_cfg(),
    play_env_cfg=make_microduck_roller_standup_env_cfg(play=True),
    rl_cfg=MicroduckRollerStandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Spin task — rotation rapide sur place, sur rollers (slot ground-pick).
register_mjlab_task(
    task_id="Mjlab-Spin-Flat-MicroDuck",
    env_cfg=make_microduck_spin_env_cfg(),
    play_env_cfg=make_microduck_spin_env_cfg(play=True),
    rl_cfg=MicroduckSpinRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roulade — forward roll over the flat head top, land back on the feet.
register_mjlab_task(
    task_id="Mjlab-Roulade-Flat-MicroDuck",
    env_cfg=make_microduck_roulade_env_cfg(),
    play_env_cfg=make_microduck_roulade_env_cfg(play=True),
    rl_cfg=MicroduckRouladeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Backlash variants — ±1° serial gear play per servo + encoder-through-backlash
# actuator feedback and joint obs (see tasks/backlash.py). Each family keeps its
# base task's collision model: Velocity → robot_walk_backlash.xml,
# VelStand → robot_allcollisions_backlash.xml, StandUp → robot_groundcontact_backlash.xml. Obs/action dims are
# unchanged vs the base tasks.
from mjlab_microduck.robot.microduck_constants import (
    MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG,
    MICRODUCK_BACKLASH_ROBOT_CFG,
    MICRODUCK_ROLLERS_BACKLASH_ROBOT_CFG,
    MICRODUCK_WALK_BACKLASH_ROBOT_CFG,
)

# (task_id, make_fn, make_kwargs, rl_cfg, backlash robot cfg). Task ids mirror
# the base ids with "-Backlash" inserted. Walk-model tasks get the walk
# backlash robot, roller tasks the wheels+backlash robot, the rest the
# groundcontact backlash robot — same model as their base task in each case.
_BL_GROUNDCONTACT = MICRODUCK_BACKLASH_ROBOT_CFG
_BL_WALK = MICRODUCK_WALK_BACKLASH_ROBOT_CFG
_BL_ROLLERS = MICRODUCK_ROLLERS_BACKLASH_ROBOT_CFG
_BL_ALLCOLLISIONS = MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG
_BACKLASH_TASKS = (
    ("Mjlab-Velocity-Flat-Backlash-MicroDuck", make_microduck_velocity_env_cfg, {}, MicroduckRlCfg, _BL_WALK),
    ("Mjlab-Velocity-Rough-Backlash-MicroDuck", make_microduck_velocity_env_cfg, {"rough": True}, MicroduckRlCfg, _BL_WALK),
    ("Mjlab-Velocity-Sym-Rough-Backlash-MicroDuck", make_microduck_terrain_env_cfg, {}, MicroduckTerrainRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Sym-Rough-V2-Backlash-MicroDuck", make_microduck_terrain_v2_env_cfg, {}, MicroduckTerrainV2RlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Sym-Rough-V3-Backlash-MicroDuck", make_microduck_terrain_v3_env_cfg, {}, MicroduckTerrainV3RlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Sym-Rough-V4-Backlash-MicroDuck", make_microduck_terrain_v4_env_cfg, {}, MicroduckTerrainV4RlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Sym-Rough-V5-Backlash-MicroDuck", make_microduck_terrain_v5_env_cfg, {}, MicroduckTerrainV5RlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Sym-Rough-V6-Backlash-MicroDuck", make_microduck_terrain_v6_env_cfg, {}, MicroduckTerrainV6RlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Sym-Rough-V7-Backlash-MicroDuck", make_microduck_terrain_v7_env_cfg, {}, MicroduckTerrainV7RlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Sym-Rough-V8-Backlash-MicroDuck", make_microduck_terrain_v8_env_cfg, {}, MicroduckTerrainV8RlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Sym-Rough-V9-Backlash-MicroDuck", make_microduck_terrain_v9_env_cfg, {}, MicroduckTerrainV9RlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Sym-Rough-V10-Backlash-MicroDuck", make_microduck_terrain_v10_env_cfg, {}, MicroduckTerrainV10RlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Sym-Rough-V11-Backlash-MicroDuck", make_microduck_terrain_v11_env_cfg, {}, MicroduckTerrainV11RlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Sym-Rough-V12-Backlash-MicroDuck", make_microduck_terrain_v12_env_cfg, {}, MicroduckTerrainV12RlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Sym-Rough-V13-Backlash-MicroDuck", make_microduck_terrain_v13_env_cfg, {}, MicroduckTerrainV13RlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Sym-Rough-V14-Backlash-MicroDuck", make_microduck_terrain_v14_env_cfg, {}, MicroduckTerrainV14RlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Sym-Rough-V15-Backlash-MicroDuck", make_microduck_terrain_v14_env_cfg, {}, MicroduckTerrainV15RlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Sym-Rough-V16-Backlash-MicroDuck", make_microduck_terrain_v16_env_cfg, {}, MicroduckTerrainV16RlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Sym-Rough-V17-Backlash-MicroDuck", make_microduck_terrain_v17_env_cfg, {}, MicroduckTerrainV17RlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Sym-Rough-V18-Backlash-MicroDuck", make_microduck_terrain_v18_env_cfg, {}, MicroduckTerrainV18RlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Sym-Rough-V19-Backlash-MicroDuck", make_microduck_terrain_v19_env_cfg, {}, MicroduckTerrainV19RlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Sym-Rough-V20-Backlash-MicroDuck", make_microduck_terrain_v20_env_cfg, {}, MicroduckTerrainV20RlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Sym-Rough-V21-Backlash-MicroDuck", make_microduck_terrain_v21_env_cfg, {}, MicroduckTerrainV21RlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Sym-Rough-V22-Backlash-MicroDuck", make_microduck_terrain_v22_env_cfg, {}, MicroduckTerrainV22RlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Sym-Rough-V23-Backlash-MicroDuck", make_microduck_terrain_v23_env_cfg, {}, MicroduckTerrainV23RlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Sym-Rough-V24-Backlash-MicroDuck", make_microduck_terrain_v24_env_cfg, {}, MicroduckTerrainV24RlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Sym-Rough-V25-Backlash-MicroDuck", make_microduck_terrain_v25_env_cfg, {}, MicroduckTerrainV25RlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Sym-Rough-V26-Backlash-MicroDuck", make_microduck_terrain_v26_env_cfg, {}, MicroduckTerrainV26RlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Sym-Rough-V27-Backlash-MicroDuck", make_microduck_terrain_v27_env_cfg, {}, MicroduckTerrainV27RlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Sym-Rough-V28-Backlash-MicroDuck", make_microduck_terrain_v28_env_cfg, {}, MicroduckTerrainV28RlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-VelStand-Flat-Backlash-MicroDuck", make_microduck_velstand_env_cfg, {}, MicroduckVelStandRlCfg, _BL_ALLCOLLISIONS),
    ("Mjlab-VelStand-Rough-Backlash-MicroDuck", make_microduck_velstand_env_cfg, {"rough": True}, MicroduckVelStandRlCfg, _BL_ALLCOLLISIONS),
    ("Mjlab-StandUp-Flat-Backlash-MicroDuck", make_microduck_standup_env_cfg, {}, MicroduckStandUpRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-StandUp-Rough-Backlash-MicroDuck", make_microduck_standup_env_cfg, {"rough": True}, MicroduckStandUpRlCfg, _BL_GROUNDCONTACT),
    ("v6-StandUp-Backlash", make_microduck_v6_standup_env_cfg, {}, MicroduckV6StandUpRlCfg, _BL_GROUNDCONTACT),
    ("v6-StandUp-Rough-Backlash", make_microduck_v6_standup_env_cfg, {"rough": True}, MicroduckV6StandUpRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-SitStand-Flat-Backlash-MicroDuck", make_microduck_sitstand_env_cfg, {}, MicroduckSitStandRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-SitStand-Rough-Backlash-MicroDuck", make_microduck_sitstand_env_cfg, {"rough": True}, MicroduckSitStandRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-GroundPick-Flat-Backlash-MicroDuck", make_microduck_ground_pick_env_cfg, {}, MicroduckGroundPickRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-GroundPick-Rough-Backlash-MicroDuck", make_microduck_ground_pick_env_cfg, {"rough": True}, MicroduckGroundPickRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-BallKick-Flat-Backlash-MicroDuck", make_microduck_ball_kick_env_cfg, {}, MicroduckBallKickRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Flat-Backlash-MicroDuck-Rollers", make_microduck_velocity_rollers_env_cfg, {}, MicroduckRollersRlCfg, _BL_ROLLERS),
    ("Mjlab-Velocity-Swizzle-Backlash-MicroDuck", make_microduck_velocity_swizzle_env_cfg, {}, MicroduckSwizzleRlCfg, _BL_ROLLERS),
    ("Mjlab-RollerCrouch-Flat-Backlash-MicroDuck", make_microduck_roller_crouch_env_cfg, {}, MicroduckRollerCrouchRlCfg, _BL_ROLLERS),
    ("Mjlab-RollerSlope-Flat-Backlash-MicroDuck", make_microduck_roller_slope_env_cfg, {}, MicroduckRollerSlopeRlCfg, _BL_ROLLERS),
)
for _task_id, _make_cfg, _kw, _rl_cfg, _robot_cfg in _BACKLASH_TASKS:
    _train_cfg = make_backlash_variant(_make_cfg(**_kw), _robot_cfg)
    if _make_cfg in (
        make_microduck_terrain_env_cfg, make_microduck_terrain_v2_env_cfg,
        make_microduck_terrain_v3_env_cfg, make_microduck_terrain_v4_env_cfg,
        make_microduck_terrain_v5_env_cfg, make_microduck_terrain_v6_env_cfg,
        make_microduck_terrain_v7_env_cfg, make_microduck_terrain_v8_env_cfg,
        make_microduck_terrain_v9_env_cfg, make_microduck_terrain_v10_env_cfg,
        make_microduck_terrain_v11_env_cfg, make_microduck_terrain_v12_env_cfg,
        make_microduck_terrain_v13_env_cfg, make_microduck_terrain_v14_env_cfg,
        make_microduck_terrain_v16_env_cfg,
        make_microduck_terrain_v17_env_cfg,
        make_microduck_terrain_v18_env_cfg,
        make_microduck_terrain_v19_env_cfg,
        make_microduck_terrain_v20_env_cfg,
        make_microduck_terrain_v21_env_cfg,
        make_microduck_terrain_v22_env_cfg, make_microduck_terrain_v23_env_cfg, make_microduck_terrain_v24_env_cfg, make_microduck_terrain_v25_env_cfg, make_microduck_terrain_v26_env_cfg, make_microduck_terrain_v27_env_cfg, make_microduck_terrain_v28_env_cfg,
    ):
        # The model swap above also swaps in a fresh actuator. Keep the
        # same lag envelope for an apples-to-apples backlash comparison.
        include_nominal_latency(_train_cfg)
        if _make_cfg is make_microduck_terrain_v12_env_cfg:
            set_terrain_v12_target_period(_train_cfg)
        elif _make_cfg in (make_microduck_terrain_v13_env_cfg, make_microduck_terrain_v23_env_cfg):
            set_terrain_v13_target_mix(_train_cfg)
        elif _make_cfg in (make_microduck_terrain_v24_env_cfg, make_microduck_terrain_v25_env_cfg):
            set_terrain_v24_target_mix(_train_cfg)
        elif _make_cfg in (make_microduck_terrain_v26_env_cfg, make_microduck_terrain_v27_env_cfg, make_microduck_terrain_v28_env_cfg):
            set_terrain_v26_target_mix(_train_cfg)
    register_mjlab_task(
        task_id=_task_id,
        env_cfg=_train_cfg,
        play_env_cfg=make_backlash_variant(_make_cfg(play=True, **_kw), _robot_cfg),
        rl_cfg=_rl_cfg,
        runner_cls=MicroduckOnPolicyRunner,
    )
