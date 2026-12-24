"""Verify single-factor Run-Stop v2 delay-envelope alignment, contract, and base isolation."""
import math

from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from mjlab_microduck.robot.microduck_constants import MICRODUCK_STANDUP_ROBOT_CFG
from mjlab_microduck.skill_contract import ACTION_SCALE, COMMANDS, CONTROL_DT, JOINTS, OBS

TASK = "Mjlab-Run-Stop-V2-Flat-MicroDuck"
BASE = "Mjlab-Run-Handoff-Flat-MicroDuck"


def test_single_factor_delay_diff_and_61_to_14_contract():
    cfg, base = load_env_cfg(TASK), load_env_cfg(BASE)
    play_cfg, base_play = load_env_cfg(TASK, play=True), load_env_cfg(BASE, play=True)

    # Global robot constant and base task remain completely untouched.
    shared_act = MICRODUCK_STANDUP_ROBOT_CFG.articulation.actuators[0]
    base_act = base.scene.entities["robot"].articulation.actuators[0]
    v2_act = cfg.scene.entities["robot"].articulation.actuators[0]
    play_act = play_cfg.scene.entities["robot"].articulation.actuators[0]

    assert shared_act.delay_min_lag == 3 and shared_act.delay_max_lag == 6
    assert shared_act.delay_update_period == 0
    assert base_act.delay_min_lag == 3 and base_act.delay_max_lag == 6
    assert base_act.delay_update_period == 0
    assert play_act.delay_min_lag == 3 and play_act.delay_max_lag == 6
    assert play_act.delay_update_period == 0

    assert v2_act.delay_min_lag == 0 and v2_act.delay_max_lag == 6
    assert v2_act.delay_update_period == 200 and v2_act.delay_per_env_phase is True
    assert v2_act.kp_fw == base_act.kp_fw
    assert v2_act.vin_range == base_act.vin_range
    assert v2_act.vin_drop_gain_range == base_act.vin_drop_gain_range

    # joint_vel lag widens from fixed (1, 1) to periodic (0, 1) in training only.
    base_jv = base.observations["actor"].terms["joint_vel"]
    v2_jv = cfg.observations["actor"].terms["joint_vel"]
    play_jv = play_cfg.observations["actor"].terms["joint_vel"]
    assert base_jv.delay_min_lag == 1 and base_jv.delay_max_lag == 1
    assert play_jv.delay_min_lag == 1 and play_jv.delay_max_lag == 1
    assert v2_jv.delay_min_lag == 0 and v2_jv.delay_max_lag == 1
    assert v2_jv.delay_update_period == 64

    # Commands and rewards are 100% identical to Run-Handoff (preserving 10 s straight runs).
    assert type(cfg.commands["twist"]) is type(base.commands["twist"])
    assert vars(cfg.commands["twist"]) == vars(base.commands["twist"])
    assert set(cfg.rewards) == set(base.rewards)
    for key, term in base.rewards.items():
        assert cfg.rewards[key].func is term.func
        assert cfg.rewards[key].weight == term.weight
        assert cfg.rewards[key].params == term.params
    assert set(play_cfg.rewards) == set(base_play.rewards)

    # Exact 61 -> 14 contract & RL config parity.
    assert math.isclose(cfg.sim.mujoco.timestep * cfg.decimation, CONTROL_DT)
    for group in ("actor", "critic"):
        assert tuple(cfg.observations[group].terms) == tuple(base.observations[group].terms)
        assert tuple(play_cfg.observations[group].terms) == tuple(base_play.observations[group].terms)
    assert cfg.actions["joint_pos"].scale == base.actions["joint_pos"].scale == ACTION_SCALE
    assert len(JOINTS) == 14 and tuple(cfg.observations["actor"].terms) == OBS and len(COMMANDS) == 3

    rl_cfg, base_rl = load_rl_cfg(TASK), load_rl_cfg(BASE)
    assert rl_cfg.experiment_name == rl_cfg.run_name == "microduck_run_stop_v2"
    assert base_rl.experiment_name == "microduck_run_handoff"
    assert rl_cfg.actor == base_rl.actor and rl_cfg.critic == base_rl.critic
    assert rl_cfg.max_iterations == 1500 and rl_cfg.num_steps_per_env == 24
