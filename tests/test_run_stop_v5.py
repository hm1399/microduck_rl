"""Verify single-factor Run-Stop v5 flight-phase weight calibration (12.0 -> 5.0) on top of Run-Stop v4."""
import math

from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from mjlab_microduck.skill_contract import ACTION_SCALE, COMMANDS, CONTROL_DT, JOINTS, OBS
from mjlab_microduck.tasks import mdp

TASK = "Mjlab-Run-Stop-V5-Flat-MicroDuck"
BASE_V4 = "Mjlab-Run-Stop-V4-Flat-MicroDuck"


def test_single_factor_diff_from_v4_and_contract():
    cfg, base = load_env_cfg(TASK), load_env_cfg(BASE_V4)
    play_cfg, base_play = load_env_cfg(TASK, play=True), load_env_cfg(BASE_V4, play=True)

    # Inherits v2/v3/v4 delay envelope verbatim.
    v5_act = cfg.scene.entities["robot"].articulation.actuators[0]
    assert (v5_act.delay_min_lag, v5_act.delay_max_lag, v5_act.delay_update_period, v5_act.delay_per_env_phase) == (
        0, 6, 200, True
    )
    v5_jv = cfg.observations["actor"].terms["joint_vel"]
    assert (v5_jv.delay_min_lag, v5_jv.delay_max_lag, v5_jv.delay_update_period) == (0, 1, 64)

    # Identical commands and reward keys to v4; ONLY changes running_flight_phase weight 12.0 -> 5.0.
    assert type(cfg.commands["twist"]) is type(base.commands["twist"])
    assert vars(cfg.commands["twist"]) == vars(base.commands["twist"])
    assert set(cfg.rewards) == set(base.rewards)
    for key, term in base.rewards.items():
        if key == "running_flight_phase":
            continue
        assert cfg.rewards[key].func is term.func
        assert cfg.rewards[key].weight == term.weight
        assert cfg.rewards[key].params == term.params

    rf_v4 = base.rewards["running_flight_phase"]
    rf_v5 = cfg.rewards["running_flight_phase"]
    assert rf_v4.weight == 12.0 and rf_v5.weight == 5.0
    assert rf_v5.func is mdp.running_flight_phase_reward
    assert rf_v5.params == rf_v4.params
    assert rf_v5.params["max_flight_s"] == 0.08
    assert rf_v5.params["min_cmd_vx"] == 0.40 and rf_v5.params["min_alt_air_s"] == 0.02
    assert "running_flight_phase" not in play_cfg.rewards
    assert set(play_cfg.rewards) == set(base_play.rewards)

    # Exact 61 -> 14 contract & RL config parity.
    assert math.isclose(cfg.sim.mujoco.timestep * cfg.decimation, CONTROL_DT)
    for group in ("actor", "critic"):
        assert tuple(cfg.observations[group].terms) == tuple(base.observations[group].terms)
        assert tuple(play_cfg.observations[group].terms) == tuple(base_play.observations[group].terms)
    assert cfg.actions["joint_pos"].scale == base.actions["joint_pos"].scale == ACTION_SCALE
    assert len(JOINTS) == 14 and tuple(cfg.observations["actor"].terms) == OBS and len(COMMANDS) == 3

    rl_cfg, base_rl = load_rl_cfg(TASK), load_rl_cfg(BASE_V4)
    assert rl_cfg.experiment_name == rl_cfg.run_name == "microduck_run_stop_v5"
    assert rl_cfg.actor == base_rl.actor and rl_cfg.critic == base_rl.critic
    assert rl_cfg.max_iterations == 1500 and rl_cfg.num_steps_per_env == 24
