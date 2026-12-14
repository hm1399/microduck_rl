import math

from mjlab.tasks.registry import list_tasks

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    MicroduckRunSymRlCfg,
    make_microduck_run_sym_env_cfg,
    make_microduck_velocity_sym_env_cfg,
)


def test_run_sym_cfg_invariants():
    vel_cfg = make_microduck_velocity_sym_env_cfg()
    run_cfg = make_microduck_run_sym_env_cfg()
    play_cfg = make_microduck_run_sym_env_cfg(play=True)

    # Exact 61D actor & 76D critic parity with velocity-sym-v1 for clean warm start
    assert list(run_cfg.observations["actor"].terms.keys()) == list(
        vel_cfg.observations["actor"].terms.keys()
    )
    assert list(run_cfg.observations["critic"].terms.keys()) == list(
        vel_cfg.observations["critic"].terms.keys()
    )

    # Velocity-sym base must stay untouched
    assert vel_cfg.rewards["track_linear_velocity"].weight == 3.0
    assert vel_cfg.rewards["action_rate_l2"].weight == -0.10

    # Staged asymmetric forward speed curriculum & training-only smooth ramp
    assert isinstance(run_cfg.commands["twist"], microduck_mdp.RampVelocityCommandCfg)
    assert not isinstance(play_cfg.commands["twist"], microduck_mdp.RampVelocityCommandCfg)
    x_stages = run_cfg.curriculum["velocity_x_range"].params["x_stages"]
    assert [s["lin_vel_x"] for s in x_stages] == [
        (-0.30, 0.55),
        (-0.30, 0.80),
        (-0.30, 1.05),
    ]
    assert play_cfg.commands["twist"].ranges.lin_vel_x == (-0.30, 1.05)

    # Mature standing fraction, push robustness curriculum, and fell_over intact
    assert run_cfg.curriculum["standing_envs"].params["standing_stages"][0]["rel_standing_envs"] == 0.15
    assert "fell_over" in run_cfg.terminations
    assert "nan_state" in run_cfg.terminations
    push_stages = run_cfg.curriculum["push_magnitude"].params["push_stages"]
    assert push_stages[0]["velocity_range"]["x"] == (-0.30, 0.30)
    assert push_stages[-1]["velocity_range"]["x"] == (-0.40, 0.40)

    # Running stride rewards & signs
    assert run_cfg.rewards["track_linear_velocity"].weight == 3.5
    assert math.isclose(run_cfg.rewards["track_linear_velocity"].params["std"], math.sqrt(0.08))
    assert run_cfg.rewards["action_rate_l2"].weight == -0.25
    assert run_cfg.rewards["foot_clearance"].params["target_height"] == 0.03
    assert run_cfg.rewards["foot_swing_height"].params["target_height"] == 0.03


def test_run_sym_registered_with_symmetry():
    assert "Mjlab-Run-Sym-Flat-MicroDuck" in list_tasks()
    assert MicroduckRunSymRlCfg.experiment_name == "microduck_run_sym"
    assert MicroduckRunSymRlCfg.run_name == "microduck_run_sym"
    assert MicroduckRunSymRlCfg.max_iterations == 3_000
    sym = MicroduckRunSymRlCfg.algorithm.symmetry_cfg
    assert isinstance(sym, dict)
    assert sym["use_mirror_loss"] is True
    assert sym["mirror_loss_coeff"] == 0.5
