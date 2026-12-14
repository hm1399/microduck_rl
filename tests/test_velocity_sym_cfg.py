import math

from mjlab.tasks.registry import list_tasks

from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    MicroduckRlCfg,
    MicroduckVelocitySymRlCfg,
    make_microduck_velocity_env_cfg,
    make_microduck_velocity_sym_env_cfg,
)
from mjlab_microduck.tasks.microduck_velstand_env_cfg import (
    make_microduck_velstand_env_cfg,
)


def test_velocity_sym_cfg_invariants():
    base_cfg = make_microduck_velocity_env_cfg()
    sym_cfg = make_microduck_velocity_sym_env_cfg()
    velstand_cfg = make_microduck_velstand_env_cfg()

    # Base task must remain untouched
    assert base_cfg.rewards["track_linear_velocity"].weight == 2.0
    assert math.isclose(base_cfg.rewards["track_linear_velocity"].params["std"], math.sqrt(0.1))
    assert MicroduckRlCfg.algorithm.symmetry_cfg is None

    # Exact actor & critic obs term parity with Velocity and VelStand (61D actor / 76D critic)
    assert list(sym_cfg.observations["actor"].terms.keys()) == list(
        base_cfg.observations["actor"].terms.keys()
    )
    assert list(sym_cfg.observations["critic"].terms.keys()) == list(
        velstand_cfg.observations["critic"].terms.keys()
    )

    # Anti-deadzone linear velocity tracking & delayed smoothing schedule
    assert sym_cfg.rewards["track_linear_velocity"].weight == 3.0
    assert math.isclose(sym_cfg.rewards["track_linear_velocity"].params["std"], math.sqrt(0.05))
    ar_stages = sym_cfg.curriculum["action_rate_weight"].params["weight_stages"]
    assert ar_stages[0]["weight"] == -0.10
    assert ar_stages[-1]["weight"] == -0.75
    assert ar_stages[-1]["step"] == 3000 * 24

    hb_stages = sym_cfg.curriculum["head_pose_bias_weight"].params["weight_stages"]
    assert hb_stages[0]["weight"] == 0.0
    assert hb_stages[1]["step"] == 1000 * 24
    assert hb_stages[-1]["weight"] == 3.0

    # Deployment idle zero-command coverage
    assert sym_cfg.commands["head_pose"].zero_command_prob == 0.25
    assert sym_cfg.commands["body_pose"].zero_command_prob == 0.50

    # BAM startup expansion + NaN guard intact
    assert "expand_bam_friction_fields" in sym_cfg.events
    assert "nan_state" in sym_cfg.terminations


def test_velocity_sym_registered_with_bilateral_symmetry():
    assert "Mjlab-Velocity-Sym-Flat-MicroDuck" in list_tasks()
    assert MicroduckVelocitySymRlCfg.experiment_name == "microduck_velocity_sym"
    assert MicroduckVelocitySymRlCfg.run_name == "microduck_velocity_sym"
    assert MicroduckVelocitySymRlCfg.max_iterations == 4_000
    sym = MicroduckVelocitySymRlCfg.algorithm.symmetry_cfg
    assert isinstance(sym, dict)
    assert sym["use_mirror_loss"] is True
    assert sym["mirror_loss_coeff"] == 0.5
