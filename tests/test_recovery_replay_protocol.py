"""Lock the reset geometry and recovery deadline semantics against the MDP."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from validate_angle_recovery_replay import initial_height
from validate_ground_recovery_replay import evaluate_training_window


def test_tilt_height_covers_upright_ground_and_inverted():
    assert initial_height(0, 0.08) == pytest.approx(0.115)
    assert initial_height(90, 0.08) == pytest.approx(0.08)
    assert initial_height(180, 0.08) == pytest.approx(0.08)
    assert initial_height(5, 0.06) > 0.114


def samples(valid_steps, total=600):
    return [{"training_valid": i in valid_steps} for i in range(total + 1)]


def test_initial_pose_is_not_counted_and_success_terminates():
    result = evaluate_training_window(samples(range(0, 271)), 0.02)
    assert result == {"first_recovery_s": 0.4, "success_s": 5.4}


def test_confirmation_at_deadline_allowed_but_after_deadline_rejected():
    assert evaluate_training_window(samples(range(231, 601)), 0.02)["success_s"] == 10.0
    assert evaluate_training_window(samples(range(232, 601)), 0.02)["first_recovery_s"] is None


def test_broken_hold_restarts_and_session_deadline_is_enforced():
    good = set(range(1, 301)) | set(range(302, 601))
    # Break the hold BEFORE completion, then accumulate a new full five seconds.
    good.remove(200)
    assert evaluate_training_window(samples(good), 0.02)["success_s"] == 11.02
    good.remove(400)
    assert evaluate_training_window(samples(good), 0.02)["success_s"] is None


def test_tilt_profile_still_matches_training_configuration():
    from mjlab_microduck.tasks.microduck_roll_env_cfg import make_microduck_v610_roll_env_cfg
    cfg = make_microduck_v610_roll_env_cfg()
    params = cfg.events["set_ground_state"].params
    assert params["prone_z_min"] == 0.06
    assert params["prone_z_max"] == 0.10
    assert params["tilt_aware_z"] is True
    assert cfg.rewards["v63_recovery"].params["ang_vel_max"] == 0.20
    assert cfg.rewards["v63_recovery"].params["neck_joint_indices"] == [5, 6, 7, 8]


def test_regression_gate_cannot_hide_lost_direction_in_total_score():
    from copy import deepcopy
    from diagnose_recovery_training import regression_reasons

    base = {"stand": {"valid_fraction": 1.0}, "angles": {"bands": {
        "3-5deg": {"families": {"face_up": {"passed": 4}, "side": {"passed": 0}}}
    }}}
    changed = deepcopy(base)
    changed["angles"]["bands"]["3-5deg"]["families"]["face_up"]["passed"] = 3
    changed["angles"]["bands"]["3-5deg"]["families"]["side"]["passed"] = 4
    assert regression_reasons(base, changed) == ["3-5deg/face_up: fewer recovery successes"]
    assert regression_reasons(base, base) == []


def test_v6_frontier_uses_real_reset_quaternions_and_preserves_original_cfg():
    from types import SimpleNamespace
    import torch
    from diagnose_recovery_training import reset_counts
    from mjlab_microduck.tasks import mdp
    from mjlab_microduck.tasks.microduck_roll_env_cfg import (
        apply_faceup_frontier_resets, make_microduck_v610_roll_env_cfg,
    )

    cfg = make_microduck_v610_roll_env_cfg()
    apply_faceup_frontier_resets(cfg)
    params = cfg.events["set_ground_state"].params
    assert params["prone_orientation_bands"] == cfg.curriculum["ground_state_mix"].params["param_stages"][0]["params"]["prone_orientation_bands"]
    assert "prone_orientation_bands" not in make_microduck_v610_roll_env_cfg().events["set_ground_state"].params
    n = 8192
    class Scene(dict):
        pass
    scene = Scene(robot=SimpleNamespace(find_joints=lambda _: (list(range(14)), []),
        data=SimpleNamespace(joint_pos_limits=torch.tensor([-2., 2.]).expand(n, 14, 2))))
    scene.env_origins = torch.zeros(n, 3)
    data = SimpleNamespace(qpos=torch.zeros(n, 21), qvel=torch.zeros(n, 20))
    env = SimpleNamespace(device="cpu", scene=scene, sim=SimpleNamespace(data=data))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        mdp.set_random_v6_standup_state(env, torch.arange(n), **{**params, "track_v62_episode_type": False})
    counts = reset_counts(data.qpos[:, 3:7])
    targets = {"standing": 0.5, "rear_21_22p5": 0.25, "rear_20_21": 1/16,
               "front_3_15": 1/16, "side_3_15": 1/16, "rear_3_15": 1/16}
    assert counts["other"] == 0
    for name, share in targets.items():
        assert abs(counts[name]/n - share) < 0.025
    print("observed reset counts", counts)


def test_new_recovery_cannot_hide_a_lost_21_degree_start_or_a_failed_holdout_seed():
    from copy import deepcopy
    from diagnose_recovery_training import frontier_passes, regression_reasons
    base = {"stand": {"valid_fraction": 1., "pass": True}, "angles": {"bands": {}, "pass": True,
            "faceup_boundary": {s: {"passed": v} for s, v in zip(("67", "68", "69", "70"), (4, 4, 0, 0))}}}
    result = deepcopy(base)
    groups = result["angles"]["faceup_boundary"]
    groups["69"]["passed"] = 8
    groups["70"]["passed"] = 5
    assert not frontier_passes(base, result)
    groups["70"]["passed"] = 6
    assert frontier_passes(base, result)
    groups["67"]["passed"] = 3
    assert not frontier_passes(base, result)
    assert regression_reasons(base, result) == ["21deg/seed67: fewer recovery successes"]


def test_fine_retention_checks_case_identity_even_when_totals_match():
    from copy import deepcopy
    from diagnose_recovery_training import frontier_passes, regression_reasons
    from validate_faceup_frontier_replay import ANGLES, SEEDS
    cases = [dict(index=i, yaw_rad=0.1*i, floor_height_m=0.08,
                  initial_height_m=0.11, **{"pass": i == 0}) for i in range(2)]
    ladder = {"degrees": {str(a): {str(s): {"passed": 1, "cases": deepcopy(cases)} for s in SEEDS}
                          for a in ANGLES}, "protocol": "training", "replay_observation": "projected_gravity",
              "seeds": list(SEEDS), "cases_per_seed": 2}
    base = {"stand": {"valid_fraction": 1., "pass": True}, "angles": {"bands": {}, "pass": True,
            "faceup_boundary": {s: {"passed": v} for s, v in zip(("67", "68", "69", "70"), (4, 4, 0, 0))}},
            "retention": ladder}
    candidate = deepcopy(base)
    assert not frontier_passes(base, candidate)
    at_22 = candidate["retention"]["degrees"]["22.0"]["71"]
    at_22["cases"][1]["pass"] = True
    at_22["passed"] = 2
    assert frontier_passes(base, candidate)
    old = candidate["retention"]["degrees"]["21.5"]["71"]["cases"]
    old[0]["pass"], old[1]["pass"] = False, True
    assert not frontier_passes(base, candidate)
    assert regression_reasons(base, candidate) == ["21–21.75deg: 1 previously successful starting poses lost"]
    candidate["retention"]["replay_reset"] = "independent_bam"
    with pytest.raises(ValueError, match="Replay resets differ"):
        regression_reasons(base, candidate)


def test_fixed_retention_uses_the_same_63_starts_even_when_host_baseline_differs():
    from copy import deepcopy
    from validate_faceup_frontier_replay import PROTECTED_ANGLES, SEEDS, protected_start_score

    degrees = {str(a): {str(s): {"cases": [
        {"index": i, "yaw_rad": 0.1*i, "floor_height_m": 0.08, "initial_height_m": 0.11,
         "pass": (a, s, i) != (21.75, 71, 4)} for i in range(8)]} for s in SEEDS} for a in PROTECTED_ANGLES}
    original = {"degrees": degrees, "protected_count": 63, "seeds": list(SEEDS),
                "protocol": "training", "replay_observation": "projected_gravity",
                "replay_reset": "independent_bam", "cases_per_seed": 8}
    cloud = deepcopy(original)
    group = cloud["degrees"]["21.75"]["71"]["cases"]
    group[4]["pass"], group[5]["pass"] = True, False
    group[5]["initial_height_m"] += 1e-15
    assert protected_start_score(original, cloud) == {
        "total": 63, "passed": 62, "lost": [{"angle_deg": 21.75, "seed": 71, "index": 5}]}
    group[5]["initial_height_m"] += 1e-5
    with pytest.raises(ValueError, match="Unpaired"):
        protected_start_score(original, cloud)


@pytest.mark.parametrize("std_type", ["scalar", "log"])
def test_initial_exploration_scales_sample_deviations_and_preserves_deterministic_actions(std_type):
    from types import SimpleNamespace
    import torch
    from rsl_rl.modules.distribution import GaussianDistribution
    from diagnose_recovery_training import scale_initial_action_std

    dist = GaussianDistribution(14, init_std=0.2, std_type=std_type)
    mean = torch.linspace(-0.5, 0.5, 14).unsqueeze(0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        dist.update(mean)
        deviation = dist.sample() - mean
        param = next(dist.parameters())
        record = scale_initial_action_std(SimpleNamespace(distribution=dist), 0.1)
        torch.manual_seed(42)
        dist.update(mean)
        torch.testing.assert_close(dist.sample() - mean, deviation * 0.1)
    torch.testing.assert_close(dist.deterministic_output(mean), mean)
    assert next(dist.parameters()) is param and param.requires_grad
    assert record["mean_after"] == pytest.approx(0.02)


@pytest.mark.parametrize("violation", ["yaw", "linear_speed", "angular_speed"])
def test_strict_snapshot_catches_conditions_legacy_missed(monkeypatch, violation):
    import mujoco
    import validate_standup_replay as replay_module
    from infer_policy import DEFAULT_POSE

    replay = replay_module.StandupReplay.__new__(replay_module.StandupReplay)
    repo = Path(__file__).resolve().parents[1]
    replay.model = mujoco.MjModel.from_xml_path(str(repo / replay_module.MICRODUCK_XML))
    replay.data = mujoco.MjData(replay.model)
    replay.trunk_body_id = replay_module._body_id(replay.model, "trunk_base")
    replay.floor_geom_id = 0
    replay.left_foot_geom_id, replay.right_foot_geom_id = 1, 2
    replay.head_geom_ids = {3}
    replay.trunk_qvel_adr = 0
    names = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")
    replay.head_joint_qpos = [int(replay.model.jnt_qposadr[mujoco.mj_name2id(
        replay.model, mujoco.mjtObj.mjOBJ_JOINT, name)]) for name in names]
    replay.neck_pitch_qpos, replay.head_pitch_qpos = replay.head_joint_qpos[:2]
    replay.data.qpos[2] = 0.125
    replay.data.qpos[replay.head_joint_qpos] = DEFAULT_POSE[5:9]
    monkeypatch.setattr(replay_module, "_contacts_floor", lambda data, floor, geoms: 3 not in geoms)
    mujoco.mj_forward(replay.model, replay.data)
    assert replay._snapshot()["training_valid"]
    if violation == "yaw":
        replay.data.qpos[replay.head_joint_qpos[2]] += 0.6
    elif violation == "linear_speed":
        replay.data.qvel[0] = 0.09
    else:
        replay.data.qvel[3] = 0.21
    mujoco.mj_forward(replay.model, replay.data)
    snapshot = replay._snapshot()
    assert snapshot["valid"]
    assert not snapshot["training_valid"]
