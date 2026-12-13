import math
from types import SimpleNamespace

import torch

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_standup_env_cfg import (
    ALLDIR_GROUND_STATE_STAGES,
    MicroduckStandUpAllDirRlCfg,
    make_microduck_standup_alldir_env_cfg,
)


def _quat_pitch_deg(deg: float) -> list[float]:
    rad = math.radians(deg)
    return [math.cos(rad / 2.0), 0.0, math.sin(rad / 2.0), 0.0]


def test_standup_alldir_cfg_invariants():
    cfg = make_microduck_standup_alldir_env_cfg()
    assert cfg.episode_length_s == 8.0

    # 61D obs contract preserved (all 3 command slots present)
    actor_terms = cfg.observations["actor"].terms
    for key in ("command", "head_command", "body_command"):
        assert key in actor_terms

    # Body-pose distraction removed; core stand attractors kept at full weight
    assert "body_pose_tracking" not in cfg.rewards
    for cur in (
        "body_pose_tracking_weight",
        "body_pose_range",
        "height_stand_sharp_weight",
        "upright_sharp_weight",
        "standing_composite_weight",
        "head_pose_range",
    ):
        assert cur not in cfg.curriculum
    assert cfg.rewards["standing_composite"].weight == 3.75
    assert cfg.rewards["upright_sharp"].weight == 1.5
    assert cfg.rewards["height_stand_sharp"].weight == 1.0

    # Head contact sensor + tripod-breaker & upright progress + level head wired with valid signs
    sensor_names = {s.name for s in cfg.scene.sensors}
    assert "head_ground_contact" in sensor_names
    assert "feet_ground_contact" in sensor_names
    assert cfg.rewards["head_tripod_contact"].weight < 0
    assert cfg.rewards["head_near_standing_contact"].weight < 0
    assert cfg.rewards["pose_stand_legs"].func is microduck_mdp.pose_target_match_head_clear
    assert cfg.rewards["pose_stand_legs"].weight == 1.5
    assert cfg.rewards["upright_progress"].weight > 0
    assert cfg.rewards["level_head_standing"].weight > 0

    # Motion-blockers softened & action_rate delayed past initial discovery
    assert cfg.rewards["body_ang_vel"].weight == -0.025
    ar_stages = cfg.curriculum["action_rate_weight"].params["weight_stages"]
    assert ar_stages[0]["weight"] == -0.05
    assert ar_stages[-1]["weight"] == -0.60
    assert ar_stages[-1]["step"] == 3500 * 24

    # Stage 0 locks in standing+sitting bootstrap (80%); Stage 1 (iter 500) opens all 4 ground directions
    stages = cfg.curriculum["ground_state_mix"].params["param_stages"]
    stage0 = stages[0]["params"]
    stage1 = stages[1]["params"]
    assert stage0 == ALLDIR_GROUND_STATE_STAGES[0]["params"]
    assert stage0["standing_prob"] + stage0["sitting_prob"] == 0.80
    assert stages[1]["step"] == 500 * 24
    assert stage1["prone_prob"] == 0.60
    assert stage1["face_down_prob"] > 0 and stage1["side_prob"] > 0
    assert 1.0 - stage1["face_down_prob"] - stage1["side_prob"] > 0

    # Exact-zero head/body command probability for deployment idle parity
    assert cfg.commands["head_pose"].zero_command_prob == 0.50
    assert cfg.commands["body_pose"].zero_command_prob == 0.50
    assert MicroduckStandUpAllDirRlCfg.algorithm.entropy_coef == 0.01


def test_pose_target_match_head_clear_zeros_head_contact_envs(monkeypatch):
    monkeypatch.setattr(
        microduck_mdp,
        "pose_target_match",
        lambda env, **kwargs: torch.tensor([0.9, 0.8, 0.7]),
    )
    head_found = torch.tensor([[0.0], [1.0], [0.0]])
    env = SimpleNamespace(
        num_envs=3,
        device=torch.device("cpu"),
        scene=SimpleNamespace(
            sensors={"head_ground_contact": SimpleNamespace(data=SimpleNamespace(found=head_found))}
        ),
    )
    val = microduck_mdp.pose_target_match_head_clear(env)
    assert torch.allclose(val, torch.tensor([0.9, 0.0, 0.7]))


def test_head_tripod_contact_cost_targets_30_and_63_deg_not_flat_or_standing():
    # 5 synthetic envs:
    #   0: upright standing (tilt=0°, head=0, both feet=1) -> cost 0
    #   1: face-down tripod (tilt=30°, head=1, both feet=1) -> cost 1
    #   2: face-up/side tripod (tilt=63°, head=1, both feet=1) -> cost 1
    #   3: flat lying/rolling (tilt=90°, head=1, both feet=1) -> cost 0
    #   4: tilted with only one foot (tilt=45°, head=1, one foot=1) -> cost 0
    quats = torch.tensor(
        [
            _quat_pitch_deg(0.0),
            _quat_pitch_deg(30.0),
            _quat_pitch_deg(63.0),
            _quat_pitch_deg(90.0),
            _quat_pitch_deg(45.0),
        ],
        dtype=torch.float32,
    )
    head_found = torch.tensor([[0.0], [1.0], [1.0], [1.0], [1.0]])
    feet_found = torch.tensor(
        [
            [1.0, 1.0],
            [1.0, 1.0],
            [1.0, 1.0],
            [1.0, 1.0],
            [1.0, 0.0],
        ]
    )
    robot = SimpleNamespace(data=SimpleNamespace(root_link_quat_w=quats))
    sensors = {
        "head_ground_contact": SimpleNamespace(data=SimpleNamespace(found=head_found)),
        "feet_ground_contact": SimpleNamespace(data=SimpleNamespace(found=feet_found)),
    }
    scene = SimpleNamespace(sensors=sensors)
    scene_dict = {"robot": robot}

    class _Scene:
        def __init__(self):
            self.sensors = sensors

        def __getitem__(self, key):
            return scene_dict[key]

    env = SimpleNamespace(num_envs=5, device=torch.device("cpu"), scene=_Scene())
    cost = microduck_mdp.head_tripod_contact_cost(env)
    assert cost.tolist() == [0.0, 1.0, 1.0, 0.0, 0.0]


def test_standup_alldir_registered_with_symmetry():
    from mjlab.tasks.registry import list_tasks

    assert "Mjlab-StandUp-AllDir-Flat-MicroDuck" in list_tasks()
    assert MicroduckStandUpAllDirRlCfg.experiment_name == "microduck_stand_alldir"
    assert MicroduckStandUpAllDirRlCfg.run_name == "microduck_stand_alldir"
    sym = MicroduckStandUpAllDirRlCfg.algorithm.symmetry_cfg
    assert isinstance(sym, dict)
    assert sym["use_mirror_loss"] is True
    assert sym["mirror_loss_coeff"] == 0.5
