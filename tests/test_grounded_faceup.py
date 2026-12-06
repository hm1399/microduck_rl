import math

import torch
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.ground_imitation import GroundedActor
from mjlab_microduck.tasks.microduck_roll_env_cfg import MicroduckV612RollRlCfg, make_microduck_v612_roll_env_cfg


def test_grounded_recipe_uses_measured_starts_and_non_linear_timing():
    recipe = make_microduck_v612_roll_env_cfg()
    assert recipe.events["set_ground_state"].func is mdp.reset_settled_faceup
    assert "ground_state_mix" not in recipe.curriculum
    assert "v62_push_once" not in recipe.events
    assert recipe.rewards["recovery_time"].params["timing_target_s"] == 3.0
    assert recipe.rewards["standing_duration"].func is mdp.standing_duration_score
    assert MicroduckV612RollRlCfg.actor.class_name.endswith(".GroundedActor")
    assert MicroduckV612RollRlCfg.num_steps_per_env == 600
    assert MicroduckV612RollRlCfg.max_iterations == 64


def test_original_and_native_actor_checkpoints_preserve_upright_actions_and_export():
    rows = torch.randn(3, 61)
    for i, angle in enumerate((22., 24., 26.)):
        rad = math.radians(angle)
        rows[i, 3:6] = torch.tensor([math.sin(rad), 0., -math.cos(rad)])
    obs = TensorDict({"actor": rows}, batch_size=[3])
    cfg = dict(obs=obs, obs_groups={"actor": ["actor"]}, obs_set="actor", output_dim=14,
               hidden_dims=[16], obs_normalization=True)
    original, policy = MLPModel(**cfg), GroundedActor(**cfg)
    original.update_normalization(TensorDict({"actor": torch.randn(24, 61)}, batch_size=[24]))
    policy.load_state_dict(original.state_dict())
    base = original(obs).detach()
    torch.testing.assert_close(policy(obs), base)
    policy.update_normalization(obs)
    assert torch.equal(policy.obs_normalizer._mean, original.obs_normalizer._mean)
    assert all(not p.requires_grad for p in policy.mlp.base.parameters())
    with torch.no_grad():
        policy.mlp.learned[-1].bias.add_(2)
    result = policy(obs)
    torch.testing.assert_close(result[0], base[0], rtol=0, atol=0)
    assert torch.all((result[1] - base[1] > 0) & (result[1] - base[1] < 2))
    torch.testing.assert_close(result[2], base[2] + 2)
    torch.testing.assert_close(policy.as_onnx(verbose=False)(rows), result)
    restored = GroundedActor(**cfg)
    restored.load_state_dict(policy.state_dict())
    torch.testing.assert_close(restored(obs), result)
