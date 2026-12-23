"""Integration check on a Colab GPU after collecting the walking bank."""
import os
from pathlib import Path

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import mjlab_microduck.tasks  # noqa: F401


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA runtime")
@pytest.mark.parametrize("task", ["Mjlab-Run-Handoff-Flat-MicroDuck", "Mjlab-Run-Line-Flat-MicroDuck"])
def test_mixed_takeovers_on_gpu(task):
    if not Path(os.environ.get("MICRODUCK_WALK_BANK", "build/walk_starts.npz")).is_file():
        pytest.skip("collect_walk_starts.py must run first")
    cfg = load_env_cfg(task)
    cfg.scene.num_envs = 64
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    try:
        obs, _ = env.reset(seed=42)
        cmd = env.command_manager.get_term("twist")
        sides = cmd.start_side.clone()
        moving = sides >= 0
        assert set(sides.tolist()) == {-1, 0, 1}
        assert obs["actor"].shape == (64, 61)
        assert obs["critic"].shape == (64, 76)
        assert torch.isfinite(obs["actor"]).all() and torch.isfinite(obs["critic"]).all()
        assert (obs["actor"][moving, 48] == 0.5).all()
        assert not obs["actor"][moving, 49:51].any()
        assert not obs["actor"][~moving, 34:48].any()
        assert (obs["actor"][moving, 34:48].norm(dim=1) > 0).all()
        torch.testing.assert_close(obs["actor"][:, 34:48], env.action_manager.action)
        assert (env.scene["robot"].data.root_link_lin_vel_b[moving, 0] > .075).all()
        print("Handoff reset counts (ordinary, right, left)", torch.bincount(sides + 1).tolist())
        # The recorder and auto-reset paths both perform partial resets.
        saved = env.action_manager.action[32:].clone()
        env.reset(env_ids=torch.arange(32, device=env.device))
        torch.testing.assert_close(env.action_manager.action[32:], saved)
        torch.testing.assert_close(cmd.start_side[32:], sides[32:])
    finally:
        env.close()
