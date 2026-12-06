"""PPO on independent grounded rollouts plus supervised updates on recorded actions."""
from copy import deepcopy
from dataclasses import dataclass
import math

import numpy as np
import torch
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg


class GroundRecoveryMLP(torch.nn.Module):
    """Protect the original actor near upright, blending by measured torso tilt."""

    balance_deg = 23.0
    recovery_deg = 25.0

    def __init__(self, original, normalizer):
        super().__init__()
        self.learned = deepcopy(original)
        self.base = original.requires_grad_(False)
        self.balance_cos = math.cos(math.radians(self.balance_deg))
        self.recovery_cos = math.cos(math.radians(self.recovery_deg))
        self.register_buffer("gravity_mean", normalizer._mean[0, 3:6].clone())
        self.register_buffer("gravity_scale", normalizer._std[0, 3:6].clone() + normalizer.eps)

    def forward(self, observations):
        gravity = observations[..., 3:6] * self.gravity_scale + self.gravity_mean
        cosine = -gravity[..., 2:3] / gravity.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        w = ((self.balance_cos - cosine) / (self.balance_cos - self.recovery_cos)).clamp(0, 1)
        w = w.square() * (3 - 2 * w)
        base = self.base(observations)
        return base + w * (self.learned(observations) - base)


class GroundedActor(MLPModel):
    """A single exportable policy. Deployment uses only the usual 61 observations."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.obs_dim != 61 or not self.obs_normalization:
            raise ValueError("Ground recovery requires the original 61 normalized observations")
        self.mlp = GroundRecoveryMLP(self.mlp, self.obs_normalizer)

    def update_normalization(self, obs):
        # Both branches share the original v6 coordinate system throughout training.
        pass

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if "mlp.gravity_mean" not in state_dict:
            converted = {k: v for k, v in state_dict.items() if not k.startswith("mlp.")}
            for key, value in state_dict.items():
                if key.startswith("mlp."):
                    converted["mlp.base." + key[4:]] = converted["mlp.learned." + key[4:]] = value
            converted["mlp.gravity_mean"] = state_dict["obs_normalizer._mean"][0, 3:6]
            converted["mlp.gravity_scale"] = state_dict["obs_normalizer._std"][0, 3:6] + self.obs_normalizer.eps
            state_dict = converted
        return super().load_state_dict(state_dict, strict=strict, assign=assign)


@dataclass
class GroundImitationCfg(PpoWithSymmetryCfg):
    class_name: str = "mjlab_microduck.tasks.ground_imitation.GroundImitationPpo"
    demonstration_file: str | None = None
    imitation_steps: int = 96
    imitation_lr: float = 1e-4


class GroundImitationPpo(PPO):
    def __init__(self, *args, demonstration_file=None, imitation_steps=96, imitation_lr=1e-4, **kwargs):
        super().__init__(*args, **kwargs)
        self.imitation_steps = imitation_steps
        self.imitation_optimizer = torch.optim.Adam(self.actor.mlp.learned.parameters(), lr=imitation_lr)
        self.phase_indices = []
        if demonstration_file:
            with np.load(demonstration_file, allow_pickle=False) as bank:
                obs, actions, phase = (bank[key] for key in ("obs", "action", "phase"))
            if (obs.shape != (len(phase), 61) or actions.shape != (len(phase), 14)
                    or phase.ndim != 1 or set(np.unique(phase)) != set(range(7))
                    or not np.isfinite(obs).all() or not np.isfinite(actions).all()):
                raise ValueError("Invalid demonstration observations, actions or phase labels")
            self.demo_obs = torch.as_tensor(obs, device=self.device)
            self.demo_actions = torch.as_tensor(actions, device=self.device)
            self.phase_indices = [torch.as_tensor(np.flatnonzero(phase == i), device=self.device) for i in range(7)]
        if len(self.actor.obs_groups) != 1:
            raise ValueError("Expected one packed actor observation group")

    def update(self):
        if not self.phase_indices:
            raise ValueError("Training requires the collected ground_demonstrations.npz")
        stats = super().update()
        losses = []
        # Half the batch teaches recovery, half reproduces the original actor on separate old starts.
        # Equal weighting of the six recovery phases keeps a short leg motion visible beside the 5 s hold.
        for _ in range(self.imitation_steps):
            rows = torch.cat([indices[torch.randint(len(indices), (32 if i < 6 else 192,), device=self.device)]
                              for i, indices in enumerate(self.phase_indices)])
            obs = TensorDict({self.actor.obs_groups[0]: self.demo_obs[rows]}, batch_size=[len(rows)])
            error = (self.actor(obs) - self.demo_actions[rows]).square().mean(dim=1)
            loss = error.mean()
            self.imitation_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.mlp.learned.parameters(), self.max_grad_norm, error_if_nonfinite=True)
            self.imitation_optimizer.step()
            losses.append(torch.stack([error[:192].mean(), error[192:].mean()]).detach())
        demo, rehearsal = torch.stack(losses).mean(dim=0).tolist()
        return {**stats, "demo_action_mse": demo, "old_action_mse": rehearsal}

    def save(self):
        return {**super().save(), "imitation_optimizer_state_dict": self.imitation_optimizer.state_dict()}

    def load(self, loaded_dict, load_cfg, strict):
        restore = super().load(loaded_dict, load_cfg, strict)
        if (load_cfg is None or load_cfg.get("optimizer")) and "imitation_optimizer_state_dict" in loaded_dict:
            self.imitation_optimizer.load_state_dict(loaded_dict["imitation_optimizer_state_dict"])
        return restore
