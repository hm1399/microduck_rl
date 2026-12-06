"""Learn a reactive three-action recovery from fast trajectories and finish with a level head."""
import math

import torch
from rsl_rl.models import MLPModel
from torch import nn
from torch.nn import functional as F

from mjlab_microduck.tasks.ground_imitation import GroundImitationPpo


def smooth_gate(value):
    fraction = value.clamp(0., 1.)
    return fraction.square() * (3. - 2. * fraction)


class LevelRecoveryMLP(nn.Module):
    def __init__(self, original, normalizer):
        super().__init__()
        self.base = original.requires_grad_(False)
        self.learned = nn.Sequential(nn.Linear(48, 96), nn.ELU(), nn.Linear(96, 64), nn.ELU(), nn.Linear(64, 4))
        self.poses = nn.Parameter(torch.zeros(3, 14))
        self.register_buffer("raw_mean", normalizer._mean[0, :48].clone())
        self.register_buffer("raw_scale", normalizer._std[0, :48].clone() + normalizer.eps)
        self.register_buffer("feature_mean", torch.zeros(48))
        self.register_buffer("feature_scale", torch.ones(48))
        self.register_buffer("head_target", torch.zeros(4))
        self.register_buffer("fitted", torch.tensor(0.))

    def logits(self, raw):
        return self.learned(((raw - self.feature_mean) / self.feature_scale).clamp(-10., 10.))

    @torch.no_grad()
    def fit_targets(self, observations, actions, phase_rows, head):
        # Each motion contributes equally to the feature scales despite the long terminal stand.
        subset = torch.cat([observations[rows[::max(1, len(rows)//1024)], :48] for rows in phase_rows])
        self.feature_mean.copy_(subset.mean(0))
        self.feature_scale.copy_(subset.std(0, unbiased=False).clamp_min(.04))
        self.poses.copy_(torch.stack([actions[phase_rows[i]].mean(0) for i in (1, 2, 3)]))
        self.head_target.copy_(head)
        self.fitted.fill_(1.)

    def forward(self, normalized):
        raw = normalized[..., :48] * self.raw_scale + self.raw_mean
        base = self.base(normalized)
        probability = (self.logits(raw) * 3.).softmax(-1)
        guided = probability[..., :1] * base + probability[..., 1:] @ self.poses
        cosine = -raw[..., 5:6] / raw[..., 3:6].norm(dim=-1, keepdim=True).clamp_min(1e-6)
        c23, c25 = math.cos(math.radians(23)), math.cos(math.radians(25))
        recovery = self.fitted * smooth_gate((c23 - cosine) / (c23 - c25))
        action = base + recovery * (guided - base)
        c1, c4 = math.cos(math.radians(1)), math.cos(math.radians(4))
        quiet = self.fitted * smooth_gate((cosine-c4)/(c1-c4)) * smooth_gate((.8-raw[..., :3].norm(dim=-1, keepdim=True))/.68)
        head = action[..., 5:9] + quiet * (self.head_target - action[..., 5:9])
        return torch.cat((action[..., :5], head, action[..., 9:]), -1)


class LevelRecoveryActor(MLPModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.obs_dim != 61 or not self.obs_normalization:
            raise ValueError("Requires the 61D original actor and its frozen normalizer")
        self.mlp = LevelRecoveryMLP(self.mlp, self.obs_normalizer)

    def update_normalization(self, obs):
        pass

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if "mlp.raw_mean" not in state_dict:
            if "mlp.0.weight" not in state_dict:
                raise ValueError("Warm start with original v6 or resume with a native level-recovery checkpoint")
            merged = self.state_dict()
            for name, value in state_dict.items():
                merged["mlp.base." + name[4:] if name.startswith("mlp.") else name] = value
            merged["mlp.raw_mean"] = state_dict["obs_normalizer._mean"][0,:48]
            merged["mlp.raw_scale"] = state_dict["obs_normalizer._std"][0,:48] + self.obs_normalizer.eps
            merged["mlp.fitted"] = torch.zeros_like(merged["mlp.fitted"])
            state_dict = merged
        return super().load_state_dict(state_dict, strict=strict, assign=assign)


class LevelImitationPpo(GroundImitationPpo):
    """PPO receives only autonomous rollouts. Behaviour cloning fits transitions from measured state."""
    def __init__(self, *args, demonstration_file=None, **kwargs):
        import numpy as np
        super().__init__(*args, demonstration_file=demonstration_file, **kwargs)
        if demonstration_file:
            with np.load(demonstration_file, allow_pickle=False) as bank:
                head = bank["level_target"]
                phase = bank["phase"].astype(np.int64)
            if head.shape != (4,) or not np.isfinite(head).all():
                raise ValueError("Missing four measured head targets")
            self.level_target = torch.as_tensor(head, dtype=torch.float32, device=self.device)
            # Include both sides of each transition. Repeating the previous action alone misses these.
            changes = np.flatnonzero(np.diff(phase)) + 1
            around = np.unique(np.clip(changes[:, None] + np.arange(-3,4), 0, len(phase)-1))
            self.transitions = torch.as_tensor(around, device=self.device)
            self.labels = torch.as_tensor(np.where((phase>=1) & (phase<=3), phase, 0), device=self.device)

    def update(self):
        from rsl_rl.algorithms import PPO
        stats = PPO.update(self)
        model = self.actor.mlp
        first = not bool(model.fitted)
        if first:
            model.fit_targets(self.demo_obs, self.demo_actions, self.phase_indices, self.level_target)
        losses = []
        for _ in range(600 if first else self.imitation_steps):
            rows = torch.cat([indices[torch.randint(len(indices), (32,), device=self.device)] for indices in self.phase_indices]
                             + [self.transitions[torch.randint(len(self.transitions), (128,), device=self.device)]])
            logits = model.logits(self.demo_obs[rows,:48])
            loss = F.cross_entropy(logits, self.labels[rows])
            self.imitation_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.learned.parameters(), self.max_grad_norm, error_if_nonfinite=True)
            self.imitation_optimizer.step()
            losses.append(loss.detach())
        return {**stats, "motion_class_loss": torch.stack(losses).mean().item()}
