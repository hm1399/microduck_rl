"""Discrete PPO with explicit sampled, proposed and physically executed actions."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.distributions import Categorical

from . import DIM, SIGNATURE, WEIGHTS
from .policy import Avoidance, fingerprint

STEPS = 24
RECIPE = dict(steps=STEPS, gamma=.995, gae=.95, clip=.2, entropy=.005,
              epochs=4, minibatches=4, lr=.0003, losses=WEIGHTS, version=5, decision_weight=.05,
              stages=[1, 3, 6, 8], check=100, consecutive=2, neutral_protocol_wait=True)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def decision_loss(logits, allowed, measured_block):
    """Predict stop vs total move mass only for decisions with direct evidence.

    Protocol waits, settling, cancelled commands and stale frames carry no
    label. The safety gate still has the final say on every physical step.
    """
    move = torch.logsumexp(logits[:, 1:], dim=-1) - logits[:, 0]
    target = allowed.to(logits.dtype)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(move, target, reduction="none")
    return torch.where(allowed | measured_block, loss, 0.).mean()


def recipe_id():
    return hashlib.sha256(json.dumps([SIGNATURE, RECIPE], sort_keys=True).encode()).hexdigest()


@dataclass
class Curriculum:
    stage: int = 0
    streak: int = 0
    last: int = 0

    def record(self, completed, scores, danger):
        width = RECIPE["stages"][self.stage]
        require(completed == self.last + RECIPE["check"] and len(scores) == 2*width
                and all(0 <= x <= 10 for x in scores), "Incomplete development check")
        self.last = completed
        require(not danger, "Unsafe deterministic development check")
        require(sum(scores) > 0, "No completed tasks in deterministic development check")
        self.streak = self.streak+1 if min(scores) >= 8 else 0
        if self.streak >= RECIPE["consecutive"] and self.stage < 3:
            self.stage += 1
            self.streak = 0


def seal(course, index):
    return hashlib.sha256(json.dumps([asdict(course), index, recipe_id()], sort_keys=True).encode()).hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def returns(rewards, values, ends, bootstrap):
    diff = torch.zeros_like(bootstrap)
    advantages = torch.empty_like(rewards)
    for t in reversed(range(len(rewards))):
        gamma = RECIPE["gamma"]*(~ends[t]).float()
        diff = rewards[t]+gamma*bootstrap-values[t]+gamma*RECIPE["gae"]*diff
        advantages[t] = diff
        bootstrap = values[t]
    return advantages, advantages+values


class PPO:
    def __init__(self, config, lower, device):
        self.config, self.lower, self.device = config.copy(), lower, device
        self.actor = Avoidance().to(device)
        self.optimizer = torch.optim.Adam(self.actor.parameters(), lr=RECIPE["lr"])
        self.body_id = fingerprint(lower)
        self.initial = fingerprint(self.actor)
        self.next = 0
        self.curriculum = Curriculum()
        require(not list(lower.parameters()) and not lower.training, "Expected frozen lower policies")

    @torch.no_grad()
    def rollout(self, env, obs):
        records = []
        for _ in range(STEPS):
            logits, value = self.actor.evaluate(obs)
            dist = Categorical(logits=logits)
            sampled = dist.sample()
            raw_log_prob = dist.log_prob(sampled)
            correction = self.actor.proposal(obs, sampled)
            following, reward, done, state = env.step(correction)
            records.append(dict(obs=obs, action=sampled, log_prob=raw_log_prob,
                                proposal=correction, value=value, reward=reward, done=done, **state))
            obs = following
        data = {key: torch.stack([r[key] for r in records]) for key in records[0]}
        _, last = self.actor.evaluate(obs)
        data["advantage"], data["target"] = returns(data["reward"], data["value"], data["done"], last)
        return obs, data

    def update(self, data):
        flat = {k: v.flatten(0, 1) for k, v in data.items()}
        n = len(flat["obs"])
        require(n == STEPS*self.config["count"] and n % RECIPE["minibatches"] == 0, "Wrong rollout")
        adv = flat["advantage"]
        adv = (adv-adv.mean())/(adv.std(correction=0)+1e-6)
        losses = []
        for _ in range(RECIPE["epochs"]):
            perm = torch.randperm(n, device=self.device)
            for idx in perm.chunk(RECIPE["minibatches"]):
                logits, value = self.actor.evaluate(flat["obs"][idx])
                dist = Categorical(logits=logits)
                # Never pass the gate's replacement action to the PPO objective.
                log_ratio = dist.log_prob(flat["action"][idx])-flat["log_prob"][idx]
                ratio, a = log_ratio.exp(), adv[idx]
                clipped = ratio.clamp(1.-RECIPE["clip"], 1.+RECIPE["clip"])
                pg = -torch.minimum(ratio*a, clipped*a).mean()
                critic = (value-flat["target"][idx]).square().mean()
                entropy = dist.entropy().mean()
                evidence = decision_loss(logits, flat["allowed"][idx], flat["measured_block"][idx])
                loss = (pg + .5*critic - RECIPE["entropy"]*entropy
                        + RECIPE["decision_weight"]*evidence)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), .8, error_if_nonfinite=True)
                self.optimizer.step()
                losses.append(torch.stack((pg.detach(), critic.detach(), entropy.detach(), norm, evidence.detach())))
        self.actor.norm.accumulate(flat["obs"])
        result = torch.stack(losses).mean(0)
        require(torch.isfinite(result).all() and torch.isfinite(self.actor.norm.var).all(),
                "Nonfinite upper state")
        self.next += 1
        return result.cpu().tolist()

    def snapshot(self, path, data):
        check = fingerprint(self.lower)
        require(check == self.body_id, "A frozen body changed")
        count = self.next * STEPS * self.config["count"]
        require(int(self.actor.norm.count) == count and self.optimizer.state, "Incomplete progress")
        # Keep the entire last rollout's action/command trace, and real inputs for export checks.
        trace = {k: v.cpu() for k, v in data.items() if k in (
            "action", "log_prob", "proposal", "executed", "distance", "travel", "rejected",
            "danger", "done", "layout", "reward", "raw", "length", "profile", "support",
            "pending", "allowed", "measured_block", "launch_state", "speed_state")}
        obs = data["obs"].flatten(0, 1)
        take = torch.linspace(0, len(obs)-1, 128, device=obs.device).long()
        state = dict(iter=self.next-1, common_step_counter=self.next*STEPS, config=self.config,
                     signature=SIGNATURE, recipe=recipe_id(), lower=check, initial=self.initial,
                     policy=self.actor.state_dict(), optimizer=self.optimizer.state_dict(),
                     course=asdict(self.curriculum), seal=seal(self.curriculum, self.next),
                     rng=torch.get_rng_state(), device_rng=(torch.cuda.get_rng_state()
                                                            if self.device.startswith("cuda") else None),
                     samples=obs[take].cpu(), trace=trace, physical=data["physical"].flatten(0, 1)[take].cpu())
        temporary = path.with_name("."+path.name+".pending")
        torch.save(state, temporary)
        temporary.replace(path)
        print(f"[avoidance] saved {path.name} next={self.next} observations={count} lower={check}", flush=True)

    def restore(self, path, expected):
        state = read_checkpoint(path, self.config, expected)
        require(state["lower"] == self.body_id and state["initial"] == self.initial,
                "Lower or initial policy differs")
        self.actor.load_state_dict(state["policy"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.curriculum = Curriculum(**state["course"])
        self.next = expected+1
        torch.set_rng_state(state["rng"])
        if self.device.startswith("cuda"):
            require(state["device_rng"] is not None, "Missing device state")
            torch.cuda.set_rng_state(state["device_rng"])
        print(f"[avoidance] resume next={self.next} curriculum={self.curriculum.stage} "
              "optimizer_restored=True simulation_reset=True", flush=True)


def read_checkpoint(path, config=None, expected=None):
    path = Path(path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    require("kind" not in state, "A diagnostic is not a training checkpoint")
    i = state["iter"]
    require(isinstance(i, int) and i >= 0 and path.name == f"model_{i}.pt"
            and (expected is None or expected == i), "Bad checkpoint iteration")
    require(state["recipe"] == recipe_id() and state["signature"] == SIGNATURE
            and (config is None or config == state["config"]), "Different task inputs")
    count = (i+1)*STEPS*state["config"]["count"]
    require(state["common_step_counter"] == (i+1)*STEPS
            and int(state["policy"]["norm.count"]) == count, "Missing steps")
    require(state["samples"].shape == (128, DIM) and state["physical"].shape == (128, 61)
            and torch.isfinite(state["samples"]).all() and torch.isfinite(state["physical"]).all(),
            "Invalid samples")
    c = Curriculum(**state["course"])
    require(c.stage in range(4) and c.last == (i+1)//100*100 and c.streak >= 0
            and state["seal"] == seal(c, i+1), "Curriculum mismatch")
    optim = state["optimizer"]
    require(len(optim["state"]) == len(optim["param_groups"][0]["params"]) > 0
            and all(int(v["step"]) == (i+1)*RECIPE["epochs"]*RECIPE["minibatches"]
                    for v in optim["state"].values()), "Incomplete optimizer")
    for record in (state["policy"], state["trace"], *optim["state"].values()):
        require(all(torch.isfinite(v).all() for v in record.values() if torch.is_tensor(v)),
                "Nonfinite checkpoint")
    require((state["policy"]["norm.var"] >= 0).all(), "Bad normalization variance")
    return state
