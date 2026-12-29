"""PPO learns an absolute, discrete velocity proposal. Only the safety gate can release it."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from mjlab_microduck.skill_contract import check_session
from . import BODIES, DIM, LAUNCH_TICKS, MAX_AGE, SHAPE, SIGNATURE, in_bend, in_path, launch_right


def fingerprint(module):
    shape = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        value = tensor.detach().contiguous().cpu().numpy()
        shape.update(f"{name}:{value.shape}:{value.dtype}".encode())
        shape.update(value.tobytes())
    return shape.hexdigest()


class FrozenBody(nn.Module):
    """Read the original normalized ONNX layers as immutable buffers, validated against ORT."""

    def __init__(self, directory: Path, name: str):
        super().__init__()
        path = directory / name / "policy.onnx"
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != BODIES[name]:
            raise ValueError(f"Unexpected {name} export")
        cfg = ort.SessionOptions()
        cfg.intra_op_num_threads = cfg.inter_op_num_threads = 1
        sess = ort.InferenceSession(raw, cfg, providers=["CPUExecutionProvider"])
        check_session(sess, name, path)
        graph = onnx.load_model_from_string(raw).graph
        tensors = {t.name: torch.from_numpy(onnx.numpy_helper.to_array(t).copy()) for t in graph.initializer}
        if [n.op_type for n in graph.node] != ["Sub", "Div", "Gemm", "Elu", "Gemm",
                                             "Elu", "Gemm", "Elu", "Gemm"]:
            raise ValueError("Unrecognized frozen body graph")
        self.register_buffer("mean", tensors[graph.node[0].input[1]])
        self.register_buffer("scale", tensors[graph.node[1].input[1]])
        for k, layer in enumerate(graph.node[2::2]):
            if not any(a.name == "transB" and a.i == 1 for a in layer.attribute):
                raise ValueError("Unexpected linear layer")
            self.register_buffer(f"weight{k}", tensors[layer.input[1]])
            self.register_buffer(f"bias{k}", tensors[layer.input[2]])
        # Use realistic magnitudes, including a constant command and two stationary frames.
        rng = np.random.default_rng(150)
        cases = rng.standard_normal((128, 61)).astype(np.float32)
        cases[:2] = 0.
        cases[:, 5] = -1.
        cases[:, 6:20] *= .1
        cases[:, 34:48] *= .1
        cases[:, 48:] = 0.
        cases[1::2, 48] = .20
        cases[1::4, 50] = .30
        cases[2::4, 50] = -.30
        key = sess.get_inputs()[0].name
        expected = np.concatenate([sess.run(None, {key: a[None]})[0] for a in cases])
        result = self(torch.from_numpy(cases)).numpy()
        self.error = float(np.max(np.abs(expected-result)))
        if not np.isfinite(self.error) or self.error > 1e-5:
            raise ValueError(f"{name} disagrees with ONNX by {self.error}")
        self.eval()

    def forward(self, obs):
        x = (obs - self.mean) / self.scale
        for k in range(4):
            x = nn.functional.linear(x, getattr(self, f"weight{k}"), getattr(self, f"bias{k}"))
            if k < 3:
                x = nn.functional.elu(x)
        return x


def bodies(root: Path):
    return nn.ModuleList(FrozenBody(root, name) for name in BODIES).eval()


class Normalize(nn.Module):
    """Update only between rollouts. Inactive channels cannot amplify a constant into an infinity."""

    def __init__(self):
        super().__init__()
        self.register_buffer("count", torch.zeros((), dtype=torch.int64))
        self.register_buffer("mean", torch.zeros(DIM))
        self.register_buffer("var", torch.ones(DIM))

    @torch.no_grad()
    def accumulate(self, batch):
        n = batch.shape[0]
        var, mean = torch.var_mean(batch, dim=0, correction=0)
        delta = mean - self.mean
        self.count.add_(n)
        w = n / self.count.float()
        self.mean.add_(delta * w)
        self.var.copy_((1-w)*self.var + w*var + w*(1-w)*delta.square())

    def forward(self, x):
        return ((x - self.mean) / (self.var + .0025).sqrt()).clamp(-6, 6)


def corridor_features(x):
    """Twelve binary measurements, independent of the scene, gate and PPO labels."""
    frames = x[:, :960].reshape(-1, 3, 5, 64)
    distance, hit, empty, up, side = frames.unbind(2)
    valid = (hit == 1.) & (distance > 0.) & (distance <= 4.) & (empty == 0.)
    known = valid | ((empty == 1.) & (distance == 0.) & (hit == 0.))
    horizon = up.abs() < .14
    covered = (known & horizon).reshape(-1, 3, 8, 8).any(2).all(2)
    usable = (covered & torch.isfinite(frames).all(3).all(2)
              & (up.abs() <= 1.).all(-1) & (side.abs() <= 1.).all(-1)
              & ~(valid & (distance < .09)).any(-1))
    # Previous frames are history, never independent authority to move.
    ages = x[:, 960:963]
    # A 15 Hz sensor delivers a frame every 65 or 70 ms. Never discard
    # the third frame just because it is too old to be the current frame.
    limits = x.new_tensor([MAX_AGE, MAX_AGE+70, MAX_AGE+140]) / 1000.
    usable = usable & (ages >= 0.) & (ages < limits)
    toward = valid & horizon & in_path(distance, up, side, x[:, -5, None, None])
    near = (toward & (distance <= 1.)).any(-1)
    buffer = (toward & (distance <= 1.2)).any(-1)
    return torch.stack((usable & near, usable & buffer & ~near,
                        usable & ~buffer, ~usable), dim=-1).flatten(1).to(x.dtype)


class Avoidance(nn.Module):
    """Only range and body features are accepted. Class log probabilities refer to RAW choices."""

    def __init__(self):
        super().__init__()
        self.norm = Normalize()
        self.cnn = nn.Sequential(nn.Conv2d(15, 12, 3, padding=1), nn.ELU(),
                                 nn.Conv2d(12, 12, 3, stride=2, padding=1), nn.ELU(), nn.Flatten())
        self.encoder = nn.Sequential(nn.Linear(12*4*4 + DIM-960, 96), nn.ELU(),
                                     nn.Linear(96, 64), nn.ELU())
        self.actor = nn.Linear(64, 3)
        self.stop_odds = nn.Linear(12, 1, bias=False)
        self.value = nn.Linear(64, 1)
        offset = SIGNATURE["adjustment_rad"]
        self.register_buffer("adjustment", torch.tensor([0., 0., -offset, offset]))
        nn.init.orthogonal_(self.actor.weight, gain=.02)
        # Learn the odds of stopping separately from the conditional approach.
        # Initial odds use the newest measured frame only. All 12 weights train.
        with torch.no_grad():
            self.actor.bias.copy_(torch.tensor([.75, 0., 0.]))
            self.stop_odds.weight.zero_()
            self.stop_odds.weight[0, :4] = torch.tensor([4., 2., -4., 4.])

    def evaluate(self, x):
        z = self.norm(x)
        image = z[:, :960].reshape(-1, SHAPE[0]*SHAPE[1], 8, 8)
        hidden = self.encoder(torch.cat((self.cnn(image), z[:, 960:]), -1))
        stop = self.stop_odds(corridor_features(x))
        moves = self.actor(hidden).log_softmax(dim=-1)
        return torch.cat((stop, moves), -1), self.value(hidden).squeeze(-1)

    def proposal(self, x, action):
        # The gate supplies a remembered, three-frame range vote and integrated gyro.
        # The learner can stop or select the center, inner or outer approach.
        route, initial, yaw = x[:, -5], x[:, -4], x[:, -3]
        delta = route + route.sign() * self.adjustment[action] - yaw
        arc = torch.where(delta.abs() > .095, .30 * delta.sign(), 0.)
        straight = torch.where(initial > .5, 0., (-1.5 * yaw).clamp(-.30, .30))
        steering = torch.where(route != 0., arc, straight)
        start = x[:, -2] < LAUNCH_TICKS
        side = torch.where(launch_right(route, initial > .5, yaw), -.12, .12)
        speed = torch.where(in_bend(route, yaw, x[:, -2]), SIGNATURE["bend_speed_m_s"], .20)
        speed = torch.minimum(speed, x[:, -6].clamp_min(0.))
        proposal = torch.stack((speed, torch.where(start, side, 0.),
                                torch.where(start, 0., steering)), -1)
        # An all-zero request is never converted into a movement or a lateral start.
        enabled = (x[:, -6] > 0.) & (action != 0) & torch.isfinite(x).all(-1)
        return torch.where(enabled[:, None], proposal, torch.zeros_like(proposal))

    def forward(self, x):
        logits, _ = self.evaluate(x)
        # Several labels can request exactly the same velocity, especially at launch.
        # PPO still samples a raw label and stores its own log probability.
        choices = torch.stack([self.proposal(x, torch.full_like(logits[:, 0], k, dtype=torch.long))
                               for k in range(len(SIGNATURE["actions"]))], dim=1)
        identical = (choices[:, :, None] == choices[:, None, :]).all(-1)
        mass = (identical * logits.softmax(-1)[:, None, :]).sum(-1)
        # Index zero is stop, so a tie cannot turn a stop into motion.
        selected = mass.argmax(dim=1, keepdim=True)
        return choices.gather(1, selected[:, :, None].expand(-1, 1, 3)).squeeze(1)
