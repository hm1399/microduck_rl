"""Independent checks of an exported proposal in the real lower-loop simulator on Colab CPU."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import DIM
from .environment import Course
from .export import load_session, verify
from .policy import Avoidance, bodies, fingerprint
from .ppo import read_checkpoint, require, seed_all
from .train import prepare


@torch.no_grad()
def closed_loop(models, checkpoint, path, output):
    seed_all(240129)
    torch.set_num_threads(1)
    check = verify(path, checkpoint)
    actor = Avoidance().eval()
    saved = read_checkpoint(checkpoint)
    actor.load_state_dict(saved["policy"])
    lower = bodies(models)
    require(fingerprint(lower) == saved["lower"], "Frozen policy digest")
    data = Course(6, "cpu", 240129, lower)
    data.reset(data.indices, layouts=torch.tensor([0, 0, 5, 5, 6, 7]), clean=True)
    obs = prepare(data)
    session = load_session(path)
    records = []
    error = 0.
    for t in range(195):
        if t == 95:
            data.cancelled[:2] = True
            obs = data.observe()
        held = obs.clone()
        before = actor(held)
        # Neither side of a world-state substitution is a network input.
        old = [v.clone() for v in (data.wall, data.layout, data.enter)]
        data.wall.add_(20.)
        data.layout.zero_()
        data.enter.add_(7.)
        again = actor(data.observe())
        for v, source in zip((data.wall, data.layout, data.enter), old, strict=True):
            v.copy_(source)
        require(torch.equal(before, again) and torch.equal(held, data.observe()), "Privileged inputs")
        actual = torch.from_numpy(np.concatenate([
            session.run(None, {"observation": v})[0] for v in obs.numpy().reshape(-1, 1, DIM)]))
        error = max(error, float((actual-before).abs().max()))
        obs, reward, done, step = data.step(actual, auto_reset=False)
        require(not step["danger"].any() and not step["fault"].any(), "Unsafe closed-loop transition")
        require(not step["executed"][2:4].any() and (t < 95 or not step["executed"][:2].any()),
                "Cancel or blocked release")
        records.append(torch.cat((before, actual, step["executed"], data.body.d.qpos[:, :3],
                                  data.body.rest[:, None], reward[:, None]), dim=1).numpy())
    require(error <= 1.e-5 and fingerprint(lower) == saved["lower"], "Closed-loop mismatch")
    trace = np.asarray(records)
    require((trace[:, :2, 6] > 0.).any(0).all(), "No actual drive in open cases")
    require((trace[-1, :2, 12] >= 50).all(), "Missing post-cancellation stability")
    np.savez_compressed(output, trace=trace)
    return dict(**check, closed_rows=len(trace)*data.n, closed_error=error,
                max_x=trace[:, :, 9].max(0).tolist(), last_rest=trace[-1, :, 12].tolist(),
                body_unchanged=True)


def verify_split(folder):
    def get(sub, i):
        path, = (folder/sub).rglob(f"model_{i}.pt")
        return read_checkpoint(path)
    a, b, c, d, resumed = get("whole", 0), get("whole", 4), get("split", 0), get("split", 1), get("split", 4)
    require(all(r["config"] == a["config"] and r["lower"] == a["lower"] for r in (b, c, d, resumed)),
            "Input configuration changed")
    require(all(torch.equal(a["policy"][k], c["policy"][k]) for k in a["policy"]), "Start differs")
    for current in (a, b, c, d, resumed):
        require(current["course"] == a["course"], "Unexpected curriculum")
    require(not torch.equal(a["policy"]["actor.weight"], b["policy"]["actor.weight"]),
            "Actor parameters unchanged")
    require(not torch.equal(a["policy"]["stop_odds.weight"], b["policy"]["stop_odds.weight"]),
            "Stop odds did not update")
    diff = float((b["policy"]["actor.weight"] - resumed["policy"]["actor.weight"]).abs().max())
    return dict(indices=[a["iter"], d["iter"], resumed["iter"]],
                optimizer_states=len(d["optimizer"]["state"]), next_from=d["iter"]+1,
                trained_observations=int(b["policy"]["norm.count"]),
                same_first=True, simulator_reset=True, max_actor_difference=diff)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--export", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = {}
    weight = args.checkpoint
    if not weight:
        result["resume"] = verify_split(args.folder)
        print(result, flush=True)
        weight, = (args.folder/"whole").rglob("model_4.pt")
    result["export"] = closed_loop(args.models, weight, args.export, args.output.with_suffix(".npz"))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result, flush=True)
