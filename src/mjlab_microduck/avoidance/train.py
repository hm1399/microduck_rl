"""Single Colab experiment. CPU mode is reserved for short preflight and replay tests."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import time

import torch

from . import DIM, EXPERIMENT, SIGNATURE, TASK
from .environment import Course, PREPARE, WEIGHTS
from .policy import bodies, fingerprint
from .ppo import PPO, RECIPE, STEPS, require, seed_all


@torch.no_grad()
def prepare(env):
    x = env.observe()
    for _ in range(PREPARE):
        x, _, done, s = env.step(torch.zeros((env.n, 3), device=env.device), auto_reset=False)
        require(not done.any() and not s["executed"].any(), "Unsafe or moving preparation")
    require((env.body.rest >= 10).all() and not env.tick.any(), "Invalid start")
    return x


TRACE_COLUMNS = ("held_ticks", "limit_ticks", "travel_m", "limit_m", "rest_ticks",
                 "arrived_before", "waiting", "yaw", "vx", "vy", "turn",
                 "sent_vx", "sent_vy", "sent_turn", "distance", "min_clearance", "rejected",
                 "body_x", "body_y", "body_z", "world_vx", "world_vy", "world_vz",
                 "omega_x", "omega_y", "omega_z", "both_feet", "step_travel_m",
                 "lag_0", "lag_1", "lag_2", "lag_3", "gyro_delay", "gravity_delay",
                 "walked_before", "interrupted_before", "requested_vx", "approach")


def save_failure(path, agent, count, seed, events, inputs, history):
    """Forensics only. No optimizer, RNG resume state or checkpoint-compatible filename."""
    records = []
    trace = torch.stack(history)
    for event in events:
        i, t = event["row"], event["tick"]
        records.append(dict(event=event, observation=inputs[i].cpu().clone(),
                            trace=trace[:t+1, i].cpu().clone()))
    data = dict(kind="avoidance-development-failure", update=count, seed=seed,
                config=agent.config, signature=SIGNATURE, lower=agent.body_id,
                actor=agent.actor.state_dict(), columns=TRACE_COLUMNS, records=records)
    pending = path.with_suffix(".pending")
    path.parent.mkdir(exist_ok=True, parents=True)
    with pending.open("xb") as stream:
        torch.save(data, stream)
    pending.replace(path)


@torch.no_grad()
def check_course(agent, count, seed, check_env, *, failure_path=None, smoke_replay=False):
    """Run the full incident suite once on the smoke GPU, without advancing its curriculum."""
    if smoke_replay:
        require(count == 5, "Unexpected smoke update")
    stage = len(RECIPE["stages"])-1 if smoke_replay else agent.curriculum.stage
    width = RECIPE["stages"][stage]
    evaluation_seed = seed + 100000 + (900 if smoke_replay else count)
    device = agent.device
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device == "cuda" else []):
        if smoke_replay and check_env is None:
            # Update 900 reuses the plant built for the first check. Re-seed
            # after construction so setup draws cannot offset the evaluation.
            check_env = Course(160, device, seed+100000+RECIPE["check"], agent.lower)
        torch.manual_seed(evaluation_seed)
        if check_env is None:
            check_env = Course(160, device, evaluation_seed, agent.lower)
        e = check_env
        layout = (e.indices // 20) % width
        e.reset(e.indices, layouts=layout, clean=True)
        obs = prepare(e)
        active = e.indices < width*20
        successes = torch.zeros_like(active)
        unsafe = torch.zeros_like(active)
        first = torch.full_like(e.indices, -1)
        causes = torch.zeros((len(active), 6), device=device, dtype=torch.bool)
        history = []
        options = {} if failure_path is None else {"audit": True}
        if failure_path is not None:
            first_input = torch.zeros_like(obs)
        for tick in range(1601):
            proposal = agent.actor(obs)
            previous = obs
            obs, _, ending, s = e.step(proposal, **options)
            successes |= active & s["complete"]
            hit = active & (s["danger"] | s["fault"])
            if failure_path is not None:
                first_input = torch.where((hit & ~unsafe)[:, None], previous, first_input)
                history.append(torch.cat((s["braking"], proposal, s["executed"], s["distance"][:, None],
                                          s["cleared"][:, None], s["rejected"][:, None],
                                          s["body_trace"]), dim=1))
            first[hit & ~unsafe] = tick
            causes |= active[:, None] & s["risks"]
            unsafe |= hit
            active &= ~ending
            if not active.any():
                break
        require(not active.any(), "Missing end of evaluation")
        scores = successes[:width*20].reshape(width, 10, 2).sum(1).flatten().tolist()
        title = (f"smoke_replay update={count} seed={evaluation_seed}" if smoke_replay
                 else f"development update={count}")
        print(f"[avoidance] {title} stage={stage} groups={scores} unsafe={int(unsafe.sum())}",
              flush=True)
        if unsafe.any():
            names = ("body", "boundary", "clearance", "reset", "braking", "fault")
            events = []
            for i in unsafe.nonzero().flatten().tolist():
                reasons = [k for k, hit in zip(names, causes[i].tolist(), strict=True) if hit]
                event = dict(update=count, row=i, layout=int(layout[i]), latency=bool(e.body.late[i]),
                             tick=int(first[i]), causes=reasons)
                if history:
                    values = history[event["tick"]][i].tolist()
                    event["at_failure"] = dict(zip(TRACE_COLUMNS, values, strict=True))
                events.append(event)
                print("[avoidance] unsafe", json.dumps(event), flush=True)
            if failure_path is not None:
                try:
                    save_failure(failure_path, agent, count, evaluation_seed, events, first_input, history)
                except (OSError, RuntimeError) as exc:
                    print(f"[avoidance] diagnostic write failed: {type(exc).__name__}", flush=True)
        if smoke_replay:
            require(not unsafe.any() and min(scores) >= 8, "Incident smoke replay failed")
        else:
            agent.curriculum.record(count, scores, bool(unsafe.any()))
        return check_env


def report(agent, data, loss, seconds, total, mean_dt):
    def scalar(x):
        return float(x.float().mean())

    done = data["done"]
    counts = data["raw"].mean((0, 1)).tolist()
    mean_length = scalar(data["length"][done]) if done.any() else scalar(data["length"][-1])
    score = scalar(data["reward"].sum(0))
    stats = dict(update=agent.next, elapsed_s=seconds, obs=DIM, action=3, physics=STEPS*4,
                 control=STEPS, course=asdict(agent.curriculum), ppo=loss, n=int(done.sum()),
                 completed=int(data["complete"].sum()), danger=int(data["danger"].sum()),
                 blocked=int(data["rejected"].sum()), timed_out=int(data["timed_out"].sum()),
                 protocol_wait=int(data["pending"].sum()),
                 protocol_veto=int((data["pending"] & data["rejected"]).sum()),
                 permit_labels=int(data["allowed"].sum()), block_labels=int(data["measured_block"].sum()),
                 pending_ticks=int(data["pending"].sum()),
                 faults=int(data["fault"].sum()), advanced_m=scalar(data["distance"][-1]),
                 max_actual=float(data["executed"].abs().max()),
                 nonzero=int(data["executed"][:, :, 0].gt(0.).sum()),
                 terms=dict(zip(WEIGHTS, counts, strict=True)),
                 scaled={name: weight*val for (name, weight), val in zip(WEIGHTS.items(), counts, strict=True)},
                 peak_bytes=torch.cuda.max_memory_allocated() if agent.device == "cuda" else 0)
    print("Learning iteration", f"{agent.next-1}/{total}")
    print("[avoidance] metrics", json.dumps(stats, allow_nan=False))
    print(f"Mean reward: {score:.7f}\nMean episode length: {mean_length:.4f}")
    print("Episode_Termination/nan_state: 0.0000")
    print("ETA:", round((total-agent.next)*mean_dt), "s", flush=True)


def train(args, segment):
    start = time.monotonic()
    require(not os.environ.get("MICRODUCK_WARM_START"), "No body warm start for avoidance")
    previous = segment.get("previous")
    total = int(segment.get("total", args.iterations))
    first = 0 if previous is None else int(previous)+1
    split = int(segment.get("split_after", 0))
    deadline = float(segment.get("deadline", 1.e20))
    require(0 < args.iterations <= total and first+args.iterations == total and 0 <= split < total
            and start < deadline and args.count >= 2 and args.count % 2 == 0,
            "Invalid training schedule")
    device = args.device
    if device == "cpu":
        require(args.count <= 16 and total <= 5, "CPU is for short controlled tests only")
        torch.set_num_threads(1)
    else:
        require(torch.cuda.is_available(), "Required GPU unavailable")
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if segment:
        require(not Path(segment["receipt"]).exists(), "Old pause receipt")
    cfg = dict(task=TASK, count=args.count, seed=args.seed, total=total,
               commit=os.environ.get("SOURCE_COMMIT", "cpu-preflight"))
    resume = previous is not None
    require(resume == bool(args.load) and (resume or not args.load_run), "Ambiguous resume")
    seed_all(args.seed)
    frozen = bodies(args.models).to(device)
    agent = PPO(cfg, frozen, device)
    print(f"[avoidance] task={TASK} device={device} upper={DIM}->3 lower=61->14 "
          f"frozen={agent.body_id} initialized={agent.initial} max_delta={[f.error for f in frozen]}",
          flush=True)
    if resume:
        require(bool(re.fullmatch(r"[a-zA-Z0-9_-]+", args.load_run)) and args.load == f"model_{previous}.pt",
                "Wrong previous run")
        folder = args.output / EXPERIMENT / args.load_run
        agent.restore(folder / args.load, previous)
    else:
        folder = args.output / EXPERIMENT / time.strftime("%Y-%m-%d_%H-%M-%S_"+EXPERIMENT)
        folder.mkdir(parents=True, exist_ok=False)
    # Initial and resumed work start from a verified HOME in new simulator state.
    # Resume reinstates the training RNG after plant creation (mjlab also seeds internally).
    cpu_state = torch.get_rng_state()
    gpu_state = torch.cuda.get_rng_state() if device == "cuda" else None
    env = Course(args.count, device, args.seed, frozen)
    torch.set_rng_state(cpu_state)
    if gpu_state is not None:
        torch.cuda.set_rng_state(gpu_state)
    env.stages = agent.curriculum.stage
    env.reset(env.indices)
    obs = prepare(env)
    print("[avoidance] prepared", args.count, "stable bodies in", round(time.monotonic()-start, 2),
          "s", flush=True)
    began = last_save = time.monotonic()
    diagnostic = (Path(segment["receipt"]).parent if segment else folder) / "avoidance_failure.bin"
    dev = None
    for index in range(first, total):
        tick = time.monotonic()
        obs, data = agent.rollout(env, obs)
        require(not (data["danger"] & (data["length"] <= 0)).any(), "Invalid reset")
        if total == 5:
            require(not (data["danger"].any() or data["fault"].any()), "Smoke safety violation")
        loss = agent.update(data)
        require(agent.next == index+1, "Iteration discontinuity")
        if total == 5 and agent.next == 5 and device == "cuda":
            check_course(agent, agent.next, args.seed, None, failure_path=diagnostic, smoke_replay=True)
        if agent.next % RECIPE["check"] == 0:
            dev = check_course(agent, agent.next, args.seed, dev, failure_path=diagnostic)
            env.stages = agent.curriculum.stage
        if index == first or agent.next % 100 == 0 or agent.next == total:
            require(fingerprint(frozen) == agent.body_id and fingerprint(agent.actor) != agent.initial,
                    "Invalid trainable state")
        now = time.monotonic()
        pause = agent.next < total and (now >= deadline or agent.next == split)
        if index == first or pause or agent.next == total or agent.next % 100 == 0 or now-last_save >= 300:
            path = folder / f"model_{index}.pt"
            require(not path.exists(), "Checkpoint would overwrite an existing update")
            agent.snapshot(path, data)
            last_save = now
        report(agent, data, loss, now-tick, total, (now-began)/(agent.next-first))
        if pause:
            receipt = Path(segment["receipt"])
            receipt.parent.mkdir(parents=True, exist_ok=True)
            with receipt.open("x") as stream:
                json.dump(dict(step=agent.next, checkpoint=str(path.resolve()),
                               common_step_counter=agent.next*STEPS, num_steps_per_env=STEPS), stream)
            print(f"[segment] paused after {agent.next} of {total} updates", flush=True)
            return
    print(f"[avoidance] frozen_end={fingerprint(frozen)} steps={total*STEPS}", flush=True)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=(TASK,))
    p.add_argument("--env.scene.num-envs", dest="count", type=int, required=True)
    p.add_argument("--agent.max_iterations", dest="iterations", type=int, required=True)
    p.add_argument("--agent.seed", dest="seed", type=int, required=True)
    p.add_argument("--agent.logger", choices=("tensorboard",))
    p.add_argument("--agent.resume", dest="resume", choices=("True",))
    p.add_argument("--agent.load_run", dest="load_run")
    p.add_argument("--agent.load_checkpoint", dest="load")
    p.add_argument("--models", type=Path, default=Path("build/avoidance-bodies"))
    p.add_argument("--output", type=Path, default=Path("logs/rsl_rl"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = p.parse_args(argv)
    require(bool(a.load) == bool(a.load_run) == bool(a.resume), "Invalid resume CLI")
    return a


if __name__ == "__main__":
    train(parse(), json.loads(os.environ.get("MICRODUCK_TRAINING_SEGMENT", "{}")))
