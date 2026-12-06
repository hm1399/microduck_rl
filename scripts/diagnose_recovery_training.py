#!/usr/bin/env python3
"""Bounded warm-start experiment with pre-update export and replay regression gates.

The default retention gate stops on regression. A trend segment instead queues
independent CPU replays of every export while PPO keeps training on the GPU.
CPU is supported for diagnosis; CPU throughput is not a GPU benchmark.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import torch


def regression_reasons(baseline: dict, current: dict) -> list[str]:
    reasons = []
    if current["stand"]["valid_fraction"] + 1e-12 < baseline["stand"]["valid_fraction"]:
        reasons.append("strict standing valid fraction decreased")
    for band, values in baseline["angles"]["bands"].items():
        for family, score in values["families"].items():
            if current["angles"]["bands"][band]["families"][family]["passed"] < score["passed"]:
                reasons.append(f"{band}/{family}: fewer recovery successes")
    if baseline["stand"].get("pass") and not current["stand"]["pass"]:
        reasons.append("strict standing no longer passes")
    for seed in ("67", "68"):
        previous = baseline["angles"].get("faceup_boundary", {}).get(seed)
        if previous and current["angles"]["faceup_boundary"][seed]["passed"] < previous["passed"]:
            reasons.append(f"21deg/seed{seed}: fewer recovery successes")
    if "retention" in baseline:
        from validate_faceup_frontier_replay import lost_retention_cases
        lost = lost_retention_cases(baseline["retention"], current["retention"])
        if lost:
            reasons.append(f"21–21.75deg: {len(lost)} previously successful starting poses lost")
    return reasons


def frontier_passes(baseline: dict, current: dict) -> bool:
    previous = baseline["angles"]["faceup_boundary"]
    boundary = current["angles"]["faceup_boundary"]
    if "retention" in baseline:
        def at_22(report):
            return sum(group["passed"] for group in report["retention"]["degrees"]["22.0"].values())
        return (current["stand"]["pass"] and current["angles"]["pass"]
                and all(boundary[s]["passed"] == 4 for s in ("67", "68"))
                and not regression_reasons(baseline, current) and at_22(current) > at_22(baseline))
    return (current["stand"]["pass"] and current["angles"]["pass"]
            and all(boundary[s]["passed"] == 4 for s in ("67", "68"))
            and all(boundary[s]["passed"] >= 6 and boundary[s]["passed"] > previous[s]["passed"]
                    for s in ("69", "70")))


def reset_counts(quat: torch.Tensor) -> dict:
    """Count actual initialized trunk orientations before the first rollout."""
    w, x, y, z = quat.detach().cpu().unbind(1)
    pitch = 2 * (w*y - x*z)
    roll = 2 * (w*x + y*z)
    tilt = torch.rad2deg(torch.acos((1 - 2*(x*x + y*y)).clamp(-1, 1)))
    standing = tilt < 0.1
    low = (tilt >= 2.99) & (tilt <= 15.01)
    side = roll.abs() > pitch.abs()
    groups = {
        "standing": standing, "front_3_15": low & ~side & (pitch > 0),
        "rear_3_15": low & ~side & (pitch < 0), "side_3_15": low & side,
        "rear_20_21": ~side & (pitch < 0) & (tilt >= 19.999) & (tilt < 21),
        "rear_21_22p5": ~side & (pitch < 0) & (tilt >= 21) & (tilt <= 22.501),
    }
    counts = {name: int(mask.sum()) for name, mask in groups.items()}
    return {**counts, "other": len(quat) - sum(counts.values()), "total": len(quat)}


def evaluate(policy: Path, out: Path, cases: int, seed: int, frontier: bool = False,
             *, retention: bool = False) -> dict:
    scripts = Path(__file__).resolve().parent
    results = {}
    for name, script, extra in [
        ("stand", "validate_stand_replay.py", []),
        ("angles", "validate_angle_recovery_replay.py",
         ["--bands", "3-5,5-15", "--cases-per-band", str(cases),
          "--seed", str(seed), "--initialization", "tilt-aware", *(["--faceup-boundary"] if frontier else [])]),
    ]:
        target = out / f"{policy.stem}_{name}.json"
        with (out / f"{policy.stem}_{name}.log").open("w") as log:
            proc = subprocess.run(
                [sys.executable, str(scripts / script), "--policy", str(policy),
                 "--protocol", "training", "--json", str(target),
                 *(["--projected-gravity"] if frontier else []), *extra],
                stdout=log, stderr=subprocess.STDOUT, cwd=scripts.parent, timeout=600,
            )
        if proc.returncode not in (0, 1) or not target.exists():
            raise RuntimeError(f"{script} failed; see {policy.stem}_{name}.log")
        results[name] = json.loads(target.read_text())
    if retention:
        from validate_faceup_frontier_replay import evaluate as evaluate_retention
        results["retention"] = evaluate_retention(policy)
        (out / f"{policy.stem}_retention.json").write_text(
            json.dumps(results["retention"], indent=2, allow_nan=False) + "\n"
        )
    return results


def actor_difference(reference: dict, current: dict) -> dict:
    if "mlp.raw_mean" in current and "mlp.raw_mean" not in reference:
        reference = {"mlp.base." + k[4:] if k.startswith("mlp.") else k:v for k,v in reference.items()}
    elif "mlp.gravity_mean" in current and "mlp.gravity_mean" not in reference:
        expected = {k: v for k, v in reference.items() if not k.startswith("mlp.")}
        for key, value in reference.items():
            if key.startswith("mlp."):
                for branch in ("base", "learned"):
                    expected[f"mlp.{branch}.{key[4:]}"] = value
        reference = expected
    return {
        group: max((float((current[k] - v).abs().max())
                    for k, v in reference.items() if k.startswith(group)), default=0.0)
        for group in ("mlp.", "obs_normalizer.", "distribution.")
    }


@torch.no_grad()
def scale_initial_action_std(actor, scale: float) -> dict:
    """Scale the loaded independent Gaussian once, keeping the PPO parameter trainable."""
    from rsl_rl.modules.distribution import GaussianDistribution

    distribution = actor.distribution
    if not isinstance(distribution, GaussianDistribution):
        raise ValueError("Initial exploration scaling requires a state-independent Gaussian")
    if distribution.std_type == "scalar":
        before = distribution.std_param.clone()
        distribution.std_param.mul_(scale)
        after = distribution.std_param
    else:
        before = distribution.log_std_param.exp()
        distribution.log_std_param.add_(float(np.log(scale)))
        after = distribution.log_std_param.exp()
    if not torch.isfinite(after).all() or not (after > 0).all():
        raise ValueError("Invalid per-action standard deviation after warm start")
    torch.testing.assert_close(after, before * scale)
    return {"scale": scale, "before": before.tolist(), "after": after.tolist(),
            "mean_before": before.mean().item(), "mean_after": after.mean().item()}


class RegressionDetected(RuntimeError):
    pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--task", default="v6.10-FaceUpStand")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=None,
                        help="Single-factor intervention: fixed learning rate; omit for original adaptive recipe")
    parser.add_argument("--cases-per-band", type=int)
    parser.add_argument("--steps-per-env", type=int, help="Control steps collected per environment per PPO update")
    parser.add_argument("--check-retention", action="store_true",
                        help="Check old paired starts and the 22-degree target after every update")
    parser.add_argument("--retention-reference", type=Path,
                        help="Use the exact protected starts from a previously verified original-policy replay")
    parser.add_argument("--retention-trend", action="store_true",
                        help="Score every checkpoint, allow temporary regressions, and stop at the segment limit")
    parser.add_argument("--resume-segment", type=Path,
                        help="Continue this same trend recipe from a full post-update segment checkpoint")
    parser.add_argument("--initial-std-scale", type=float, default=1.0,
                        help="Multiply the checkpoint's action standard deviations once before the first rollout")
    parser.add_argument("--ground-demonstrations", type=Path, help="Validated face-up trajectories and v6 rehearsal bank for v6.12")
    parser.add_argument("--previous-policy", type=Path, help="Locked v6.12 round 53 ONNX for v6.13 paired blind comparison")
    parser.add_argument("--ground-holdout-seeds", type=int, nargs=2, default=(63001, 63002),
                        help="Two fresh seeds for paired supines (16 per group for v6.13, otherwise eight)")
    parser.add_argument("--frontier-arm", choices=("control", "candidate"),
                        help="Original v6 comparison with projected gravity and fixed 21°/22.5° acceptance.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    level = args.task == "v6.13-LevelFaceUp"
    grounded = level or args.task == "v6.12-GroundedFaceUp"
    if bool(args.ground_demonstrations) != grounded:
        parser.error("Grounded face-up tasks require --ground-demonstrations and its protected reference")
    if grounded:
        args.check_retention = args.retention_trend = True
        seeds = set(args.ground_holdout_seeds)
        used = {61001,61002,62001,62002}
        if level:
            used.update((63001,63002,64001,64002,71001,71002,71101,71102,71301,71320,72001,72002))
            if not args.previous_policy or not args.previous_policy.is_file():
                parser.error("v6.13 requires the previous independent policy for paired comparison")
        if len(seeds) != 2 or seeds.intersection(used) or min(seeds) < 0:
            parser.error("Choose two distinct holdout seeds independent of training and per-round screening")
    if args.task == "v6.11-FaceUpStand":
        if args.frontier_arm == "control":
            parser.error("the v6.11 reward task uses the mixed starting poses")
        args.frontier_arm = "candidate"
    if args.cases_per_band is None:
        args.cases_per_band = 12 if args.frontier_arm else 4
    if args.iterations < 1 or (not grounded and args.iterations > 50) or min(args.num_envs, args.cases_per_band) < 1:
        parser.error("require positive iterations and environment/case counts (up to 50 for the older diagnostic tasks)")
    if args.learning_rate is not None and not (0 < args.learning_rate <= 1e-3):
        parser.error("learning rate must be in (0, 1e-3]")
    if args.frontier_arm and (args.task not in ("v6.10-FaceUpStand", "v6.11-FaceUpStand") or args.cases_per_band != 12):
        parser.error("the v6 frontier requires a FaceUpStand v6.10/v6.11 task and 12 cases per direction/band")
    if args.check_retention and not (args.frontier_arm or grounded):
        parser.error("--check-retention needs the frontier replay with projected gravity")
    if args.retention_reference and not args.check_retention:
        parser.error("--retention-reference requires --check-retention")
    if args.retention_trend and (not args.retention_reference or not (grounded or args.task == "v6.11-FaceUpStand")):
        parser.error("per-update trend evaluation requires a supported face-up task and its fixed retention reference")
    if args.resume_segment and not args.retention_trend:
        parser.error("--resume-segment requires --retention-trend")
    if not (0 < args.initial_std_scale <= 1):
        parser.error("--initial-std-scale must be in (0, 1]")
    if args.steps_per_env is not None and args.steps_per_env < 1:
        parser.error("--steps-per-env must be positive")
    checkpoint = args.checkpoint.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)  # Never overwrite another experiment.

    import mjlab.tasks  # registers project tasks and its warm-start loader
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.rl.runner import MjlabOnPolicyRunner
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from mjlab_microduck.export import export_runner_policy

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    cfg = load_env_cfg(args.task)
    if args.frontier_arm == "candidate" and args.task == "v6.10-FaceUpStand":
        from mjlab_microduck.tasks.microduck_roll_env_cfg import apply_faceup_frontier_resets
        apply_faceup_frontier_resets(cfg)
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    agent = load_rl_cfg(args.task)
    if grounded:
        bank = args.ground_demonstrations.resolve()
        cfg.events["set_ground_state"].params["bank_path"] = agent.algorithm.demonstration_file = str(bank)
    agent.seed = args.seed
    agent.logger = "tensorboard"
    agent.upload_model = False
    agent.save_interval = 1
    if args.steps_per_env is not None:
        agent.num_steps_per_env = args.steps_per_env
    if args.learning_rate is not None:
        agent.algorithm.learning_rate = args.learning_rate
        agent.algorithm.schedule = "fixed"
    (out / "agent.json").write_text(json.dumps(asdict(agent), indent=2, default=str))
    manifest = {
        "task": args.task, "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "code_dirty": bool(subprocess.check_output(["git", "diff", "--name-only"], text=True).strip()),
        "seed": args.seed, "num_envs": args.num_envs, "max_updates": args.iterations,
        "steps_per_env": agent.num_steps_per_env, "check_retention": args.check_retention,
        "learning_rate": agent.algorithm.learning_rate, "schedule": agent.algorithm.schedule,
        "status": "running", "evaluations": [],
        "note": "model_0 is AFTER one update; before_update is the unmodified loaded actor",
    }
    repo = Path(__file__).resolve().parents[1]
    tracked_sources = [Path(__file__).resolve(), *repo.joinpath("scripts").glob("validate_*replay.py"),
                       repo / "src/mjlab_microduck/export.py",
                       repo / "src/mjlab_microduck/tasks/mdp.py", repo / "src/mjlab_microduck/tasks/__init__.py",
                       repo / "src/mjlab_microduck/tasks/microduck_roll_env_cfg.py",
                       repo / "src/mjlab_microduck/tasks/microduck_standup_env_cfg.py"]
    manifest["source_sha256"] = {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in tracked_sources}
    if grounded:
        for filename in ("ground_imitation.py", "settled_faceup_home.json"):
            path = repo / "src/mjlab_microduck/tasks" / filename
            manifest["source_sha256"][str(path.relative_to(repo))] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest["demonstration_sha256"] = hashlib.sha256(bank.read_bytes()).hexdigest()
        manifest["reset"] = "settled_face_up_takeovers"
        manifest["holdout_seeds"] = list(args.ground_holdout_seeds)
        manifest["replay_observation"] = "projected_gravity"
        from mjlab_microduck.tasks.ground_imitation import GroundRecoveryMLP
        manifest["frozen_balance"] = dict(balance_deg=GroundRecoveryMLP.balance_deg, recovery_deg=GroundRecoveryMLP.recovery_deg,
                                          normalization="frozen_original", num_mini_batches=agent.algorithm.num_mini_batches)
        if level:
            for path in (repo/"scripts/validate_level_recovery.py", repo/"src/mjlab_microduck/tasks/level_recovery.py"):
                manifest["source_sha256"][str(path.relative_to(repo))] = hashlib.sha256(path.read_bytes()).hexdigest()
            manifest["previous_policy_sha256"] = hashlib.sha256(args.previous_policy.read_bytes()).hexdigest()
            manifest["frozen_balance"]["level_head"] = "HOME head after low tilt and angular velocity, v4-calibrated"
    report_path = out / "report.json"
    if args.frontier_arm:
        manifest.update(frontier_arm=args.frontier_arm, reset_parameters=cfg.events["set_ground_state"].params,
                        replay_observation="projected_gravity")
    fixed_reference = None
    if args.retention_reference:
        raw = args.retention_reference.read_bytes()
        fixed_reference = json.loads(raw)
        if fixed_reference["source_checkpoint_sha256"] != manifest["checkpoint_sha256"]:
            raise ValueError("Protected starts are for a different source checkpoint")
        from validate_faceup_frontier_replay import protected_start_score
        protected_start_score(fixed_reference, fixed_reference)
        manifest["retention_reference_sha256"] = hashlib.sha256(raw).hexdigest()

    segment_recipe = {
        "task": args.task, "original_sha256": manifest["checkpoint_sha256"], "seed": args.seed,
        "num_envs": args.num_envs, "steps_per_env": agent.num_steps_per_env, "learning_rate": agent.algorithm.learning_rate,
        "schedule": agent.algorithm.schedule, "initial_std_scale": args.initial_std_scale,
        "roster_sha256": manifest.get("retention_reference_sha256"),
    }
    if args.retention_trend:
        if grounded:
            segment_recipe.update(demonstration_sha256=manifest["demonstration_sha256"],
                                  frozen_balance=manifest["frozen_balance"],
                                  imitation_steps=agent.algorithm.imitation_steps, imitation_lr=agent.algorithm.imitation_lr)
        manifest["segment_recipe"] = segment_recipe

    def write_report():
        tmp = report_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=2, default=str, allow_nan=False) + "\n")
        tmp.replace(report_path)
        if grounded:
            rows = [manifest.get("baseline", {}), *manifest["evaluations"]]
            lines = ["# 已躺稳仰卧起身训练", "", "每例从导出的 ONNX 独立运行，连续站稳 5 秒才通过。", "",
                     "| 更新 | 标准仰卧 | 确认起身（秒） | 站满（秒） | 旧起姿 | 另抽仰卧 |",
                     "|---:|---|---:|---:|---:|---:|"]
            for row in rows:
                if row.get("replay_status") == "complete":
                    s = row["score"]
                    times = ["—" if s[k] is None else f"{s[k]:.2f}" for k in ("confirmed_s", "stood_until_s")]
                    lines.append(f"| {row['updates']} | {'通过' if s['face_up'] else '未通过'} | "
                                 f"{times[0]} | {times[1]} | "
                                 f"{s['protected']['passed']}/63 | {s['variants_passed']}/{s['variants_total']} |")
            dest = out / "training_log.md"
            staging = dest.with_suffix(".tmp")
            staging.write_text("\n".join(lines) + "\n")
            staging.replace(dest)

    write_report()
    env = None
    runner = None
    pool = None
    pending = {}

    def queue_replay(policy, entry):
        from validate_faceup_frontier_replay import score_ground_snapshot, score_trend_snapshot
        score_fn = score_ground_snapshot if grounded else score_trend_snapshot
        if level:
            from validate_level_recovery import score_snapshot as score_fn
        target = out / f"{policy.stem}_trend.json"
        entry["replay_status"] = "queued"
        pending[pool.submit(score_fn, policy, fixed_reference, target)] = entry

    def collect_replays(*, wait=False):
        for future, entry in list(pending.items()):
            if not (wait or future.done()):
                continue
            score = future.result()
            entry.update(replay_status="complete", score=score)
            del pending[future]
            target = (f"settled face-up {int(score['face_up'])}/1, other supines {score['variants_passed']}/{score['variants_total']}"
                      if grounded else f"22deg {score['rear22']['passed']}/{score['rear22']['total']}, "
                      f"90deg {sum(score['ground'].values())}/{len(score['ground'])}")
            print(f"[trend] update {entry['updates']}: retained {score['protected']['passed']}/"
                  f"{score['protected']['total']}, {target}", flush=True)
            write_report()

    try:
        env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=args.device), clip_actions=agent.clip_actions)
        if grounded:
            raw = env.unwrapped
            quat = raw.sim.data.qpos[:, 3:7]
            tilt = torch.rad2deg(torch.acos((1 - 2 * quat[:, 1:3].square().sum(1)).clamp(-1, 1)))
            head = raw.scene.sensors["head_ground_contact"].data.found.reshape(args.num_envs, -1).any(-1)
            v = raw.sim.data.qvel[:, :6]
            manifest["initial_ground"] = dict(count=args.num_envs, head_contact=int(head.sum()),
                tilt_min=float(tilt.min()), tilt_max=float(tilt.max()),
                max_lin_speed=float(v[:, :3].norm(dim=1).max()), max_ang_speed=float(v[:, 3:].norm(dim=1).max()))
            if not head.all() or tilt.min() < 60 or v[:, :3].norm(dim=1).max() > .01 or v[:, 3:].norm(dim=1).max() > .05:
                raise RuntimeError(f"Invalid grounded training starts: {manifest['initial_ground']}")
        if args.frontier_arm:
            manifest["initial_reset_counts"] = reset_counts(env.unwrapped.sim.data.qpos[:, 3:7])
        runner = load_runner_cls(args.task)(env, asdict(agent), str(out / "training"), args.device)
        names = ("MICRODUCK_WARM_START", "MICRODUCK_ACTOR_ONLY_WARM_START")
        previous = {name: os.environ.get(name) for name in names}
        loaded_path = args.resume_segment.resolve() if args.resume_segment else checkpoint
        try:
            for name in names:
                os.environ[name] = "0" if args.resume_segment else "1"
            infos = runner.load(str(loaded_path), map_location=args.device)
            if args.resume_segment:
                if infos.get("faceup_segment_recipe") != segment_recipe:
                    raise ValueError("Checkpoint does not match this trend segment's training recipe")
                # rsl_rl saves the zero-based index of the update just completed,
                # and learn() starts at the supplied index, inclusively.
                runner.current_learning_iteration += 1
                if env.unwrapped.common_step_counter != runner.current_learning_iteration * agent.num_steps_per_env:
                    raise ValueError("Restored curriculum step and update index disagree")
                manifest["resumed_sha256"] = hashlib.sha256(loaded_path.read_bytes()).hexdigest()
                manifest["note"] = "Full same-task resume; starting physics states are reset in a new session"
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
        actor = runner.alg.get_policy()
        source = torch.load(loaded_path, map_location=args.device, weights_only=False)["actor_state_dict"]
        loaded = actor.state_dict()
        manifest["load_difference"] = actor_difference(source, loaded)
        if any(manifest["load_difference"].values()):
            raise RuntimeError("Actor changed during load, before any training")
        if args.initial_std_scale != 1.0 and not args.resume_segment:
            manifest["initial_exploration"] = scale_initial_action_std(actor, args.initial_std_scale)
            manifest["note"] = "before_update contains the original deterministic actor with the recorded initial exploration scale"
        reference = {k: v.detach().clone() for k, v in loaded.items()}
        before = export_runner_policy(runner, out / "before_update.onnx", str(loaded_path))
        # The velocity runner's extra automatic export expects an initialized
        # logger. Save the initial checkpoint through its base implementation;
        # the authoritative export was already written above.
        MjlabOnPolicyRunner.save(runner, str(out / "before_update.pt"))
        # Validate normalized Torch -> ONNX parity on identical actual env observations.
        import onnxruntime as ort
        probe = env.get_observations().to(args.device).clone()
        with torch.inference_mode():
            expected = actor(probe).cpu().numpy()
        probe_array = torch.cat([probe[group] for group in actor.obs_groups], -1).cpu().numpy()
        session = ort.InferenceSession(str(before), providers=["CPUExecutionProvider"])
        actual = np.concatenate([session.run(None, {session.get_inputs()[0].name: row[None]})[0]
                                 for row in probe_array])
        manifest["actor_input_output"] = [int(probe_array.shape[1]), int(actual.shape[1])]
        if manifest["actor_input_output"] != [61, 14]:
            raise RuntimeError("Unexpected actor observation/action dimensions")
        manifest["export_max_abs_error"] = float(np.max(np.abs(expected - actual)))
        manifest["probe_action_rms"] = float(np.sqrt(np.mean(expected ** 2)))
        if not np.allclose(expected, actual, atol=1e-5, rtol=1e-5):
            raise RuntimeError("Normalized Torch/ONNX outputs differ")
        if args.retention_trend:
            pool = ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn"))
            baseline = {"updates": runner.current_learning_iteration}
            queue_replay(before, baseline)
        else:
            baseline = evaluate(before, out, args.cases_per_band, 66, bool(args.frontier_arm),
                                retention=args.check_retention)
            gate_baseline = baseline
            if fixed_reference is not None:
                baseline["protected_starts"] = protected_start_score(fixed_reference, baseline["retention"])
                gate_baseline = {**baseline, "retention": fixed_reference}
        manifest["baseline"] = baseline
        write_report()
        saved_updates = set()
        original_save = runner.save

        def save_and_gate(self, path, infos=None):
            if args.retention_trend:
                infos = {**(infos or {}), "faceup_segment_recipe": segment_recipe}
            original_save(path, infos)
            updates = self.current_learning_iteration + 1
            if updates in saved_updates or not (args.check_retention or updates in (1, args.iterations) or updates % 5 == 0):
                return
            saved_updates.add(updates)
            policy = export_runner_policy(self, out / f"after_{updates:04d}.onnx", str(path))
            if args.retention_trend:
                collect_replays()
                entry = {"updates": updates, "checkpoint": str(path), "policy": policy.name}
                manifest["evaluations"].append(entry)
                queue_replay(policy, entry)
                write_report()
                print(f"[trend] saved update {updates} and queued its replay", flush=True)
                return
            result = evaluate(policy, out, args.cases_per_band, 66, bool(args.frontier_arm),
                              retention=args.check_retention)
            if fixed_reference is not None:
                result["protected_starts"] = protected_start_score(fixed_reference, result["retention"])
            reasons = regression_reasons(gate_baseline, result)
            with torch.inference_mode():
                probe_actions = actor(probe).cpu().numpy()
            manifest["evaluations"].append({
                "updates": updates, "checkpoint": str(path), "replay": result,
                "actor_difference": actor_difference(reference, actor.state_dict()),
                "probe_action_rms": float(np.sqrt(np.mean(probe_actions ** 2))),
                "probe_action_delta_rms": float(np.sqrt(np.mean((probe_actions - expected) ** 2))),
                "regression_reasons": reasons,
                "accepted": (frontier_passes(gate_baseline, result) if args.frontier_arm
                             else result["stand"]["pass"] and result["angles"]["pass"]),
            })
            write_report()
            print(f"[diagnosis] updates={updates}, regression={reasons}", flush=True)
            if reasons:
                raise RegressionDetected("; ".join(reasons))

        runner.save = types.MethodType(save_and_gate, runner)
        runner.learn(args.iterations, init_at_random_ep_len=False)
        collect_replays(wait=True)
        if grounded:
            from validate_faceup_frontier_replay import score_ground_finalists
            original_policy = before
            if args.resume_segment:
                from copy import deepcopy
                current = deepcopy(actor.state_dict())
                actor.load_state_dict(torch.load(checkpoint, map_location=args.device, weights_only=False)["actor_state_dict"])
                original_policy = export_runner_policy(runner, out / "original_v6.onnx", str(checkpoint))
                actor.load_state_dict(current)
            if level:
                from validate_level_recovery import score_finalists
                manifest["selection"] = score_finalists(out, manifest["evaluations"], original_policy,
                                                        args.ground_holdout_seeds, args.previous_policy.resolve())
            else:
                manifest["selection"] = score_ground_finalists(out, manifest["evaluations"], original_policy, args.ground_holdout_seeds)
        manifest["status"] = "completed"
    except RegressionDetected as exc:
        manifest["status"] = "stopped_on_regression"
        manifest["reason"] = str(exc)
    except KeyboardInterrupt:
        manifest["status"] = "interrupted"
        raise
    except Exception as exc:
        manifest["status"] = "error"
        manifest["reason"] = str(exc)
        raise
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        write_report()
        if runner is not None and runner.logger.writer is not None:
            runner.logger.writer.close()
        if env is not None:
            env.close()
    print(report_path)
    return 0 if manifest["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
