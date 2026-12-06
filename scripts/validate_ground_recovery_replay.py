#!/usr/bin/env python3
"""Evaluate true face-down, face-up, and side-ground recovery for a policy.

The standard starts release HOME joints from 8 cm with zero initial velocity.
With --settled, the starting joint targets hold for 2 s before timing starts on the ground.
Recovery requires 0.4 s of strict standing by 5 s and a subsequent 5 s hold.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from validate_standup_replay import CONTROL_DT, DECIMATION, MICRODUCK_XML, StandupReplay, _contacts_floor, _tilt_deg


CASES = {
    "face_down": (math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0),
    "face_up": (math.sqrt(0.5), 0.0, -math.sqrt(0.5), 0.0),
    "left_side": (math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0),
    "right_side": (math.sqrt(0.5), -math.sqrt(0.5), 0.0, 0.0),
}


def settle_on_floor(replay: StandupReplay, joint_angles: np.ndarray | None = None) -> dict:
    """Hold the chosen joint targets under gravity and verify quiet floor contact before timing."""
    replay.policy.set_position_targets(replay.policy.default_pose if joint_angles is None else joint_angles)
    total_steps = round(2.0 / CONTROL_DT)
    quiet_steps = round(0.2 / CONTROL_DT)
    lin_speeds, ang_speeds = [], []
    for step in range(total_steps):
        for _ in range(DECIMATION):
            replay.bam_ctrl.update()
            mujoco.mj_step(replay.model, replay.data)
        if step >= total_steps - quiet_steps:
            root = replay.data.qvel[replay.trunk_qvel_adr:replay.trunk_qvel_adr + 6]
            lin_speeds.append(float(np.linalg.norm(root[:3])))
            ang_speeds.append(float(np.linalg.norm(root[3:])))
            if not _contacts_floor(replay.data, replay.floor_geom_id, replay.head_geom_ids):
                raise ValueError("Head/neck floor contact was not continuous before takeover")
    tilt = _tilt_deg(replay.data, replay.trunk_body_id)
    if max(lin_speeds) > 0.01 or max(ang_speeds) > 0.05 or tilt < 60.0:
        raise ValueError(f"Invalid settled ground start: tilt={tilt}, speeds={max(lin_speeds)}, {max(ang_speeds)}")
    return {"settle_s": 2.0, "quiet_window_s": 0.2, "tilt_deg": tilt, "head_contact": True,
            "max_linear_speed_mps": max(lin_speeds), "max_angular_speed_radps": max(ang_speeds),
            "qpos": replay.data.qpos.tolist(), "qvel": replay.data.qvel.tolist()}


def run_case(
    replay: StandupReplay,
    quat: tuple[float, float, float, float],
    joint_angles: np.ndarray | None = None,
    *,
    initial_height: float = 0.08,
    protocol: str = "legacy",
    settled: bool = False,
) -> dict:
    if protocol not in {"legacy", "training"}:
        raise ValueError(f"unknown protocol: {protocol}")
    if not math.isfinite(initial_height) or initial_height <= 0:
        raise ValueError("initial_height must be positive and finite")
    replay.reset()
    replay.data.qpos[replay.trunk_qpos_adr + 2] = initial_height
    replay.data.qpos[replay.trunk_qpos_adr + 3 : replay.trunk_qpos_adr + 7] = quat
    if joint_angles is not None:
        for index, qpos_idx in enumerate(replay.policy.joint_qpos_indices):
            replay.data.qpos[qpos_idx] = joint_angles[index]
    replay.data.qvel[:] = 0.0
    replay.bam_ctrl.reset(replay.data.qpos)
    mujoco.mj_forward(replay.model, replay.data)
    takeover = settle_on_floor(replay, joint_angles) if settled else None

    steps_5s = round(5.0 / CONTROL_DT)
    samples = []
    duration = 12.0 if protocol == "training" else 10.0
    for _ in range(round(duration / CONTROL_DT) + 1):
        samples.append(replay._snapshot())
        replay._step()

    streak = 0
    first_recovery_s = None
    for index, sample in enumerate(samples[: steps_5s + 1]):
        streak = streak + 1 if sample["valid"] else 0
        if streak >= round(0.4 / CONTROL_DT):
            first_recovery_s = round((index + 1) * CONTROL_DT - 0.4, 3)
            break
    hold = samples[steps_5s:]
    hold_valid = all(bool(sample["valid"]) for sample in hold)
    success_s = None
    if protocol == "training":
        timing = evaluate_training_window(samples, CONTROL_DT)
        first_recovery_s = timing["first_recovery_s"]
        success_s = timing["success_s"]
        hold_valid = success_s is not None
        if success_s is not None:
            terminal = round(success_s / CONTROL_DT)
            samples = samples[:terminal + 1]
            hold = samples[terminal - steps_5s + 1:]
    final = samples[-1]
    level = {}
    if "head_world_roll_deg" in final and success_s is not None:
        # The exact 250 post-confirmation samples which earned the five-second hold.
        for axis in ("roll", "pitch"):
            values = [abs(frame[f"head_world_{axis}_deg"]) for frame in hold]
            level[f"head_{axis}_p95_deg"] = float(np.percentile(values, 95))
        level["level_pass"] = max(level.values()) <= 5.
    return {
        **level,
        **({"takeover": takeover} if settled else {}),
        "initial_height_m": initial_height,
        "protocol": protocol,
        "success_s": success_s,
        "first_recovery_s": first_recovery_s,
        "hold_valid": hold_valid,
        "pass": first_recovery_s is not None and hold_valid,
        "final_height_m": round(float(final["height_m"]), 5),
        "final_tilt_deg": round(float(final["tilt_deg"]), 3),
        "final_neck_pitch_error_deg": round(float(final["neck_pitch_error_deg"]), 3),
        "head_contact_ratio_hold": round(
            sum(bool(sample["head_contact"]) for sample in hold) / len(hold), 3
        ),
        "both_feet_ratio_hold": round(
            sum(bool(sample["both_feet_contact"]) for sample in hold) / len(hold), 3
        ),
    }


def evaluate_training_window(samples: list[dict], dt: float) -> dict:
    """Mirror v6.3: confirm by 5 s; hold may restart, but must finish by 12 s.

    samples[0] is the reset state; training evaluates only post-step states.
    A success terminates the training episode, so later samples cannot undo it.
    """
    streak = hold = 0
    recovered = success = None
    for index, sample in enumerate(samples[1:], 1):
        valid = bool(sample["training_valid"])
        if recovered is None:
            streak = streak + 1 if valid else 0
            if streak >= round(0.4 / dt):
                recovered = index * dt
            elif index >= round(5.0 / dt):
                break
        else:
            hold = hold + 1 if valid else 0
            if hold >= round(5.0 / dt):
                success = index * dt
                break
        if index >= round(12.0 / dt):
            break
    return {"first_recovery_s": recovered, "success_s": success}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--scene", type=Path, default=Path(MICRODUCK_XML))
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--random-cases", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--random-joints", action="store_true")
    parser.add_argument("--protocol", choices=("legacy", "training"), default="legacy")
    parser.add_argument("--projected-gravity", action="store_true",
                        help="Use the posture-derived gravity input used by training and the viewer.")
    parser.add_argument("--settled", action="store_true", help="Hold starting joint targets for 2 s and verify floor contact before starting the policy clock")
    args = parser.parse_args()
    if args.random_cases < 0:
        raise SystemExit("random-cases must be >= 0")
    replay = StandupReplay(
        policy_path=args.policy,
        scene_path=args.scene,
        vin=7.4,
        vin_drop_gain=0.1,
        kp_fw=200.0,
        action_scale=1.0,
        prepare_s=1.0,
        recovery_s=5.0,
        hold_s=5.0,
        push_speed=0.0,
        use_projected_gravity=args.projected_gravity,
    )
    cases = [(name, (quat, None)) for name, quat in CASES.items()]
    rng = np.random.default_rng(args.seed)
    for index in range(args.random_cases):
        quat = rng.normal(size=4)
        quat /= np.linalg.norm(quat)
        joint_angles = None
        if args.random_joints:
            joint_angles = replay.policy.default_pose.copy()
            for joint_index, qpos_idx in enumerate(replay.policy.joint_qpos_indices):
                joint_id = int(replay.model.actuator_trnid[joint_index, 0])
                low, high = replay.model.jnt_range[joint_id]
                if np.isfinite(low) and np.isfinite(high):
                    joint_angles[joint_index] = rng.uniform(low, high)
        cases.append((f"so3_{index:03d}", (tuple(float(x) for x in quat), joint_angles)))

    results = {}
    for name, (quat, joint_angles) in cases:
        result = run_case(replay, quat, joint_angles=joint_angles, protocol=args.protocol, settled=args.settled)
        results[name] = result
        recovery_s = result["first_recovery_s"]
        recovery_label = "unconfirmed" if recovery_s is None else f"{recovery_s:.2f}s"
        print(
            f"{'PASS' if result['pass'] else 'FAIL':4} {name:12} "
            f"recover={recovery_label} "
            f"final_tilt={result['final_tilt_deg']:.1f}deg "
            f"head_hold={result['head_contact_ratio_hold']:.0%} "
            f"feet_hold={result['both_feet_ratio_hold']:.0%}"
        )
    payload = {
        "policy": str(args.policy),
        "ground_start": "settled" if args.settled else "release",
        "protocol": args.protocol,
        "replay_observation": "projected_gravity" if replay.policy.use_projected_gravity else "raw_accelerometer",
        "seed": args.seed,
        "random_cases": args.random_cases,
        "random_joints": args.random_joints,
        "cases": results,
        "passed": sum(bool(result["pass"]) for result in results.values()),
        "total": len(results),
        "pass": all(bool(result["pass"]) for result in results.values()),
    }
    print(f"TOTAL: {payload['passed']}/{payload['total']}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return 0 if payload["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
