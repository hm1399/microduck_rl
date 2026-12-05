"""Replay paired rear tilts in local MuJoCo and flag previously solved cases that are lost."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from validate_angle_recovery_replay import initial_height, quat_yaw_tilt
from validate_ground_recovery_replay import CASES as GROUND_STARTS, run_case
from validate_standup_replay import MICRODUCK_XML, StandupReplay


TRAIN_REPO = Path(__file__).resolve().parents[1]
ANGLES = (21.0, 21.25, 21.5, 21.75, 22.0, 22.25, 22.5)
PROTECTED_ANGLES = ANGLES[:4]
SEEDS = (71, 72)
CASES = 8


def evaluate(policy: Path, *, angles=ANGLES, include_ground: bool = False) -> dict:
    replay = StandupReplay(
        policy, TRAIN_REPO / MICRODUCK_XML, vin=7.4, vin_drop_gain=0.1, kp_fw=200,
        action_scale=1.0, prepare_s=1.0, recovery_s=5.0, hold_s=5.0, push_speed=0.0,
        use_projected_gravity=True,
    )
    starts = {
        seed: list(zip(np.random.default_rng(seed).uniform(-math.pi, math.pi, CASES),
                       np.random.default_rng(seed + 10000).uniform(0.06, 0.10, CASES)))
        for seed in SEEDS
    }
    degrees = {}
    for angle in angles:
        groups = {}
        for seed, poses in starts.items():
            cases = []
            for index, (yaw, floor) in enumerate(poses):
                outcome = run_case(replay, quat_yaw_tilt(yaw, angle, "face_up"),
                                   initial_height=initial_height(angle, floor), protocol="training")
                cases.append(dict(index=index, yaw_rad=yaw, floor_height_m=floor, **outcome))
            groups[str(seed)] = {"passed": sum(c["pass"] for c in cases), "total": CASES, "cases": cases}
        degrees[str(angle)] = groups
        counts = ", ".join(f"seed {seed} {group['passed']}/{CASES}" for seed, group in groups.items())
        print(f"{angle:g}°  {counts}", flush=True)
    report = {"model": str(policy.resolve()), "protocol": "training", "replay_observation": "projected_gravity",
              "replay_reset": "independent_bam", "seeds": list(SEEDS), "cases_per_seed": CASES, "degrees": degrees}
    if include_ground:
        report["ground"] = {name: run_case(replay, quat, protocol="training") for name, quat in GROUND_STARTS.items()}
    return report


def lost_retention_cases(baseline: dict, current: dict) -> list[dict]:
    if baseline.get("replay_reset") != current.get("replay_reset"):
        raise ValueError("Replay resets differ. Re-evaluate both exports with the same replay code.")
    for field in ("protocol", "replay_observation", "seeds", "cases_per_seed"):
        if baseline[field] != current[field]:
            raise ValueError(f"Baseline and current replay differ on {field}")
    lost = []
    for angle in PROTECTED_ANGLES:
        for seed in SEEDS:
            original = baseline["degrees"][str(angle)][str(seed)]["cases"]
            candidate = current["degrees"][str(angle)][str(seed)]["cases"]
            for old, new in zip(original, candidate, strict=True):
                coordinates = ("yaw_rad", "floor_height_m", "initial_height_m")
                if old["index"] != new["index"] or any(
                    not math.isclose(old[key], new[key], abs_tol=1e-12, rel_tol=0) for key in coordinates
                ):
                    raise ValueError(f"Unpaired starting poses at {angle}°, seed {seed}")
                if old["pass"] and not new["pass"]:
                    lost.append({"angle_deg": angle, "seed": seed, "index": old["index"]})
    return lost


def protected_start_score(reference: dict, current: dict) -> dict:
    """Score the frozen historical cohort, including cases missed by a new host at update zero."""
    total = sum(case["pass"] for angle in PROTECTED_ANGLES
                for group in reference["degrees"][str(angle)].values() for case in group["cases"])
    if total != reference["protected_count"]:
        raise ValueError("Protected case count differs from the reference roster")
    lost = lost_retention_cases(reference, current)
    return {"total": total, "passed": total - len(lost), "lost": lost}


def score_trend_snapshot(policy: Path, reference: dict, destination: Path) -> dict:
    """Use the exact old cases, 22-degree target and four ground starts for this individual export."""
    report = evaluate(policy, angles=(*PROTECTED_ANGLES, 22.0), include_ground=True)
    group = [case for seed in SEEDS for case in report["degrees"]["22.0"][str(seed)]["cases"]]
    wins = [case for case in group if case["pass"]]
    score = {"protected": protected_start_score(reference, report),
             "rear22": {"passed": len(wins), "total": len(group),
                        "by_3s": sum(case["first_recovery_s"] <= 3.0 for case in wins)},
             "ground": {name: case["pass"] for name, case in report["ground"].items()},
             "policy_sha256": hashlib.sha256(policy.read_bytes()).hexdigest(), "file": destination.name}
    report["score"] = score
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(destination)
    return score


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--json", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline", type=Path, help="Compare previously passed cases at 21–21.75 degrees")
    mode.add_argument("--trend-reference", type=Path, help="Score one export against the original cohort, 22° and four ground starts")
    args = parser.parse_args()
    inputs = [p for p in (args.policy, args.baseline, args.trend_reference) if p is not None]
    if any(source.resolve() == args.json.resolve() for source in inputs):
        parser.error("Choose an output path separate from the policy and baseline")
    if args.trend_reference:
        print(score_trend_snapshot(args.policy, json.loads(args.trend_reference.read_text()), args.json))
        return 0
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    report = evaluate(args.policy)
    lost = []
    if baseline is not None:
        lost = lost_retention_cases(baseline, report)
        report.update(baseline=str(args.baseline.resolve()), lost_retention_cases=lost)
        print(f"Previously passed cases lost at 21–21.75°: {len(lost)}")
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return int(bool(lost))


if __name__ == "__main__":
    raise SystemExit(main())
