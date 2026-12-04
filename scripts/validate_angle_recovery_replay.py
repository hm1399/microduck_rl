#!/usr/bin/env python3
"""Regression battery for catastrophic forgetting across fall-angle bands."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from validate_ground_recovery_replay import run_case
from validate_standup_replay import MICRODUCK_XML, StandupReplay


BANDS = ((3.0, 5.0), (5.0, 15.0), (15.0, 30.0), (30.0, 60.0), (60.0, 90.0))


def initial_height(tilt_deg: float, floor_height: float, upright_height: float = 0.115) -> float:
    """Same interpolation as set_random_v6_standup_state(tilt_aware_z=True)."""
    cosine = float(np.clip(math.cos(math.radians(tilt_deg)), 0.0, 1.0))
    return floor_height + (upright_height - floor_height) * cosine


def summarize_cases(cases: list[dict]) -> dict:
    passed = sum(bool(case["pass"]) for case in cases)
    return {"passed": passed, "total": len(cases), "pass_rate": passed / len(cases)}


def quat_yaw_tilt(yaw: float, tilt_deg: float, family: str, sign: float = 1.0) -> tuple[float, float, float, float]:
    ct = math.cos(math.radians(tilt_deg) / 2.0)
    st = math.sin(math.radians(tilt_deg) / 2.0)
    cy = math.cos(yaw / 2.0)
    sy = math.sin(yaw / 2.0)
    if family == "face_down":
        return (ct * cy, -st * sy, st * cy, ct * sy)
    if family == "face_up":
        return (ct * cy, st * sy, -st * cy, ct * sy)
    return (ct * cy, sign * st * cy, sign * st * sy, ct * sy)


def faceup_boundary(replay: StandupReplay) -> dict:
    groups = {}
    for tilt, seed, count in ((21.0, 67, 4), (21.0, 68, 4), (22.5, 69, 8), (22.5, 70, 8)):
        yaw_rng = np.random.default_rng(seed)
        height_rng = np.random.default_rng(seed + 10000)
        cases = []
        for index in range(count):
            yaw = float(yaw_rng.uniform(-math.pi, math.pi))
            floor = float(height_rng.uniform(0.06, 0.10))
            result = run_case(replay, quat_yaw_tilt(yaw, tilt, "face_up"),
                              initial_height=initial_height(tilt, floor), protocol="training")
            cases.append(dict(index=index, yaw_rad=yaw, floor_height_m=floor, **result))
        groups[str(seed)] = dict(tilt_deg=tilt, cases=cases, **summarize_cases(cases))
    return groups


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--scene", type=Path, default=Path(MICRODUCK_XML))
    parser.add_argument("--cases-per-band", type=int, default=4)
    parser.add_argument("--seed", type=int, default=66)
    parser.add_argument("--bands", default=None, help="comma-separated: 5-15,15-30,30-60,60-90")
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--initialization", choices=("fixed-low", "tilt-aware"), default="fixed-low")
    parser.add_argument("--protocol", choices=("legacy", "training"), default="legacy")
    parser.add_argument("--projected-gravity", action="store_true")
    parser.add_argument("--faceup-boundary", action="store_true",
                        help="Also test 21° retention and independent 22.5° starts (seeds 67–70).")
    parser.add_argument("--families", nargs="+", choices=("face_down", "face_up", "side"),
                        default=["face_down", "face_up", "side"])
    args = parser.parse_args()
    if args.faceup_boundary and (args.protocol != "training" or args.initialization != "tilt-aware"
                                 or not args.projected_gravity):
        parser.error("the face-up boundary uses training timing, tilt-aware height and projected gravity")
    if args.cases_per_band <= 0:
        raise SystemExit("cases-per-band must be positive")
    selected_bands = BANDS
    if args.bands:
        requested = {part.strip() for part in args.bands.split(",")}
        selected_bands = tuple(
            (low, high) for low, high in BANDS if f"{int(low)}-{int(high)}" in requested
        )
        if len(selected_bands) != len(requested):
            raise SystemExit(f"unknown bands: {args.bands}")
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
    rng = np.random.default_rng(args.seed)
    # Independent stream preserves the historical yaw/angle cases exactly.
    height_rng = np.random.default_rng(args.seed + 10000)
    payload_bands = {}
    for low, high in selected_bands:
        results = []
        for family in ["face_down", "face_up", "side"]:
            for index in range(args.cases_per_band):
                yaw = float(rng.uniform(-math.pi, math.pi))
                tilt = float(rng.uniform(low, high))
                sign = 1.0 if index % 2 == 0 else -1.0
                floor_height = float(height_rng.uniform(0.06, 0.10))
                if family not in args.families:
                    continue
                height = initial_height(tilt, floor_height) if args.initialization == "tilt-aware" else 0.08
                result = run_case(replay, quat_yaw_tilt(yaw, tilt, family, sign),
                                  initial_height=height, protocol=args.protocol)
                results.append({"family": family, "tilt_deg": tilt, **result})
        band = f"{int(low)}-{int(high)}deg"
        passed = sum(bool(result["pass"]) for result in results)
        payload_bands[band] = {
            "passed": passed,
            "total": len(results),
            "pass_rate": passed / len(results),
            "cases": results,
            "families": {family: summarize_cases([r for r in results if r["family"] == family])
                         for family in dict.fromkeys(args.families)},
        }
        print(f"{band:10} {passed}/{len(results)}")
    total = sum(band["total"] for band in payload_bands.values())
    passed = sum(band["passed"] for band in payload_bands.values())
    payload = {
        "policy": str(args.policy),
        "seed": args.seed,
        "initialization": args.initialization,
        "protocol": args.protocol,
        "replay_observation": "projected_gravity" if args.projected_gravity else "raw_accelerometer",
        "initialization_parameters": {"prone_z_range": [0.06, 0.10], "upright_z": 0.115,
                                      "joints": "HOME", "velocity": "zero"},
        "scope": "CPU BAM nominal physics; reset height and success timing only, not training DR/noise",
        "bands": payload_bands,
        "passed": passed,
        "total": total,
        "pass_rate": passed / total,
        "pass": passed == total,
    }
    if args.faceup_boundary:
        payload["faceup_boundary"] = faceup_boundary(replay)
    print(f"TOTAL {passed}/{total} ({passed / total:.1%})")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return 0 if payload["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
