"""Benchmark policy transitions. Simulator line tracking is explicitly opt-in."""
import argparse
import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from validate_standup_replay import MICRODUCK_XML, PolicyInference, StandupReplay
from mjlab_microduck.skill_contract import RUN_SPEED, RUN_STOP_LIMIT, RUN_STOP_MIN, WALK_SPEED


def trial(paths, profile, walk_ticks, seed=42, *, timed_run_stop=False, track_run_line=False,
          track_forward_line=False):
    np.random.seed(seed)
    robot = StandupReplay(paths.standing, Path(MICRODUCK_XML), 7.4, .1, 200, 1, 1, 5, 5, 0,
                          use_projected_gravity=True)
    robot.reset()
    policy = robot.policy = PolicyInference(
        robot.model, robot.data, bam_ctrl=robot.bam_ctrl,
        walking_onnx_path=str(paths.walking), running_onnx_path=str(paths.running),
        standing_onnx_path=str(paths.standing), new_cmd_obs=True, use_projected_gravity=True,
        auto_recover=True, skill_profile=profile, latency_seed=seed,
        timed_run_stop=timed_run_stop, track_run_line=track_run_line, track_forward_line=track_forward_line,
    )
    phases = [
        ("stand", 50, (0., 0., 0.), "standing"),
        ("walk", walk_ticks, (WALK_SPEED, 0., 0.), "walking"),
        ("run", 150, (RUN_SPEED, 0., 0.), "running"),
        ("stop", 100, (0., 0., 0.), "standing"),
        ("turn", 100, (.17, 0., 1.), "walking"),
        ("resume", 100, (WALK_SPEED, 0., 0.), "walking"),
        ("finish", 100, (0., 0., 0.), "standing"),
    ]
    result = {}
    failures = []
    q, v = robot.trunk_qpos_adr, robot.trunk_qvel_adr
    for name, ticks, cmd, expected in phases:
        policy.set_vel_cmd(*cmd, run=name == "run")
        samples = []
        braking = 0
        for tick in range(ticks):
            policy.update_auto_recover()
            status = policy.skill_status()
            if status["head_assist"] or status["profile"] != profile:
                raise RuntimeError("Unverified assistance in skill chain")
            if name == "stop" and timed_run_stop and status["active"] == "braking":
                if (tick != braking or tick >= RUN_STOP_LIMIT or policy.ort_session is not policy.running_session
                        or np.any(policy.command) or np.any(policy.vel_cmd)):
                    failures.append("stop: incorrect zero-command braking")
                braking += 1
            elif status["active"] != expected and (tick > 4 or not status["waiting"]):
                failures.append(f"{name}: unexpected {status['active']}")
            if not status["waiting"] and not policy.recovering_from_fall:
                if not np.allclose(policy.command[:3], cmd):
                    failures.append(f"{name}: command mismatch")
            prev = policy.last_action.copy()
            robot._step()
            tracking = ((track_run_line and name == "run")
                        or (track_forward_line and name in ("walk", "run", "resume")))
            if policy.skill_status()["line_tracking"] != tracking:
                failures.append(f"{name}: unexpected line tracking state")
            data = robot.data
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                raise FloatingPointError(name)
            snapshot = robot._snapshot()
            if snapshot["tilt_deg"] > 40 or snapshot["height_m"] < .085:
                failures.append(f"{name}: fell")
            if snapshot["head_contact"]:
                failures.append(f"{name}: head contact")
            speed = policy.quat_rotate_inverse(data.qpos[q+3:q+7], data.qvel[v:v+3])
            samples.append((speed[0], data.qvel[v+5], snapshot["lin_speed_mps"],
                            snapshot["tilt_deg"], np.max(abs(policy.last_action - prev))))
        a = np.asarray(samples)
        forward, yaw, tail_speed = a[-25:, :3].mean(0)
        if name in ("stop", "finish") and (tail_speed > .08 or not policy.skill_gate.permits("kick_left")):
            failures.append(f"{name}: did not settle")
        if name in ("walk", "resume") and forward < .08:
            failures.append(f"{name}: parked")
        if name == "run" and forward < .40:
            failures.append("run: too slow")
        if name == "turn" and yaw < .15:
            failures.append("turn: insufficient yaw")
        result[name] = dict(forward=float(forward), yaw=float(yaw), tail_speed=float(tail_speed),
                            max_tilt=float(a[:, 3].max()), first_action_jump=float(a[0, 4]))
        if name == "stop" and timed_run_stop:
            if not RUN_STOP_MIN <= braking <= RUN_STOP_LIMIT or policy.ort_session is not policy.standing_session:
                failures.append("stop: missing timed handoff")
            result[name]["braking_ticks"] = braking
    return dict(profile=profile, walk_ticks=walk_ticks, seed=seed, phases=result,
                line_tracking=track_run_line or track_forward_line, from_walk=track_forward_line,
                passed=not failures, failures=sorted(set(failures)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("walking", "standing", "running"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--timed-run-stop", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--track-run-line", action="store_true", help="Track only the run")
    modes.add_argument("--track-forward-line", action="store_true", help="Track both forward gaits")
    parser.add_argument("--report-only", action="store_true", help="Keep failures in report without exiting 1")
    args = parser.parse_args()
    with redirect_stdout(io.StringIO()):
        cases = [trial(args, profile, steps, timed_run_stop=args.timed_run_stop,
                       track_run_line=args.track_run_line, track_forward_line=args.track_forward_line)
                 for profile in ("nominal", "latency")
                 for steps in (81, 87, 93, 100)]
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(cases, indent=2, allow_nan=False) + "\n")
    for case in cases:
        print(case["profile"], case["walk_ticks"], case["failures"] or "pass")
    return int(not args.report_only and not all(case["passed"] for case in cases))


if __name__ == "__main__":
    raise SystemExit(main())
