"""Record balanced walking takeovers for the isolated Run-Handoff task."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from mjlab_microduck.skill_contract import JOINTS, CONTROL_DT, check_session
from validate_standup_replay import MICRODUCK_XML, PolicyInference, StandupReplay


def collect(path, output):
    robot = StandupReplay(path, Path(MICRODUCK_XML), 7.4, .1, 200, 1, 1, 5, 5, 0,
                          use_projected_gravity=True)
    robot.reset()
    policy = robot.policy = PolicyInference(
        robot.model, robot.data, walking_onnx_path=str(path), bam_ctrl=robot.bam_ctrl,
        new_cmd_obs=True, use_projected_gravity=True)
    check_session(policy.walking_session, "source walker", path)
    if tuple(robot.model.actuator(i).name for i in range(robot.model.nu)) != JOINTS:
        raise ValueError("Unexpected actuator order")
    q, v = robot.trunk_qpos_adr, robot.trunk_qvel_adr
    data = robot.data
    samples = []
    history = []
    for speed, ticks in [(0, 50), (.30, 200), (.35, 250), (.40, 200)]:
        policy.set_vel_cmd(speed)
        for frame in range(ticks):
            robot._step()
            history.append(policy.last_action.copy())
            if not speed or frame < 50:
                continue
            state = robot._snapshot()
            left, right = state["left_foot_contact"], state["right_foot_contact"]
            forward = policy.quat_rotate_inverse(data.qpos[q+3:q+7], data.qvel[v:v+3])[0]
            if left == right or state["tilt_deg"] > 12 or state["height_m"] < .10 or forward < .08:
                continue
            pose = np.r_[data.qpos[q:q+7], data.qpos[policy.joint_qpos_indices]]
            pose[:2] = 0
            velocity = np.r_[data.qvel[v:v+6], data.qvel[policy.joint_qvel_indices]]
            samples.append((int(left), pose, velocity, history[-3:][::-1]))
    sides = [[row for row in samples if row[0] == side] for side in (0, 1)]
    count = min(map(len, sides))
    if count < 16:
        raise ValueError("Too few single-support walking frames on one side")
    rows = [group[i] for group in sides for i in np.linspace(0, len(group)-1, count, dtype=int)]
    support, pose, velocity, actions = map(np.asarray, zip(*rows, strict=True))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, qpos=pose, qvel=velocity, actions=actions, support=support,
                        joint_names=np.asarray(JOINTS), control_dt=CONTROL_DT,
                        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    print(f"Recorded {count} left + {count} right single-support states in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walking", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("build/walk_starts.npz"))
    args = parser.parse_args()
    collect(args.walking, args.out)
