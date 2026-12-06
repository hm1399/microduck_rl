"""Paired, unassisted face-up recovery and calibrated world head-angle measurements."""
import hashlib
import json
import math

import numpy as np

from validate_faceup_frontier_replay import (GROUND_STARTS, MICRODUCK_XML, PROTECTED_ANGLES, TRAIN_REPO,
                                           evaluate, protected_start_score, settled_faceup_cases)
from validate_ground_recovery_replay import evaluate_training_window, run_case
from validate_standup_replay import CONTROL_DT, StandupReplay


class LevelReplay(StandupReplay):
    def reset(self):
        super().reset()
        self.head_site = self.model.site("head_imu").id
        self.home_head = self.data.site_xmat[self.head_site].reshape(3, 3).copy()

    def _snapshot(self):
        frame = super()._snapshot()
        orientation = self.data.site_xmat[self.head_site].reshape(3, 3) @ self.home_head.T
        frame.update(head_world_roll_deg=math.degrees(math.atan2(orientation[2,1], orientation[2,2])),
                     head_world_pitch_deg=math.degrees(math.asin(float(np.clip(-orientation[2,0],-1.,1.)))))
        return frame


def robot(policy):
    return LevelReplay(policy, TRAIN_REPO / MICRODUCK_XML, 7.4, .1, 200, 1., 1., 5., 5., 0.,
                       use_projected_gravity=True)


def standing(replay):
    replay.reset()
    frames = []
    for step in range(round(20/CONTROL_DT) + 1):
        if step >= round(1/CONTROL_DT):
            frames.append(replay._snapshot())
        if step < round(20/CONTROL_DT):
            replay._step()
    out = {axis: float(np.percentile([abs(s[f"head_world_{axis}_deg"]) for s in frames], 95))
           for axis in ("roll", "pitch")}
    valid = sum(s["training_valid"] for s in frames)
    return dict(roll_p95_deg=out["roll"], pitch_p95_deg=out["pitch"], valid=valid, samples=len(frames),
                passed=valid == len(frames) and max(out.values()) <= 5.)


def group_summary(groups):
    cases = [c for g in groups.values() for c in g["cases"]]
    wins = [c["first_recovery_s"] for c in cases if c.get("level_pass", False)]
    return dict(total=len(cases), physical=sum(c["pass"] for c in cases), level=len(wins),
                within_3s=sum(t <= 3. for t in wins), median_confirmed_s=float(np.median(wins)) if wins else None,
                mean_capped_s=(sum(wins)+5.*(len(cases)-len(wins)))/len(cases))


def evaluate_pushes(replay):
    """Reproduce the terminal's P key once per trial, in eight fixed world directions."""
    cases = []
    for degrees in range(0, 360, 45):
        replay.reset()
        for _ in range(round(3. / CONTROL_DT)):
            replay._step()
        if not replay._snapshot()["training_valid"]:
            cases.append(dict(angle_deg=degrees, invalid_start=True, first_recovery_s=None,
                              success_s=None, level_pass=False))
            continue
        angle = math.radians(degrees)
        address = replay.trunk_qvel_adr
        replay.data.qvel[address:address + 2] = math.cos(angle), math.sin(angle)
        frames = [replay._snapshot()]
        for _ in range(round(12. / CONTROL_DT)):
            replay._step()
            frames.append(replay._snapshot())
        timing = evaluate_training_window(frames, CONTROL_DT)
        peak_tilt = max(frame["tilt_deg"] for frame in frames)
        result = dict(angle_deg=degrees, peak_tilt_deg=peak_tilt, head_contact=any(f["head_contact"] for f in frames),
                      **timing, level_pass=False)
        if timing["success_s"] is not None:
            end = round(timing["success_s"] / CONTROL_DT) + 1
            hold = frames[end - round(5. / CONTROL_DT):end]
            errors = {axis: float(np.percentile([abs(f[f"head_world_{axis}_deg"]) for f in hold], 95))
                      for axis in ("roll", "pitch")}
            result.update(head_p95_deg=errors, level_pass=max(errors.values()) <= 5.)
        cases.append(result)
    return cases


def score_snapshot(policy, reference, destination):
    replay = robot(policy)
    standard = run_case(replay, GROUND_STARTS["face_up"], protocol="training", settled=True)
    report = evaluate(policy, angles=PROTECTED_ANGLES)
    protected = protected_start_score(reference, report)
    variants = settled_faceup_cases(replay, (72001,72002), 4)
    dev = group_summary(variants)
    score = dict(protected=protected, face_up=standard["pass"], standard_level=standard.get("level_pass",False),
                 confirmed_s=standard["first_recovery_s"], stood_until_s=standard["success_s"],
                 variants_passed=dev["level"], variants_total=dev["total"], development=dev,
                 stand=standing(replay), policy_sha256=hashlib.sha256(policy.read_bytes()).hexdigest(), file=destination.name)
    report.update(policy=str(policy.resolve()), ground_start="settled", cases={"face_up":standard}, variants=variants, score=score)
    destination.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return score


def score_finalists(out, rows, before, seeds, previous):
    eligible = [r for r in rows if r["score"]["protected"]["passed"] == 63 and r["score"]["stand"]["passed"]
                and r["score"]["standard_level"]]
    # Select one model for diagnosis even when the development gate fails. Never adopt it on that basis.
    def rank(row):
        s = row["score"]
        return (-s["protected"]["passed"], not s["stand"]["passed"], not s["standard_level"],
                -s["variants_passed"], -s["development"]["within_3s"], s["development"]["mean_capped_s"], row["updates"])
    chosen = min(eligible or rows, key=rank)
    groups = {}
    pushes = {}
    for label, policy in (("original",before),("previous53",previous),("candidate",out/chosen["policy"])):
        replay = robot(policy)
        groups[label] = settled_faceup_cases(replay, seeds, 16)
        pushes[label] = evaluate_pushes(replay)
    for seed, reference in groups["original"].items():
        for label in ("previous53","candidate"):
            if [c["takeover"] for c in reference["cases"]] != [c["takeover"] for c in groups[label][seed]["cases"]]:
                raise RuntimeError(f"Unpaired blind poses for {seed}")
    summary = {label:{s:group_summary({s:g}) for s,g in data.items()} for label,data in groups.items()}
    result = {"eligible":[r["updates"] for r in eligible], "primary":chosen["updates"], "holdout":summary,
              "adoptable":bool(eligible) and all(v["level"]>=14 for v in summary["candidate"].values())
                          and sum(v["within_3s"] for v in summary["candidate"].values())>=16}
    (out/"final_holdout.json").write_text(json.dumps(groups, indent=2, allow_nan=False)+"\n")
    (out/"terminal_pushes.json").write_text(json.dumps(pushes, indent=2, allow_nan=False)+"\n")
    return result
