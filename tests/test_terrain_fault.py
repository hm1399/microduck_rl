"""No GPU required. Exercise fault logging without poisoning a live simulation."""
import json
from types import SimpleNamespace

import torch
from mjlab.tasks.registry import load_env_cfg

from mjlab_microduck.tasks.terrain_fault import FaultHistory, record_heading_sample, recorded_push
from mjlab_microduck.tasks.microduck_terrain_env_cfg import _v18_numerical_fault


def history():
    model = SimpleNamespace(site=lambda _: SimpleNamespace(id=1))
    return FaultHistory(SimpleNamespace(num_envs=2, device="cpu",
                                        sim=SimpleNamespace(mj_model=model)))


def test_ring_owns_samples_and_tracks_partial_reset_and_nonfinite_values(capsys):
    h = history()
    value = torch.zeros(2, 1)
    for sub in range(20):
        value[:, 0] = torch.tensor([sub, 100 + sub])
        if sub == 17:
            value[0, 0] = float("inf")
        if sub == 19:
            value[0, 0] = float("nan")
        tick = torch.tensor([sub//4, (sub//4) % 4])
        h.append({"episode_tick": tick, "sensor": value})
    value.zero_()
    frames = h.frames(0, 5, 4)
    assert len(frames) == 16 and frames[0]["sensor"] == [4]
    assert [(x["step"], x["substep"]) for x in frames] == [
        (s, i) for s in range(2, 6) for i in range(1, 5)]
    assert frames[-3]["sensor"] == ["inf"] and frames[-1]["sensor"] == ["nan"]
    assert [x["sensor"] for x in h.frames(1, 5, 4)] == [[116], [117], [118], [119]]
    out = capsys.readouterr().out
    assert out.count("armed") == 1 and "sensor" not in out


def test_existing_guard_returns_all_faults_and_emits_only_first_row_once(capsys):
    h = history()
    h.append({"episode_tick": torch.zeros(2), "gyro": torch.tensor([float("nan"), 2.])})
    fields = ("joint_pos", "joint_vel", "root_link_pos_w", "root_link_quat_w",
              "root_link_lin_vel_w", "root_link_ang_vel_w")
    d = SimpleNamespace(**{k: torch.zeros(2, 4) for k in fields})
    d.joint_vel[1, 2] = float("inf")
    term = SimpleNamespace(bad_imu=torch.tensor([True, False]), _reported_fault=False,
                           fault_history=h)
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=d)}, common_step_counter=18,
                          cfg=SimpleNamespace(decimation=4),
                          command_manager=SimpleNamespace(get_term=lambda _: term))
    assert _v18_numerical_fault(env).tolist() == [True, True]
    term.bad_imu.zero_()
    assert _v18_numerical_fault(env).tolist() == [False, True]
    line, = [v for v in capsys.readouterr().out.splitlines() if v.startswith("[terrain-history] {")]
    record = json.loads(line.split(" ", 1)[1])
    assert record["gyro"] == ["nan"] and record["row"] == record["index"] == 0
    assert record["total"] == 1


def test_history_is_training_only_and_does_not_change_termination_function():
    for suffix in ("", "-Backlash"):
        task = f"Mjlab-Velocity-Sym-Rough-V27{suffix}-MicroDuck"
        train, play = load_env_cfg(task), load_env_cfg(task, play=True)
        assert train.metrics["heading_imu_abs_rad"].func is record_heading_sample
        assert train.events["push_robot"].func is recorded_push
        assert train.terminations["nan_state"].func is _v18_numerical_fault
        assert play.metrics["heading_imu_abs_rad"].func is not record_heading_sample
        assert all(event.func is not recorded_push for event in play.events.values())


def test_old_push_does_not_follow_row_across_reset():
    h = history()
    # At step 20 only the second row has a push from this episode.
    h.append({"episode_tick": torch.zeros(2),
              "push_tick_dv": torch.tensor([[18., .2, 0, 0], [19., .25, 0, 0]])})
    assert h.frames(0, 20, 4)[0]["push_tick_dv"] == [-1, 0, 0, 0]
    assert h.frames(1, 20, 4)[0]["push_tick_dv"] == [19, .25, 0, 0]
