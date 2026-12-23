"""Post-update checkpoint boundaries, independent of a Colab installation."""
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from mjlab_microduck.continuation import SegmentSaved, TrainingSegment
from mjlab_microduck.tasks import MicroduckOnPolicyRunner, VelocityOnPolicyRunner


def setup_runner(tmp_path, previous=None):
    runner = MicroduckOnPolicyRunner.__new__(MicroduckOnPolicyRunner)
    runner.current_learning_iteration = previous or 0
    runner.env = NS(unwrapped=NS(common_step_counter=0 if previous is None else (previous+1)*24))
    runner.is_distributed = False
    runner.alg = NS(optimizer=NS(state={0: {}}, param_groups=[{"lr": .0003}]), learning_rate=.001)
    runner.cfg = dict(save_interval=250, num_steps_per_env=24)
    runner.logger = Mock()
    settings = dict(total=5, previous=previous, deadline=1e20, receipt=str(tmp_path/"pause.json"))
    return runner, settings


def test_clock_pauses_only_after_an_atomic_save(tmp_path, monkeypatch):
    runner, cfg = setup_runner(tmp_path)
    cfg["deadline"] = 20
    clock = [10]
    monkeypatch.setattr("mjlab_microduck.continuation.time.monotonic", lambda: clock[0])
    segment = TrainingSegment(runner, 5, cfg)

    def save(path, _):
        assert not Path(path).name.startswith("model_")
        Path(path).write_bytes(b"done")

    for index in (0, 1):
        runner.current_learning_iteration = index
        runner.env.unwrapped.common_step_counter = (index+1)*24
        segment.save(runner, save, tmp_path/f"model_{index}.pt", None)
    assert (tmp_path/"model_0.pt").exists() and not (tmp_path/"model_1.pt").exists()
    runner.current_learning_iteration = 2
    runner.env.unwrapped.common_step_counter = 72
    clock[0] = 20
    with pytest.raises(SegmentSaved):
        segment.save(runner, save, tmp_path/"model_2.pt", None)
    assert (tmp_path/"model_2.pt").read_bytes() == b"done"
    receipt = json.loads(Path(cfg["receipt"]).read_text())
    assert receipt["step"] == 3
    assert receipt["common_step_counter"] == receipt["num_steps_per_env"] * 3


def test_rolling_backups_and_final_update_do_not_pause(tmp_path, monkeypatch):
    runner, cfg = setup_runner(tmp_path)
    clock = [100]
    cfg["deadline"] = 402
    runner.cfg["num_steps_per_env"] = 8
    monkeypatch.setattr("mjlab_microduck.continuation.time.monotonic", lambda: clock[0])
    segment = TrainingSegment(runner, 5, cfg)
    writes = []

    def save(path, _):
        writes.append(runner.current_learning_iteration)
        Path(path).touch()

    for i, timestamp in enumerate([100, 102, 399, 400, 405]):
        clock[0] = timestamp
        runner.current_learning_iteration = i
        runner.env.unwrapped.common_step_counter = (i+1)*8
        segment.save(runner, save, tmp_path/f"model_{i}.pt", None)
    segment.save(runner, save, tmp_path/"model_4.pt", None)
    assert writes == [0, 3, 4]
    assert not Path(cfg["receipt"]).exists()


def test_restore_zero_based_index_schedule_and_adaptive_lr(tmp_path, monkeypatch):
    monkeypatch.delenv("MICRODUCK_WARM_START", raising=False)
    seen = []

    def learn(self, count, random_start):
        assert random_start and self.cfg["save_interval"] == 1
        start = self.current_learning_iteration
        for i in range(start, start+count):
            seen.append(i)
            self.current_learning_iteration = i
            self.env.unwrapped.common_step_counter += 24
            self.save(str(tmp_path/f"model_{i}.pt"))

    monkeypatch.setattr(VelocityOnPolicyRunner, "learn", learn)
    monkeypatch.setattr(VelocityOnPolicyRunner, "save", lambda self, path, infos: Path(path).touch())
    for prev, count in [(None, 5), (1, 3)]:
        runner, cfg = setup_runner(tmp_path, prev)
        cfg.update(split_after=2, receipt=str(tmp_path/f"receipt-{prev}"))
        monkeypatch.setenv("MICRODUCK_TRAINING_SEGMENT", json.dumps(cfg))
        runner.learn(count, True)
        assert runner.cfg["save_interval"] == 250 and runner._segment is None
        if prev is None:
            runner.logger.stop_logging_writer.assert_called_once()
            assert seen == [0, 1]
        else:
            assert runner.alg.learning_rate == .0003
            assert not Path(cfg["receipt"]).exists()
    assert seen == list(range(5))
    assert runner.env.unwrapped.common_step_counter == 120
    assert sorted(p.name for p in tmp_path.glob("model_*")) == ["model_0.pt", "model_1.pt", "model_4.pt"]


def test_stale_or_mismatched_state_cannot_resume(tmp_path, monkeypatch):
    runner, cfg = setup_runner(tmp_path, 1)
    monkeypatch.setenv("MICRODUCK_WARM_START", "1")
    with pytest.raises(ValueError, match="optimizer"):
        TrainingSegment(runner, 3, cfg)
    monkeypatch.delenv("MICRODUCK_WARM_START")
    for key, val in (("previous", 0), ("total", 6)):
        with pytest.raises(ValueError, match="iteration"):
            TrainingSegment(runner, 3, {**cfg, key: val})
    runner.env.unwrapped.common_step_counter = 0
    with pytest.raises(ValueError, match="curriculum"):
        TrainingSegment(runner, 3, cfg)


def test_failed_write_never_becomes_visible(tmp_path):
    runner, cfg = setup_runner(tmp_path)
    segment = TrainingSegment(runner, 5, {**cfg, "deadline": 0})
    runner.env.unwrapped.common_step_counter = 24

    def fault(path, infos):
        Path(path).write_bytes(b"partial")
        raise OSError

    with pytest.raises(OSError):
        segment.save(runner, fault, tmp_path/"model_0.pt", None)
    assert not list(tmp_path.glob("model_*.pt")) and not Path(cfg["receipt"]).exists()
