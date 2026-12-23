"""Bounded Colab sessions, using rsl_rl's post-update save hook.

No cloud SDK or credentials enter this module. The outer worker publishes the
completed files and the VM checks release before requesting another runtime.
"""
import json
import math
import os
from pathlib import Path
import time


class SegmentSaved(Exception):
    """Stop the current learn() loop only after a complete post-update save."""


class TrainingSegment:
    def __init__(self, runner, iterations, settings):
        self.target = int(settings["total"])
        self.deadline = float(settings["deadline"])
        self.split = int(settings.get("split_after", 0))
        self.receipt = Path(settings["receipt"])
        self.interval = runner.cfg["save_interval"]
        self.steps = runner.cfg["num_steps_per_env"]
        self.written = None
        self.last_save = time.monotonic()
        previous = settings.get("previous")
        if (self.interval <= 0 or self.steps <= 0 or iterations <= 0 or not math.isfinite(self.deadline)
                or not 0 <= self.split < self.target or (previous is not None and previous < 0)
                or self.receipt.exists() or runner.is_distributed):
            raise ValueError("Expected a fresh single-device training segment")
        start = 0 if previous is None else int(previous) + 1
        if (start < 0 or start + iterations != self.target
                or runner.current_learning_iteration != (0 if previous is None else previous)
                or runner.env.unwrapped.common_step_counter != start * self.steps):
            raise ValueError("Checkpoint iteration, curriculum or remaining updates disagree")
        if previous is not None:
            if os.getenv("MICRODUCK_WARM_START") == "1" or not runner.alg.optimizer.state:
                raise ValueError("A resume must retain the optimizer and curriculum")
            # rsl_rl restores the optimizer's LR but its adaptive scheduler
            # also uses a separate Python attribute on the PPO algorithm.
            rates = {group["lr"] for group in runner.alg.optimizer.param_groups}
            if len(rates) != 1 or not all(math.isfinite(lr) and lr > 0 for lr in rates):
                raise ValueError("Unexpected PPO learning rate")
            runner.alg.learning_rate = rates.pop()
            # 'iter' is the zero-based index of the update already saved.
            runner.current_learning_iteration = start
            print(f"[segment] resumed next={start} steps={start*self.steps} "
                  f"optimizer_states={len(runner.alg.optimizer.state)} "
                  f"lr={runner.alg.learning_rate}", flush=True)

    def save(self, runner, save, path, infos):
        index = runner.current_learning_iteration
        count = index + 1
        now = time.monotonic()
        pause = count < self.target and (now >= self.deadline or count == self.split)
        if self.written == index:
            return  # rsl_rl saves the final update again on loop exit.
        if (not pause and count != self.target and index % self.interval != 0
                and now - self.last_save < 300):
            return
        steps = runner.env.unwrapped.common_step_counter
        path = Path(path)
        if (count > self.target or path.name != f"model_{index}.pt"
                or steps != count * self.steps):
            raise ValueError("Refusing inconsistent post-update checkpoint")
        # The uploader only discovers model_*.pt. Never expose a partial write.
        pending = path.with_name(f".{path.name}.pending")
        save(str(pending), infos)
        pending.replace(path)
        self.written = index
        self.last_save = now
        if pause:
            record = dict(checkpoint=str(path.resolve()), step=count, common_step_counter=steps,
                          num_steps_per_env=self.steps)
            self.receipt.write_text(json.dumps(record, allow_nan=False))
            print(f"[segment] paused after {count} of {self.target} updates", flush=True)
            raise SegmentSaved
