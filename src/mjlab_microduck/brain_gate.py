"""Permission and freshness checks for simulated high-level motion proposals.

The simulation owner supplies the session and paired source. A planner can
propose a twist, never a new task, skill identifier, or actuator target.
Times are integer milliseconds on the same monotonic simulation clock.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from mjlab_microduck.skill_contract import SkillGate

ZERO = (0., 0., 0.)
TRACKED = {"look", "follow", "approach"}
MOVING = {"follow", "approach", "search", "navigate"}
MODES = MOVING | {"look", "answer"}


@dataclass(frozen=True)
class Request:
    session: str
    source: str
    key: str
    serial: int
    mode: str
    target: str | None
    issued: int
    expires: int
    move: bool = False
    region: str = ""


@dataclass(frozen=True)
class Frame:
    number: int
    captured: int
    valid: bool
    target: str | None = None


@dataclass(frozen=True)
class Proposal:
    session: str
    source: str
    key: str
    serial: int
    issued: int
    desired: tuple[float, float, float]


@dataclass(frozen=True)
class Decision:
    state: str
    reason: str
    twist: tuple[float, float, float] = ZERO


def _valid_time(value):
    return type(value) is int and value >= 0


def _twist(value, limits):
    return (isinstance(value, tuple) and len(value) == 3
            and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                    and math.isfinite(x) and abs(x) <= lim for x, lim in zip(value, limits, strict=True))
            and value[0] >= 0.)


class TaskGate:
    """One simulated command writer. Call decide once per body control tick."""

    def __init__(self, session, source, *, limits, region, command_ms=150, frame_ms=200):
        if (not all(isinstance(x, str) and x for x in (session, source, region))
                or len(limits) != 3 or not all(math.isfinite(x) and x >= 0 for x in limits)
                or not _valid_time(command_ms) or not 0 < command_ms <= 150
                or not _valid_time(frame_ms) or not 0 < frame_ms <= 200):
            raise ValueError("Missing identity, bounds or trusted clock limits")
        self.session, self.source, self.region = session, source, region
        self.limits = tuple(limits)
        self.command_ms, self.frame_ms = command_ms, frame_ms
        self.skill = SkillGate()
        self.task: Request | None = None
        self.action: Proposal | None = None
        self.clock = -1
        self.state = "idle"
        self.last_request = self.last_action = -1
        self.issued_after = -1
        self.seen_tasks = set()
        self.sight: Frame | None = None
        self.depth: Frame | None = None
        self.good_frames = 0
        self.pause_at = None
        self.stopped = False

    def _end(self, state, reason):
        self.state = state
        self.task = self.action = self.sight = self.depth = None
        self.good_frames = 0
        self.pause_at = None
        return Decision(state, reason)

    def _time(self, now):
        if self.stopped or not _valid_time(now) or now < self.clock:
            self.stopped = True
            return self._end("closed", "clock")
        self.clock = now
        if self.task and now >= self.task.expires:
            return self._end("expired", "task_expired")
        if self.action and now >= self.action.issued + self.command_ms:
            return self._end("expired", "command_expired")
        if self.pause_at is not None and now >= self.pause_at + 3000:
            return self._end("lost", "reacquire_timeout")
        return None

    def _identity(self, packet):
        if packet.session != self.session:
            return "session"
        if packet.source != self.source:
            return "source"
        if not isinstance(packet.key, str) or not packet.key or not _valid_time(packet.serial):
            return "identity"
        return None

    def start(self, task: Request, now: int) -> str:
        problem = self._identity(task)
        if problem:
            return problem
        self._time(now)
        if self.stopped:
            return "clock"
        if task.serial <= self.last_request or task.key in self.seen_tasks:
            return "replay"
        if not (_valid_time(task.issued) and _valid_time(task.expires)
                and task.issued <= now < task.expires):
            return "task_time"
        if not isinstance(task.mode, str) or task.mode not in MODES:
            return "mode"
        if task.mode in TRACKED and not (isinstance(task.target, str) and task.target):
            return "target"
        if task.mode in MOVING and (task.move is not True or task.region != self.region):
            return "permission"
        if self.task is not None:
            return "busy"
        self.last_request = task.serial
        self.seen_tasks.add(task.key)
        self.task, self.state = task, "ready"
        self.issued_after = task.issued
        self.last_action = -1
        return "accepted"

    def propose(self, packet: Proposal, now: int) -> str:
        problem = self._identity(packet)
        if problem:
            return problem
        ended = self._time(now)
        if ended:
            return ended.reason
        if not self.task or packet.key != self.task.key:
            return "task"
        if self.task.mode not in MOVING:
            return "no_motion"
        if self.state in ("paused", "settling", "yielding"):
            return self.state
        if packet.serial <= self.last_action:
            return "replay"
        if (not _valid_time(packet.issued) or not self.issued_after <= packet.issued <= now
                or now >= packet.issued + self.command_ms
                or (self.action and packet.issued < self.action.issued)):
            return "command_time"
        if not _twist(packet.desired, self.limits):
            return "bounds"
        self.last_action, self.action = packet.serial, packet
        return "accepted"

    @staticmethod
    def _frame(previous, incoming, now, ttl):
        if incoming is None:
            if previous is None or now >= previous.captured + ttl:
                return None, "stale"
            return previous, "held"
        if (not _valid_time(incoming.number) or not _valid_time(incoming.captured)
                or not incoming.captured <= now < incoming.captured + ttl):
            return None, "age"
        if previous is not None:
            if incoming == previous:
                return previous, "held"
            if incoming.number <= previous.number or incoming.captured <= previous.captured:
                return None, "sequence"
        return incoming, "fresh"

    def decide(self, now: int, *, depth=None, sight=None, corrected=ZERO,
               clear=False, connected=True, cancel=False, reached=False, upright=True,
               wait_for_clear=False):
        """Keep task cancellation independent of the arrival of planner messages."""
        if not connected:
            self.stopped = True
            return self._end("closed", "disconnected")
        if cancel:
            return self._end("cancelled", "cancel") if self.task else Decision(self.state, "no_task")
        ended = self._time(now)
        if ended:
            return ended
        task = self.task
        if not task:
            return Decision(self.state, "no_task")
        if not upright:
            return self._end("fault", "posture")
        if task.mode not in MOVING:
            return Decision(self.state, "head_only" if task.mode == "look" else "answer")
        if self.state == "settling" or (reached and task.mode in ("approach", "navigate")):
            self.action = None
            self.state = "settling"
            if self.skill.rest_ticks < 10:
                return Decision(self.state, "settling")
            if not reached:
                return self._end("blocked", "missed_stop")
            return self._end("done", "arrived")
        if task.mode in TRACKED:
            frame, status = self._frame(self.sight, sight, now, self.frame_ms)
            if frame is not None:
                self.sight = frame
            if (frame is None or frame.valid is not True or frame.target != task.target
                    or frame.captured < task.issued):
                if self.pause_at is None:
                    self.pause_at = now
                self.good_frames = 0
                self.action = None
                self.state = "paused"
                return Decision(self.state, "target_lost")
        distance, status_depth = self._frame(self.depth, depth, now, self.frame_ms)
        if distance is None or distance.valid is not True or distance.captured < task.issued:
            return self._end("blocked", "range_" + (status_depth if distance is None else "invalid"))
        previous_depth = self.depth
        self.depth = distance
        if clear is not True:
            # A controlled navigation stop may preserve the task, never its velocity.
            # A stale frame, explicit cancel or fault is terminal as before.
            if wait_for_clear is True and task.mode == "navigate":
                self.state = "yielding"
                self.action = None
                self.good_frames = 0
                return Decision("yielding", "obstacle")
            return self._end("blocked", "clearance")
        if self.state == "yielding":
            if self.skill.rest_ticks < 10:
                self.good_frames = 0
            elif status_depth == "fresh":
                if previous_depth is None or previous_depth.number+1 != distance.number:
                    self.good_frames = 0
                self.good_frames += 1
            if self.good_frames < 3:
                return Decision("yielding", "confirming_clearance")
            self.state = "ready"
            self.good_frames = 0
            self.issued_after = now
            return Decision("ready", "cleared")
        if self.state == "paused":
            if status == "fresh" and frame.captured >= self.pause_at:
                self.good_frames += 1
            if self.good_frames < 3 or self.skill.rest_ticks < 10:
                return Decision("paused", "reacquiring")
            self.state = "ready"
            self.issued_after = now
            self.pause_at = None
            self.good_frames = 0
            self.action = None
            return Decision("ready", "reacquired")
        if not self.action:
            return Decision(self.state, "no_command")
        if not _twist(corrected, self.limits):
            return self._end("blocked", "bounds")
        if self.state == "ready" and self.skill.rest_ticks < 10:
            return Decision("ready", "waiting_for_rest")
        if self.action.desired == ZERO:
            return Decision(self.state, "zero_request")
        self.state = "active"
        return Decision("active", "released", corrected)
