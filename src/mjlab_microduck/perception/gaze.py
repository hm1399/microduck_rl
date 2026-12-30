"""Stage 3 stationary head-only gaze controller (T1-T4).

Always commands ZERO locomotion twist (vx=vy=yaw_rate=0) while smoothly steering the
4-DOF head joints (neck_pitch, head_pitch, head_yaw, head_roll) within calibrated bounds
so trunk translation stays <= 15 mm and trunk yaw stays <= 5 deg.
"""
from __future__ import annotations

import math

HEAD_YAW_MAX = 0.72
HEAD_PITCH_MIN = -0.25
HEAD_PITCH_MAX = 0.42
MAX_STEP_RAD = 0.045  # ~2.6 deg per 20 ms control tick (smooth, zero body recoil)


class StationaryGazeController:
    """50 Hz head-only controller for T1 (sweep), T2 (track), T3 (ambiguous stop), T4 (fault)."""

    def __init__(self, *, mode: str = "track") -> None:
        self.mode = mode  # "track", "sweep", "fixed"
        self.head_yaw = 0.0
        self.head_pitch = 0.0

    def _slew(self, current: float, target: float, limit: float) -> float:
        delta = max(-limit, min(limit, target - current))
        return current + delta

    def step(
        self,
        tick: int,
        *,
        bearing_rad: float | None = None,
        elevation_rad: float | None = None,
        return_neutral: bool = False,
        ambiguous: bool = False,
    ) -> tuple[float, float, float, float]:
        """Return (neck_pitch, head_pitch, head_yaw, head_roll) command at 50 Hz."""
        if return_neutral or ambiguous or self.mode == "fixed":
            self.head_yaw = self._slew(self.head_yaw, 0.0, MAX_STEP_RAD)
            self.head_pitch = self._slew(self.head_pitch, 0.0, MAX_STEP_RAD)
            return (0.0, self.head_pitch, self.head_yaw, 0.0)

        if self.mode == "sweep":
            # T1 smooth horizontal + slight vertical sweep over 8 s (400 ticks), then neutral.
            if tick < 400:
                phase = 2.0 * math.pi * tick / 200.0
                target_yaw = 0.32 * math.sin(phase)
                target_pitch = 0.14 * math.sin(2.0 * phase)
            else:
                target_yaw, target_pitch = 0.0, 0.0
            self.head_yaw = self._slew(self.head_yaw, target_yaw, MAX_STEP_RAD)
            self.head_pitch = self._slew(self.head_pitch, target_pitch, MAX_STEP_RAD)
            return (0.0, self.head_pitch, self.head_yaw, 0.0)

        # T2 / T3 / T4 active tracking: bearing_rad is relative to trunk forward (+left),
        # head_pitch positive looks down in MicroDuck joint convention (-elevation).
        if bearing_rad is None or elevation_rad is None:
            # No valid fresh sighting -> smoothly return toward neutral without guessing.
            self.head_yaw = self._slew(self.head_yaw, 0.0, 0.03)
            self.head_pitch = self._slew(self.head_pitch, 0.0, 0.03)
            return (0.0, self.head_pitch, self.head_yaw, 0.0)

        target_yaw = max(-HEAD_YAW_MAX, min(HEAD_YAW_MAX, bearing_rad))
        target_pitch = max(HEAD_PITCH_MIN, min(HEAD_PITCH_MAX, -elevation_rad))
        self.head_yaw = self._slew(self.head_yaw, target_yaw, MAX_STEP_RAD)
        self.head_pitch = self._slew(self.head_pitch, target_pitch, MAX_STEP_RAD)
        return (0.0, self.head_pitch, self.head_yaw, 0.0)
