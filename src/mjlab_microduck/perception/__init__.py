"""Stage 3 deployable perception, stationary gaze (T), and search/exploration (X).

Freezes Stage 2 Waypoint Navigation N (microduck_rl @ 0fb52760, sealed holdout 180/180),
Stage 1 Calibrated Rule A1 (holdout 180/180 + 80/80), and the three companion bodies.
Never reads audit ground-truth object IDs, hidden layouts, or coordinates behind walls.
"""
from __future__ import annotations

from mjlab_microduck.navigation import BODIES, FROZEN_A1

FROZEN_N = {
    "mode": "rule-waypoint-navigator-stage2",
    "microduck_rl_commit": "0fb5276024c4f3c7955d79e11d3e7d8de16a151b",
    "dev_score": "180/180",
    "holdout_manifest_sha256": "dcaf0eb8d5b2b6ae22893bbaa27d22e40a5de6b2fdb950568e5c0b9f9a6d79d0",
    "holdout_score": "180/180",
    "holdout_danger": 0,
    "holdout_disagreements": 0,
    "holdout_pocket_revisits": 0,
    "frozen_a1": FROZEN_A1,
    "frozen_bodies": BODIES,
}

# Stage 3 acceptance thresholds (docs/brain_training.md & docs/brain_acceptance.md)
T_TRUNK_SHIFT_MAX_M = 0.015
T_TRUNK_YAW_MAX_DEG = 5.0
T_GAZE_ANGLE_MAX_DEG = 10.0
T_GAZE_IN_WINDOW_MIN_FRAC = 0.90
T_STATIC_SPEED_P95_MAX_M_S = 0.03
X_STANDOFF_M = 1.0
X_COVERAGE_MIN_FRAC = 0.70
SIGHT_AGE_LIMIT_MS = 200
