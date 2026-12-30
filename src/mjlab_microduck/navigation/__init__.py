"""Stage 2 deployable map, odometry guard, and waypoint navigation (N).

Freezes the calibrated Stage 1 Rule A1 + three companion body policies (3999/2999/4999).
Never reads audit world obstacle coordinates, hidden maps, or scenario IDs.
"""
from __future__ import annotations

TASK_PREFIX = "Mjlab-Navigation-N"
BODIES = {
    "velocity-sym-v1": "926f39a56f7da60f739b0a168bdcdbd03af7a3c41eb6d93d813d4794f05b9af9",
    "sitstand-level-v3": "8ffab2d1143e401514f0018672dc6983597038f900a498d58572996a314730f4",
    "standup-alldir-v3": "9d51ee0e433ed657b8b507bfe843403adea887b75f8a42040ee254db89a8a451",
}
FROZEN_A1 = {
    "mode": "calibrated-rule-a1",
    "safety": "C2-flat-panels-v3",
    "holdout_manifest_sha256": "985b9d76be2e03874668802362f492302188fa31fda5d65f32930d352c767aa2",
    "holdout_main": "180/180",
    "holdout_paired": "80/80",
    "holdout_danger": 0,
    "limits": (0.20, 0.12, 0.30),
    "launch_ticks": 14,
    "restart_speed_m_s": 0.16,
    "frame_age_limit_ms": 100,
    "command_ttl_ms": 150,
    "frozen_bodies": BODIES,
}
NAV_HZ = 10
CONTROL_HZ = 50
PHYSICS_HZ = 200
TOF_HZ = 15
NAV_CONTROL_STRIDE = CONTROL_HZ // NAV_HZ  # 5 control ticks (100 ms) per nav decision
STOP_POS_TOL_M = 0.10
STOP_YAW_TOL_DEG = 10.0
MIN_CLEARANCE_M = 0.05
