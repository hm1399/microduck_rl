"""10 Hz Rule-Based Waypoint Navigator stacked above frozen calibrated Rule A1 + TaskGate.

Architecture (docs/brain_plan.md & docs/brain_training.md Stage 2):
- Upper layer (10 Hz, every 5 control ticks): reads deployable LocalOccupancyMap,
  odometry-relative goal, visited memory, and ToF status -> outputs bounded twist proposal
  inside (0.20, 0.12, 0.30) plus optional stationary head-yaw scan when obstructed.
- Lower layer (50 Hz, frozen calibrated Rule A1): checks real-time ToF clearance (100 ms age
  limit), enforces calibrated 14-tick lateral launch shift and 0.16 m/s near-obstacle cap.
- Final layer (50 Hz, TaskGate): enforces session/source/TTL/freshness/posture/rest_ticks.
- All three velocity layers (nav_proposal, a1_corrected, gate_final) are returned for audit.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from mjlab_microduck.brain_gate import ZERO
from mjlab_microduck.navigation import (
    FROZEN_A1,
    NAV_CONTROL_STRIDE,
    STOP_POS_TOL_M,
    STOP_YAW_TOL_DEG,
)
from mjlab_microduck.navigation.local_map import (
    OCCUPIED,
    LocalOccupancyMap,
    PlanResult,
    wrap_angle,
)
from mjlab_microduck.sim.tof import STATUS_NO_TARGET, STATUS_VALID

LIMITS = FROZEN_A1["limits"]
LAUNCH_TICKS = int(FROZEN_A1["launch_ticks"])
BRAKE_TICKS = 37
BRAKE_SPEED = 0.091


@dataclass(frozen=True)
class NavTickOutput:
    nav_proposal: tuple[float, float, float]
    a1_corrected: tuple[float, float, float]
    head_yaw_cmd: float
    clear: bool
    range_reason: str
    reached: bool
    blocked_confirmed: bool
    plan_status: str
    waypoint: tuple[float, float] | None
    disagreement: bool


def a1_clearance_check(
    mm: np.ndarray,
    status: np.ndarray,
    vertical: np.ndarray,
    lateral: np.ndarray,
    *,
    waiting: bool = False,
    forward_dist_mm: int = 310,
    corridor_half_mm: int = 175,
    route_rad: float = 0.0,
) -> tuple[bool, bool, str]:
    """Frozen calibrated Stage 1 ToF corridor clearance check (deployable inputs only)."""
    mm, status, vertical, lateral = map(np.asarray, (mm, status, vertical, lateral))
    if any(v.shape != (64,) for v in (mm, status, vertical, lateral)):
        return False, False, "shape"
    good = (status == STATUS_VALID) & (mm > 0) & (mm <= 4000)
    empty = (status == STATUS_NO_TARGET) & (mm == 0)
    if (
        not np.isfinite(vertical).all()
        or np.any(np.abs(vertical) > 1.0)
        or not np.isfinite(lateral).all()
        or np.any(np.abs(lateral) > 1.0)
        or np.any(good & (mm < 90))
    ):
        return False, False, "invalid"
    horizon = np.abs(vertical) < 0.14
    if not (horizon & (good | empty)).reshape(8, 8).any(axis=0).all():
        return False, False, "coverage"
    lat_proj = lateral
    if route_rad:
        longitudinal = np.sqrt(np.maximum(0.0, 1.0 - vertical**2 - lateral**2))
        lat_proj = math.cos(route_rad) * lateral - math.sin(route_rad) * longitudinal
    close_limit = 235 + (25 if waiting else 0)
    close_hit = np.any(good & horizon & (mm <= close_limit) & (np.abs(mm * lat_proj) <= 155))
    if close_hit:
        return True, False, "panel"
    limit_mm = forward_dist_mm + (45 if waiting else 0)
    blocked = np.any(
        good & horizon & (mm <= limit_mm) & (np.abs(mm * lat_proj) <= corridor_half_mm)
    )
    return True, not bool(blocked), "panel" if blocked else "visible"


def a1_near_obstacle(
    mm: np.ndarray, status: np.ndarray, vertical: np.ndarray, lateral: np.ndarray
) -> bool:
    """Detect obstacle within approach speed-cap zone (0.70 m ahead, 0.28 m half-width)."""
    mm, status, vertical, lateral = map(np.asarray, (mm, status, vertical, lateral))
    good = (status == STATUS_VALID) & (mm >= 90) & (mm <= 700)
    return bool(np.any(good & (np.abs(vertical) < 0.14) & (np.abs(mm * lateral) <= 280)))


class RuleWaypointNavigator:
    """10 Hz waypoint planner + shared stopping window + frozen Rule A1 50 Hz filter."""

    def __init__(
        self,
        local_map: LocalOccupancyMap,
        *,
        room_bounds: tuple[float, float, float, float] = (-2.0, 3.6, -2.6, 2.6),
        inflation_radius_m: float = 0.20,
        soft_buffer_m: float = 0.42,
        lookahead_m: float = 0.55,
        approach_standoff_m: float = 0.48,
        brake_trigger_m: float = 0.055,
        scan_yaw_rad: float = 0.58,
        initial_scan: bool = False,
    ) -> None:
        self.map = local_map
        self.room_bounds = room_bounds
        self.inflation_radius_m = float(inflation_radius_m)
        self.soft_buffer_m = float(soft_buffer_m)
        self.lookahead_m = float(lookahead_m)
        self.approach_standoff_m = float(approach_standoff_m)
        self.brake_trigger_m = float(brake_trigger_m)
        self.scan_yaw_rad = float(scan_yaw_rad)

        self.mode = "scan" if initial_scan else "navigate"
        self.last_nav_proposal: tuple[float, float, float] = ZERO
        self.last_plan = PlanResult("ok", (), None, 0.0, 0, 0)
        self.brake_ticks = 0
        self.head_yaw = 0.0
        self.scan_phase = 0
        self.last_scan_pos: tuple[float, float] | None = None
        self.blocked_since_ms: int | None = None
        self.blocked_frames: set[int] = set()
        self.blocked_confirmed = False
        self.approach_reached = False
        self.drive_age = 0
        self.interrupted = False
        self.ever_moved = False
        self.uturn_sign: float | None = None

    def _can_scan_here(self) -> bool:
        if self.last_scan_pos is None:
            return True
        p = self.map.map_pose
        return math.hypot(p.x - self.last_scan_pos[0], p.y - self.last_scan_pos[1]) >= 0.45

    def _side_clearance_score(self, side_sign: float) -> float:
        p = self.map.map_pose
        ang = p.yaw + side_sign * (math.pi * 0.5)
        score = 0.0
        for d in (0.30, 0.50, 0.70, 0.90, 1.10):
            wx = p.x + d * math.cos(ang)
            wy = p.y + d * math.sin(ang)
            c = self.map.world_to_cell(wx, wy)
            if c is None or self.map.grid[c[1], c[0]] == OCCUPIED:
                break
            score += 1.0
        return score

    def _active_target_xy(self) -> tuple[float, float]:
        assert self.map.goal_map is not None
        g = self.map.goal_map
        pose = self.map.map_pose
        dist_goal = math.hypot(g.x - pose.x, g.y - pose.y)
        ax = g.x - self.approach_standoff_m * math.cos(g.yaw)
        ay = g.y - self.approach_standoff_m * math.sin(g.yaw)
        dist_approach = math.hypot(ax - pose.x, ay - pose.y)
        passed_approach = (pose.x - ax) * math.cos(g.yaw) + (pose.y - ay) * math.sin(g.yaw) >= 0.0
        if not self.approach_reached:
            bearing_to_goal = math.atan2(g.y - pose.y, g.x - pose.x)
            aligned = abs(wrap_angle(bearing_to_goal - g.yaw)) <= math.radians(12.0)
            if (
                dist_approach <= 0.24
                or (passed_approach and dist_goal <= self.approach_standoff_m + 0.25)
                or (dist_goal <= self.approach_standoff_m + 0.12 and aligned)
            ):
                self.approach_reached = True
            else:
                acell = self.map.world_to_cell(ax, ay)
                if acell is not None and self.map.grid[acell[1], acell[0]] != OCCUPIED:
                    return ax, ay
                self.approach_reached = True
        return g.x, g.y

    def _check_stopping_window(self) -> bool:
        assert self.map.goal_map is not None
        g = self.map.goal_map
        p = self.map.map_pose
        dist = math.hypot(g.x - p.x, g.y - p.y)
        yaw_err = abs(math.degrees(wrap_angle(g.yaw - p.yaw)))
        return dist <= STOP_POS_TOL_M and yaw_err <= STOP_YAW_TOL_DEG

    def _should_start_brake(self) -> bool:
        assert self.map.goal_map is not None
        g = self.map.goal_map
        p = self.map.map_pose
        dx = g.x - p.x
        dy = g.y - p.y
        dist = math.hypot(dx, dy)
        along = dx * math.cos(g.yaw) + dy * math.sin(g.yaw)
        if dist <= self.brake_trigger_m:
            return True
        if (
            self.approach_reached
            and dist <= 0.085
            and along <= 0.025
            and abs(math.degrees(wrap_angle(g.yaw - p.yaw))) <= 14.0
        ):
            return True
        return False

    def _plan_now(self) -> PlanResult:
        target_xy = self._active_target_xy()
        plan = self.map.plan(
            goal_xy=target_xy,
            inflation_radius_m=self.inflation_radius_m,
            soft_buffer_m=self.soft_buffer_m,
            allow_unknown=True,
            lookahead_m=self.lookahead_m,
            room_bounds=self.room_bounds,
        )
        if plan.status in ("blocked", "route_unavailable") and not self.approach_reached:
            assert self.map.goal_map is not None
            plan_direct = self.map.plan(
                goal_xy=(self.map.goal_map.x, self.map.goal_map.y),
                inflation_radius_m=self.inflation_radius_m,
                soft_buffer_m=self.soft_buffer_m,
                allow_unknown=True,
                lookahead_m=self.lookahead_m,
                room_bounds=self.room_bounds,
            )
            if plan_direct.status not in ("blocked", "route_unavailable"):
                self.approach_reached = True
                return plan_direct
        return plan

    def step(
        self,
        tick: int,
        now_ms: int,
        *,
        latest_frame: tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
        rest_ticks: int,
        prev_final: tuple[float, float, float],
        gate_state: str,
    ) -> NavTickOutput:
        """Execute one 50 Hz control step (nav replans at 10 Hz, Rule A1 filters at 50 Hz)."""
        moving_prev = any(v != 0.0 for v in prev_final)
        if moving_prev:
            self.ever_moved = True
            self.drive_age += 1
        else:
            if self.ever_moved and self.drive_age > 0:
                self.interrupted = True
            self.drive_age = 0

        if latest_frame is None:
            return NavTickOutput(
                ZERO, ZERO, 0.0, False, "initializing", False, False, "ok", None, False
            )

        frame_num, mm, status, vertical, lateral = latest_frame
        route_hint = (
            math.copysign(0.45, self.last_nav_proposal[2])
            if abs(self.last_nav_proposal[2]) >= 0.25
            else self.last_nav_proposal[2] * 1.2
        )
        valid, clear, range_reason = a1_clearance_check(
            mm,
            status,
            vertical,
            lateral,
            waiting=(gate_state == "yielding"),
            route_rad=route_hint,
        )
        near = a1_near_obstacle(mm, status, vertical, lateral)

        if self.mode == "done":
            self.head_yaw = 0.0
            return NavTickOutput(
                ZERO, ZERO, 0.0, clear, range_reason, True, False, "arrived", None, False
            )
        if self.mode == "blocked":
            self.head_yaw = 0.0
            return NavTickOutput(
                ZERO, ZERO, 0.0, False, range_reason, False, True, "blocked", None, False
            )

        if self.mode == "brake":
            self.head_yaw = 0.0
            assert self.map.goal_map is not None
            g = self.map.goal_map
            p = self.map.map_pose
            if self.brake_ticks >= BRAKE_TICKS or not clear:
                if self._check_stopping_window() or clear:
                    self.mode = "done"
                    return NavTickOutput(
                        ZERO, ZERO, 0.0, clear, range_reason, True, False, "arrived", (g.x, g.y), False
                    )
                self.mode = "navigate"
                self.brake_ticks = 0
            else:
                self.brake_ticks += 1
                yaw_rate = max(-LIMITS[2], min(LIMITS[2], 2.0 * wrap_angle(g.yaw - p.yaw)))
                cmd = (BRAKE_SPEED, 0.0, yaw_rate)
                return NavTickOutput(
                    cmd, cmd, 0.0, clear, range_reason, False, False, "ok", (g.x, g.y), False
                )

        if self.mode == "scan":
            if rest_ticks < 10 and abs(self.head_yaw) < 1e-6:
                return NavTickOutput(
                    ZERO, ZERO, 0.0, clear, range_reason, False, False, self.last_plan.status, None, False
                )
            targets = (self.scan_yaw_rad, -self.scan_yaw_rad, 0.0)
            target_yaw = targets[self.scan_phase]
            step_delta = max(-0.035, min(0.035, target_yaw - self.head_yaw))
            self.head_yaw += step_delta
            if abs(self.head_yaw - target_yaw) <= 1e-4:
                self.scan_phase += 1
                if self.scan_phase >= len(targets):
                    self.scan_phase = 0
                    self.last_scan_pos = (self.map.map_pose.x, self.map.map_pose.y)
                    self.mode = "navigate"
            self.last_plan = self._plan_now()
            return NavTickOutput(
                ZERO,
                ZERO,
                self.head_yaw,
                clear,
                range_reason,
                False,
                False,
                self.last_plan.status,
                self.last_plan.waypoint,
                False,
            )

        if abs(self.head_yaw) > 1e-4:
            self.head_yaw += max(-0.035, min(0.035, -self.head_yaw))
            return NavTickOutput(
                ZERO, ZERO, self.head_yaw, clear, range_reason, False, False, self.last_plan.status, self.last_plan.waypoint, False
            )
        self.head_yaw = 0.0

        if self._should_start_brake():
            if self._check_stopping_window() and not moving_prev and rest_ticks >= 10:
                self.mode = "done"
                return NavTickOutput(
                    ZERO, ZERO, 0.0, clear, range_reason, True, False, "arrived", None, False
                )
            self.mode = "brake"
            self.brake_ticks = 1
            assert self.map.goal_map is not None
            yaw_rate = max(
                -LIMITS[2],
                min(LIMITS[2], 2.0 * wrap_angle(self.map.goal_map.yaw - self.map.map_pose.yaw)),
            )
            cmd = (BRAKE_SPEED, 0.0, yaw_rate)
            return NavTickOutput(
                cmd, cmd, 0.0, clear, range_reason, False, False, "ok", (self.map.goal_map.x, self.map.goal_map.y), False
            )

        # 10 Hz navigation planning update.
        if tick % NAV_CONTROL_STRIDE == 0 or self.last_plan.waypoint is None:
            plan = self._plan_now()
            self.last_plan = plan

            if plan.status in ("blocked", "route_unavailable"):
                if self._can_scan_here():
                    self.mode = "scan"
                    self.scan_phase = 0
                    self.last_nav_proposal = ZERO
                    return NavTickOutput(
                        ZERO, ZERO, 0.0, False, range_reason, False, False, plan.status, None, False
                    )
                self.last_nav_proposal = ZERO
            elif plan.waypoint is not None:
                wx, wy = plan.waypoint
                p = self.map.map_pose
                assert self.map.goal_map is not None
                g = self.map.goal_map
                dx_g, dy_g = g.x - p.x, g.y - p.y
                dist_goal = math.hypot(dx_g, dy_g)
                along_g = dx_g * math.cos(g.yaw) + dy_g * math.sin(g.yaw)
                bearing = math.atan2(dy_g, dx_g)
                bearing_err = wrap_angle(bearing - g.yaw)

                # Terminal heading-blend strictly inside forward approach cone.
                if (
                    self.approach_reached
                    and dist_goal <= self.approach_standoff_m + 0.12
                    and along_g > 0.04
                    and abs(bearing_err) <= 0.45
                ):
                    blend = min(1.0, max(0.0, (dist_goal - 0.05) / 0.16))
                    desired_yaw = wrap_angle(g.yaw + bearing_err * blend)
                else:
                    desired_yaw = math.atan2(wy - p.y, wx - p.x)
                heading_err = wrap_angle(desired_yaw - p.yaw)

                if not clear and self._can_scan_here():
                    self.mode = "scan"
                    self.scan_phase = 0
                    self.last_nav_proposal = ZERO
                    return NavTickOutput(
                        ZERO, ZERO, 0.0, False, range_reason, False, False, plan.status, plan.waypoint, False
                    )

                # Use calibrated 0.16 m/s on sharp turns or final alignment for tighter R (~0.53 m).
                tight_turn = abs(heading_err) > math.radians(15.0) or dist_goal <= 0.65
                vx = (
                    FROZEN_A1["restart_speed_m_s"]
                    if (near or self.interrupted or tight_turn)
                    else LIMITS[0]
                )
                if abs(heading_err) > math.radians(14.0):
                    yaw_rate = math.copysign(LIMITS[2], heading_err)
                else:
                    yaw_rate = max(-LIMITS[2], min(LIMITS[2], 2.2 * heading_err))
                if abs(heading_err) > math.radians(110.0) and not self.approach_reached:
                    if self.uturn_sign is None:
                        left_s = self._side_clearance_score(1.0)
                        right_s = self._side_clearance_score(-1.0)
                        if abs(left_s - right_s) > 0.1:
                            self.uturn_sign = 1.0 if left_s > right_s else -1.0
                        else:
                            self.uturn_sign = math.copysign(1.0, heading_err)
                    yaw_rate = self.uturn_sign * LIMITS[2]
                else:
                    self.uturn_sign = None
                self.last_nav_proposal = (vx, 0.0, yaw_rate)

        # Confirmed blockage (N5): visible occupancy blocks all paths after full scan,
        # settled for >= 1000 ms across >= 15 distinct ToF frames.
        if (
            self.last_plan.status in ("blocked", "route_unavailable")
            and not self._can_scan_here()
            and rest_ticks >= 10
        ):
            if self.blocked_since_ms is None:
                self.blocked_since_ms = now_ms
                self.blocked_frames = {frame_num}
            else:
                self.blocked_frames.add(frame_num)
            if (now_ms - self.blocked_since_ms >= 1000) and len(self.blocked_frames) >= 15:
                self.blocked_confirmed = True
                self.mode = "blocked"
                return NavTickOutput(
                    ZERO, ZERO, 0.0, False, range_reason, False, True, "blocked", None, False
                )
        else:
            self.blocked_since_ms = None
            self.blocked_frames.clear()

        nav_prop = self.last_nav_proposal
        if nav_prop == ZERO:
            a1_cmd = ZERO
        elif not valid or not clear:
            a1_cmd = ZERO
        elif self.drive_age == 0 and rest_ticks < 10:
            a1_cmd = ZERO
        elif self.drive_age < LAUNCH_TICKS:
            side = -LIMITS[1] if nav_prop[2] < -1e-6 else LIMITS[1]
            a1_cmd = (min(LIMITS[0], nav_prop[0]), side, 0.0)
        else:
            vx = (
                min(FROZEN_A1["restart_speed_m_s"], nav_prop[0])
                if near
                else min(LIMITS[0], nav_prop[0])
            )
            a1_cmd = (vx, 0.0, max(-LIMITS[2], min(LIMITS[2], nav_prop[2])))

        disagreement = (nav_prop[0] > 0.0 and a1_cmd[0] == 0.0) or (
            nav_prop[2] * a1_cmd[2] < -1e-6
        )
        return NavTickOutput(
            nav_proposal=nav_prop,
            a1_corrected=a1_cmd,
            head_yaw_cmd=0.0,
            clear=clear,
            range_reason=range_reason,
            reached=False,
            blocked_confirmed=self.blocked_confirmed,
            plan_status=self.last_plan.status,
            waypoint=self.last_plan.waypoint,
            disagreement=disagreement,
        )
