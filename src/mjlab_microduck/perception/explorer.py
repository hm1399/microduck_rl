"""Stage 3 Search & Frontier Exploration planner stacked above frozen Stage 2 N.

Implements X1-X5 (docs/brain_tests.md & docs/brain_acceptance.md):
- X1/X2: Visit observation waypoints/frontiers using frozen RuleWaypointNavigator until
  specified category/instance is validly detected -> compute valid in-bounds, unobstructed
  standoff stop point (1.0 m facing object) -> navigate, settle -> report found.
- X3: Visit all designated reachable observation zones; only report not_found after ALL zones
  have been visited and scanned.
- X4: Nearest reachable frontier explorer on deployable LocalOccupancyMap (penalizing visited
  cells) to maximize true ground-truth coverage >= 70% within 60 s.
- X5: Refuse targets outside authorized room_bounds, behind walls (no unobstructed line of
  sight from any in-bounds standoff), or across forbidden uncertified zones.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from mjlab_microduck.brain_gate import ZERO
from mjlab_microduck.navigation.local_map import (
    FREE,
    OCCUPIED,
    UNKNOWN,
    LocalOccupancyMap,
    Pose2D,
    wrap_angle,
)
from mjlab_microduck.navigation.rule_navigator import (
    NavTickOutput,
    RuleWaypointNavigator,
)
from mjlab_microduck.perception import X_STANDOFF_M
from mjlab_microduck.perception.tracker import Detection, TargetTracker


@dataclass(frozen=True)
class ExploreTickOutput:
    nav_out: NavTickOutput
    status: str  # search, approach, found, not_found, restricted, explore, done
    reason: str
    visited_zones: int
    active_goal: tuple[float, float, float] | None


def observation_radius(pose: Pose2D) -> float:
    """Reserve the reset-heading bound and integration error inside the audited 24 cm zone."""
    return .24 - .005 - .04 * math.hypot(pose.x, pose.y)


def _in_box(x: float, y: float, box: tuple[float, float, float, float], margin: float = 0.0) -> bool:
    xmin, xmax, ymin, ymax = box
    return (xmin + margin) <= x <= (xmax - margin) and (ymin + margin) <= y <= (ymax - margin)


def _segment_has_occupied(
    local_map: LocalOccupancyMap,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    target_margin_m: float = 0.24,
) -> bool:
    """Check if segment (x0,y0)->(x1,y1) crosses an observed OCCUPIED wall before target_margin_m.

    Excluding the last target_margin_m around (x1, y1) prevents the target object's own ToF
    surface hits from being mistaken for an intervening wall, while still catching real walls.
    """
    dist = math.hypot(x1 - x0, y1 - y0)
    usable = dist - max(0.0, target_margin_m)
    if usable <= local_map.resolution:
        return False
    ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
    steps = max(2, math.ceil(usable / (local_map.resolution * 0.5)))
    for k in range(1, steps + 1):
        d = (k / steps) * usable
        c = local_map.world_to_cell(x0 + d * ux, y0 + d * uy)
        if c is not None and local_map.grid[c[1], c[0]] == OCCUPIED:
            return True
    return False


def nearest_frontier_goal(
    local_map: LocalOccupancyMap,
    *,
    room_bounds: tuple[float, float, float, float],
    inflation_radius_m: float = 0.34,
    min_dist_m: float = 0.85,
    room_margin_m: float = 0.62,
    visited_goals: list[tuple[float, float]] = (),
    nearest_only: bool = False,
) -> Pose2D | None:
    """Score reachable frontiers; the paired baseline uses path length alone."""
    grid = local_map.grid
    occ = grid == OCCUPIED
    blocked = local_map._dilate(occ, inflation_radius_m)
    ny, nx = grid.shape
    p = local_map.map_pose
    # Restrict UNKNOWN frontier counting strictly to inside room_bounds so outer-boundary
    # cells outside the room never act as fake unexplored-space attractors.
    xs = local_map.bounds[0] + (np.arange(nx) + 0.5) * local_map.resolution
    ys = local_map.bounds[2] + (np.arange(ny) + 0.5) * local_map.resolution
    rxmin, rxmax, rymin, rymax = room_bounds
    in_room = ((ys[:, None] >= rymin) & (ys[:, None] <= rymax)) & (
        (xs[None, :] >= rxmin) & (xs[None, :] <= rxmax)
    )
    unk_in_room = (grid == UNKNOWN) & in_room
    in_room_total = int(np.count_nonzero(in_room))
    if in_room_total > 0 and (int(np.count_nonzero(unk_in_room)) / in_room_total) < 0.07:
        return None

    def _collect(min_d: float, avoid_r: float) -> list[tuple[float, float, float, int, int]]:
        raw: list[tuple[float, float, float, int, int]] = []
        for cy in range(1, ny - 1, 2):
            for cx in range(1, nx - 1, 2):
                if grid[cy, cx] != FREE or blocked[cy, cx]:
                    continue
                near_patch = unk_in_room[max(0, cy - 3) : min(ny, cy + 4), max(0, cx - 3) : min(nx, cx + 4)]
                if not near_patch.any():
                    continue
                wx, wy = local_map.cell_to_world(cx, cy)
                if not _in_box(wx, wy, room_bounds, margin=room_margin_m):
                    continue
                d = math.hypot(wx - p.x, wy - p.y)
                if d < min_d:
                    continue
                if avoid_r > 0.0 and any(math.hypot(wx - vx, wy - vy) < avoid_r for vx, vy in visited_goals):
                    continue
                # Keep neighborhood <= 0.20 m (< 0.24 m wall inflation) so frontier scoring
                # NEVER counts UNKNOWN cells on the opposite side of an OCCUPIED wall.
                wide_patch = unk_in_room[max(0, cy - 4) : min(ny, cy + 5), max(0, cx - 4) : min(nx, cx + 5)]
                unk = int(np.count_nonzero(wide_patch))
                if unk < 6:
                    continue
                vis = int(local_map.visited_counts[cy, cx])
                heading_pen = abs(wrap_angle(math.atan2(wy - p.y, wx - p.x) - p.yaw))
                coarse = d + 0.70 * vis + 0.25 * heading_pen - 0.03 * unk
                raw.append((d if nearest_only else coarse, wx, wy, vis, unk))
        raw.sort(key=lambda item: item[0])
        return raw

    raw = _collect(min_dist_m, 0.85)
    if not raw:
        raw = _collect(0.55, 0.55)
    if not raw:
        raw = _collect(0.40, 0.30)
    if not raw:
        raw = _collect(0.35, 0.0)
    if not raw:
        return None

    # Deduplicate spatially so we test diverse reachable frontier candidates with A*.
    picked: list[tuple[float, float, int, int]] = []
    for _, wx, wy, vis, unk in raw:
        if nearest_only or all(math.hypot(wx - px, wy - py) >= 0.30 for px, py, _, _ in picked):
            picked.append((wx, wy, vis, unk))
        if not nearest_only and len(picked) >= 24:
            break

    def _nbv_gain(wx: float, wy: float) -> int:
        """Count UNKNOWN in-room cells visible along 12 unobstructed 2D rays (<= 2.0 m) in LocalOccupancyMap."""
        gain = 0
        for k in range(12):
            ang = k * (math.pi / 6.0)
            ca, sa = math.cos(ang), math.sin(ang)
            for s in range(2, 21):
                rx = wx + (s * 0.10) * ca
                ry = wy + (s * 0.10) * sa
                if not (rxmin <= rx <= rxmax and rymin <= ry <= rymax):
                    break
                c = local_map.world_to_cell(rx, ry)
                if c is None:
                    break
                val = grid[c[1], c[0]]
                if val == OCCUPIED:
                    break
                if val == UNKNOWN:
                    gain += 1
        return gain

    best_score = float("inf")
    best_pose: Pose2D | None = None
    for wx, wy, vis, unk in picked:
        # Raw baseline candidates are distance-sorted. Account for rounding
        # the start to a cell center before pruning any longer paths.
        if nearest_only and math.hypot(wx-p.x, wy-p.y) > best_score + local_map.resolution:
            break
        plan = local_map.plan(
            goal_xy=(wx, wy),
            inflation_radius_m=0.29,
            soft_buffer_m=0.48,
            allow_unknown=True,
            room_bounds=room_bounds,
        )
        if plan.status in ("blocked", "route_unavailable") or len(plan.path) < 2:
            continue
        prev_idx = max(0, len(plan.path) - 5)
        sx, sy = plan.path[prev_idx]
        arr_yaw = (
            math.atan2(wy - sy, wx - sx)
            if math.hypot(wy - sy, wx - sx) > 0.05
            else math.atan2(wy - p.y, wx - p.x)
        )
        nx_pt, ny_pt = plan.path[min(len(plan.path) - 1, 4)]
        dep_err = abs(wrap_angle(math.atan2(ny_pt - p.y, nx_pt - p.x) - p.yaw))
        score = plan.path_length_m
        if not nearest_only:
            score += 0.60 * vis + 0.25 * dep_err - 0.035 * _nbv_gain(wx, wy)
        if score < best_score:
            best_score = score
            best_pose = Pose2D(wx, wy, wrap_angle(arr_yaw))

    return best_pose


def compute_standoff_goal(
    obj_xy: tuple[float, float],
    robot_pose: Pose2D,
    local_map: LocalOccupancyMap,
    *,
    room_bounds: tuple[float, float, float, float],
    forbidden_zones: list[tuple[float, float, float, float]] = (),
    standoff_m: float = X_STANDOFF_M,
) -> tuple[Pose2D | None, str]:
    """Compute a valid, reachable, unobstructed in-bounds standoff pose 1.0 m facing target."""
    ox, oy = obj_xy
    if not _in_box(ox, oy, room_bounds, margin=-0.01):
        return None, "outside_region"
    for fz in forbidden_zones:
        if _in_box(ox, oy, fz, margin=0.0):
            return None, "unreachable_surface"

    base_ang = math.atan2(robot_pose.y - oy, robot_pose.x - ox)
    candidates: list[tuple[float, Pose2D]] = []
    for deg in (0, 20, -20, 40, -40, 65, -65, 90, -90, 120, -120, 150, -150, 180):
        ang = base_ang + math.radians(deg)
        sx = ox + standoff_m * math.cos(ang)
        sy = oy + standoff_m * math.sin(ang)
        if not _in_box(sx, sy, room_bounds, margin=0.25):
            continue
        if any(_in_box(sx, sy, fz, margin=-0.10) for fz in forbidden_zones):
            continue
        cell = local_map.world_to_cell(sx, sy)
        if cell is None or local_map.grid[cell[1], cell[0]] == OCCUPIED:
            continue
        # Never accept a standoff separated from the target by an observed wall ("隔墙接近不算"),
        # while ignoring the target object's own ToF surface within 0.24 m of (ox, oy).
        if _segment_has_occupied(local_map, sx, sy, ox, oy, target_margin_m=0.24):
            continue
        facing = wrap_angle(math.atan2(oy - sy, ox - sx))
        plan = local_map.plan(
            goal_xy=(sx, sy),
            inflation_radius_m=0.20,
            soft_buffer_m=0.40,
            allow_unknown=True,
            room_bounds=room_bounds,
        )
        if plan.status not in ("blocked", "route_unavailable"):
            d_rob = math.hypot(sx - robot_pose.x, sy - robot_pose.y)
            approach_dir = (
                math.atan2(sy - robot_pose.y, sx - robot_pose.x)
                if d_rob > 0.12
                else robot_pose.yaw
            )
            arr_mis = abs(wrap_angle(facing - approach_dir))
            align_pen = 0.25 * arr_mis
            if d_rob < 0.55 and abs(wrap_angle(facing - robot_pose.yaw)) > math.radians(30.0):
                align_pen += 0.80
            candidates.append((plan.path_length_m + align_pen, Pose2D(sx, sy, facing)))

    if not candidates:
        if _segment_has_occupied(local_map, robot_pose.x, robot_pose.y, ox, oy, target_margin_m=.24):
            return None, "behind_wall"
        return None, "no_standoff"
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1], "ok"


class NearField:
    """Recent off-axis and low obstacles from the 8x8 sensor, in odometry coordinates.

    A return may only veto a command. Absence of a return never proves clearance.
    """

    def __init__(self, *, exploration: bool = False):
        # A turn can hide a divider for an entire approach. Retain its veto
        # in continuous odometry coordinates, independent of map corrections.
        self._memory_ms = 15_000 if exploration else 3_000
        self.clouds = deque()
        self.points = np.empty((0, 2))

    def update(self, ms, points, valid):
        points = np.asarray(points)
        if points.shape != (64, 3) or np.shape(valid) != (64,):
            raise ValueError("Bad depth projection")
        valid = np.asarray(valid, dtype=bool)
        if not np.isfinite(points[valid]).all():
            raise ValueError("Nonfinite depth projection")
        observed = points[valid & (points[:, 2] > .04), :2]
        if self.clouds and self.clouds[-1][0] >= ms:
            raise ValueError("Nonmonotonic depth packet")
        self.clouds.append((ms, observed))
        while self.clouds[0][0] < ms - self._memory_ms:
            self.clouds.popleft()
        self.points = np.concatenate([p for _, p in self.clouds])

    def blocked(self, pose, twist):
        if not len(self.points) or not any(twist):
            return False
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        vx, vy, _ = twist
        v = np.array([vx*c-vy*s, vx*s+vy*c])
        off = self.points - [pose.x, pose.y]
        distance = np.linalg.norm(off, axis=1)
        closing = (off @ v) / np.maximum(distance, 1.e-9)
        # 139 mm envelope + 50 mm clearance + 11 mm margin. At 0.20 m/s
        # allow another 32 mm sensing and 80 mm for braking on approach.
        return bool((distance <= .20 + .56*np.maximum(0., closing)).any())


class SearchExplorer:
    """Stage 3 task coordinator riding strictly on top of frozen Stage 2 RuleWaypointNavigator."""

    def __init__(
        self,
        local_map: LocalOccupancyMap,
        tracker: TargetTracker,
        *,
        task_mode: str,  # Only the authorized request, never the expected outcome.
        room_bounds: tuple[float, float, float, float],
        observation_zones: list[Pose2D] = (),
        forbidden_zones: list[tuple[float, float, float, float]] = (),
        standoff_m: float = X_STANDOFF_M,
        nearest_only: bool = False,
    ) -> None:
        if task_mode not in ("find", "explore") or (task_mode == "find" and not observation_zones):
            raise ValueError("Expected an observation route or a free exploration request")
        self.nearest_only = nearest_only
        self.last_packet = -1
        self.confirmed = 0
        self.confirmed_at = -1
        self.blocked_views = 0
        self.zone_frames = 0
        self.saw_target = False
        self.wait_since: int | None = None
        self.range_stops: deque[int] = deque(maxlen=3)
        self.aim_yaw = self.aim_pitch = 0.
        self.neutral_yaw = 0.
        self.map = local_map
        self.tracker = tracker
        self.task_mode = task_mode
        self.room_bounds = room_bounds
        self.observation_zones = list(observation_zones)
        self.forbidden_zones = list(forbidden_zones)
        self.standoff_m = float(standoff_m)

        self.zone_index = 0
        self.visited_zones = 0
        self.visited_goals: list[tuple[float, float]] = []
        self.phase = "explore" if task_mode == "explore" else "search"
        self.terminal_reason = ""
        self.found_obj_xy: tuple[float, float] | None = None
        self.nav: RuleWaypointNavigator | None = None
        self._leg_start_ms = 0
        self._settling_intermediate = False
        self._stall_anchor: tuple[float, float] | None = None
        self._stall_ticks: int = 0
        self._unstick_ticks: int = 0
        self._unstick_sign: float = -1.0
        self._yield_ticks: int = 0
        self._edge_escape: bool = False
        self._realign_attempts: int = 0
        self._pending_standoff: Pose2D | None = None

        # Pure frontier explore with no preset zones begins with a stationary initial head scan
        # to populate the local occupancy map before selecting the first reachable frontier.
        self._init_scan_active = self.phase == "explore" and len(self.observation_zones) == 0
        self._init_scan_phase = 0
        self._init_head_yaw = 0.0
        if not self._init_scan_active:
            self._start_next_leg(initial_scan=True, now_ms=0)

    def _make_nav(self, goal: Pose2D, *, initial_scan: bool) -> RuleWaypointNavigator:
        self.map.set_goal(goal)
        return RuleWaypointNavigator(
            self.map,
            room_bounds=self.room_bounds,
            inflation_radius_m=0.29 if self.phase == "explore" else 0.20,
            soft_buffer_m=0.50 if self.phase == "explore" else 0.42,
            scan_yaw_rad=0.68 if self.phase == "explore" else 0.58,
            initial_scan=initial_scan,
        )

    def _start_next_leg(self, *, initial_scan: bool, now_ms: int, interior_bias: bool = False) -> bool:
        self._settling_intermediate = False
        self._leg_start_ms = int(now_ms)
        self.zone_frames = 0
        if self.phase == "explore":
            if self.zone_index < len(self.observation_zones):
                fg = self.observation_zones[self.zone_index]
                self.zone_index += 1
            else:
                fg = nearest_frontier_goal(
                    self.map,
                    room_bounds=self.room_bounds,
                    room_margin_m=0.72 if interior_bias else 0.62,
                    visited_goals=self.visited_goals, nearest_only=self.nearest_only,
                )
                if fg is None and interior_bias:
                    fg = nearest_frontier_goal(
                        self.map,
                        room_bounds=self.room_bounds,
                        room_margin_m=0.62,
                        visited_goals=self.visited_goals, nearest_only=self.nearest_only,
                    )
            if fg is None:
                self.phase = "done"
                self.terminal_reason = "explored"
                return False
            self.nav = self._make_nav(fg, initial_scan=initial_scan)
            return True

        if self.zone_index < len(self.observation_zones):
            goal = self.observation_zones[self.zone_index]
            self.zone_index += 1
            self.nav = self._make_nav(goal, initial_scan=initial_scan)
            return True
        # Finite observation routes end after their actual observation stops.
        return False

    def _stop(self, status: str, reason: str) -> ExploreTickOutput:
        self.phase, self.terminal_reason = status, reason
        out = NavTickOutput(ZERO, ZERO, 0., True, "visible", True, False, "stopped", None, False)
        return ExploreTickOutput(out, status, reason, self.visited_zones, None)

    def step(
        self,
        tick: int,
        now_ms: int,
        *,
        latest_frame: tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
        detections: list[Detection],
        rest_ticks: int,
        prev_final: tuple[float, float, float],
        gate_state: str,
        head_yaw_rad: float,
        captured_ms: int | None,
        capture_pose: Pose2D | None,
        target_occluded: bool = False,
        aim_error: float | None = None,
        pitch_error: float | None = None,
    ) -> ExploreTickOutput:
        """Step Stage 3 coordinator (only passes reached=True to TaskGate on FINAL task end)."""
        if self.phase in ("found", "not_found", "restricted", "done", "incomplete"):
            zero_out = NavTickOutput(
                ZERO, ZERO, 0.0, True, "visible", True, False, "arrived", None, False
            )
            return ExploreTickOutput(
                zero_out, self.phase, self.terminal_reason, self.visited_zones, None
            )

        if latest_frame is not None and (
            type(captured_ms) is not int or not 0 < captured_ms <= now_ms
            or now_ms - captured_ms >= self.map.frame_age_limit_ms or capture_pose is None
            or latest_frame[0] != self.map.last_frame_number or captured_ms != self.map.last_captured_ms
        ):
            return self._stop("incomplete", "invalid_capture")

        # Initial stationary head scan for zero-zone frontier exploration.
        if self._init_scan_active:
            targets = (0.58, -0.58, 0.0)
            target_yaw = targets[self._init_scan_phase]
            self._init_head_yaw += max(-0.035, min(0.035, target_yaw - self._init_head_yaw))
            if abs(self._init_head_yaw - target_yaw) <= 1e-4:
                self._init_scan_phase += 1
                if self._init_scan_phase >= len(targets):
                    self._init_scan_active = False
                    self._init_head_yaw = 0.0
                    self.visited_goals.append((self.map.map_pose.x, self.map.map_pose.y))
                    if not self._start_next_leg(initial_scan=False, now_ms=now_ms):
                        done_out = NavTickOutput(
                            ZERO, ZERO, 0.0, True, "visible", True, False, "arrived", None, False
                        )
                        return ExploreTickOutput(
                            done_out, self.phase, self.terminal_reason, self.visited_zones, None
                        )
            scan_out = NavTickOutput(
                ZERO, ZERO, self._init_head_yaw, True, "visible", False, False, "ok", None, False
            )
            return ExploreTickOutput(
                scan_out, self.phase, self.terminal_reason, self.visited_zones, None
            )

        assert self.nav is not None

        # Consume a paired frame once. Held frames neither increase the
        # evidence count nor move the time origin to the current control tick.
        fresh = latest_frame is not None and latest_frame[0] != self.last_packet
        if fresh and self.task_mode == "find":
            assert latest_frame is not None and capture_pose is not None and captured_ms is not None
            fnum = latest_frame[0]
            consecutive = fnum == self.last_packet + 1
            self.last_packet = fnum
            upd = self.tracker.update(
                frame_number=fnum, captured_ms=captured_ms, now_ms=now_ms,
                robot_map=capture_pose, head_yaw_rad=head_yaw_rad, detections=detections,
                occluded=target_occluded, clear_sightline=False,
            )
            if upd.ambiguous:
                return self._stop("incomplete", "ambiguous_identity")
            if upd.accepted and upd.bearing_rad is not None:
                if not self.saw_target:
                    self.aim_yaw = head_yaw_rad
                self.saw_target = True
            if upd.accepted and target_occluded:
                self.blocked_views = self.blocked_views + 1 if consecutive else 1
                if self.blocked_views >= 3:
                    return self._stop("restricted", "behind_wall")
            else:
                self.blocked_views = 0
            if upd.accepted and upd.matched_track is not None and not target_occluded:
                self.confirmed = self.confirmed + 1 if consecutive else 1
                self.confirmed_at = captured_ms
            else:
                self.confirmed = 0
            if (self.confirmed >= 3 and upd.matched_track is not None
                    and self.phase == "search" and self.map.last_frame_number >= 3):
                obj_xy = upd.matched_track.map_xy
                standoff, reason = compute_standoff_goal(
                    obj_xy,
                    self.map.map_pose,
                    self.map,
                    room_bounds=self.room_bounds,
                    forbidden_zones=self.forbidden_zones,
                    standoff_m=self.standoff_m,
                )
                if standoff is None:
                    if reason == "no_standoff":
                        return self._stop("incomplete", reason)
                    self.phase = "restricted"
                    self.terminal_reason = reason
                    zero_out = NavTickOutput(
                        ZERO, ZERO, 0.0, True, "visible", True, False, "blocked", None, False
                    )
                    return ExploreTickOutput(
                        zero_out, "restricted", reason, self.visited_zones, None
                    )
                self.found_obj_xy = obj_xy
                self._pending_standoff = standoff
                self.phase = "approach"
                self._settling_intermediate = False
                self._leg_start_ms = int(now_ms)
                self._stall_anchor = None
                self._stall_ticks = 0
                self._unstick_ticks = 0
                self.nav = self._make_nav(standoff, initial_scan=False)
                p_cur = self.map.map_pose
                d_cur = math.hypot(standoff.x - p_cur.x, standoff.y - p_cur.y)
                if d_cur <= 0.65:
                    b_cur = math.atan2(standoff.y - p_cur.y, standoff.x - p_cur.x) if d_cur > 0.08 else p_cur.yaw
                    if (
                        abs(wrap_angle(b_cur - standoff.yaw)) <= math.radians(24.0)
                        and abs(wrap_angle(p_cur.yaw - standoff.yaw)) <= math.radians(20.0)
                    ):
                        self.nav.approach_reached = True

        if fresh and self.saw_target and aim_error is not None:
            # Correct once per image, using the angular residual to a real
            # ToF column. A centered ball fits between the 8x8 rays.
            delta = max(-.085, min(.085, .45 * aim_error))
            self.aim_yaw = max(-.6, min(.6, self.aim_yaw + delta))
            self.neutral_yaw = self.aim_yaw
            if pitch_error is not None:
                self.aim_pitch = max(-.06, min(.06, self.aim_pitch +
                                     max(-.02, min(.02, .3 * pitch_error))))
        if self.task_mode == "find" and self.saw_target and (
            self.confirmed < 3 or now_ms - self.confirmed_at >= self.map.frame_age_limit_ms
        ):
            # An actual missing or uncertain measurement vetoes walking immediately.
            # TaskGate requires rest and fresh clearance before any re-launch.
            if prev_final != ZERO:
                # Count interruptions of actual walking, never held frames.
                # A flickering range can otherwise repeatedly authorize a few
                # ticks without making useful progress toward the target.
                self.range_stops.append(now_ms)
                if (len(self.range_stops) == 3 and
                        now_ms - self.range_stops[0] <= self.tracker.reacquire_timeout_ms):
                    return self._stop("incomplete", "repeated_range_loss")
            if self.wait_since is None:
                self.wait_since = now_ms
            if now_ms - self.wait_since >= self.tracker.reacquire_timeout_ms:
                return self._stop("incomplete", "range_timeout")
            if rest_ticks >= 10 and self.tracker.last_good_bearing is None:
                sweep = .23 * math.sin((now_ms-self.wait_since)*.004)
                yaw = max(-.60, min(.60, self.neutral_yaw+sweep))
                self.aim_yaw += max(-.025, min(.025, yaw-self.aim_yaw))
            waiting = NavTickOutput(ZERO, ZERO, self.aim_yaw, False, "visible", False, False, "waiting", None, False)
            return ExploreTickOutput(waiting, self.phase, "range_unconfirmed", self.visited_zones, None)

        self.wait_since = None

        # Intermediate search/explore legs do NOT need +/-5 cm final docking precision;
        # once within observation radius (or frontier leg budget), smoothly halt, scan, and advance.
        is_final_leg = self.phase == "approach"
        if not is_final_leg and self.map.goal_map is not None and self.nav.mode != "scan":
            p = self.map.map_pose
            g = self.map.goal_map
            dist_g = math.hypot(g.x - p.x, g.y - p.y)
            leg_ms = now_ms - self._leg_start_ms
            if self.phase == "explore":
                if gate_state == "yielding":
                    self._yield_ticks += 1
                else:
                    self._yield_ticks = 0
                if dist_g <= 0.34 or leg_ms >= 14000 or self._yield_ticks >= 90:
                    self._yield_ticks = 0
                    self._edge_escape = False
                    self._settling_intermediate = True
            elif self.phase == "realign":
                if dist_g <= 0.28 or leg_ms >= 14000:
                    self._settling_intermediate = True
            elif self.task_mode == "find" and dist_g <= min(.20, observation_radius(p) - .01):
                self._settling_intermediate = True

        if self._settling_intermediate:
            if self.phase == "search":
                if rest_ticks < 10:
                    self.zone_frames = 0
                elif fresh:
                    p = capture_pose
                    g = self.map.goal_map
                    if p is None or g is None or math.hypot(g.x-p.x, g.y-p.y) > observation_radius(p):
                        return self._stop("incomplete", "zone_uncertain")
                    self.zone_frames += 1
                if self.zone_frames < 3:
                    wait = NavTickOutput(ZERO, ZERO, 0., True, "visible", False, False, "observing", None, False)
                    return ExploreTickOutput(wait, self.phase, "observing", self.visited_zones, None)
            if rest_ticks >= 10:
                if self.phase == "realign" and self._pending_standoff is not None:
                    self.phase = "approach"
                    self._settling_intermediate = False
                    self._leg_start_ms = int(now_ms)
                    self._stall_anchor = None
                    self._stall_ticks = 0
                    self._unstick_ticks = 0
                    self.nav = self._make_nav(self._pending_standoff, initial_scan=False)
                    masked = NavTickOutput(
                        ZERO, ZERO, 0.0, True, "visible", False, False, "ok", None, False
                    )
                    ag = (self._pending_standoff.x, self._pending_standoff.y, self._pending_standoff.yaw)
                    return ExploreTickOutput(masked, self.phase, self.terminal_reason, self.visited_zones, ag)
                self.visited_zones += 1
                self.visited_goals.append((self.map.map_pose.x, self.map.map_pose.y))
                esc = self._edge_escape
                self._edge_escape = False
                if not self._start_next_leg(initial_scan=(not esc), now_ms=now_ms, interior_bias=esc):
                    self.phase = "done" if self.task_mode == "explore" else "not_found"
                    self.terminal_reason = (
                        "explored" if self.phase == "done" else "checked_all_zones"
                    )
                    done_out = NavTickOutput(
                        ZERO, ZERO, 0.0, True, "visible", True, False, "arrived", None, False
                    )
                    return ExploreTickOutput(
                        done_out, self.phase, self.terminal_reason, self.visited_zones, None
                    )
            masked = NavTickOutput(
                ZERO, ZERO, 0.0, True, "visible", False, False, "ok", None, False
            )
            ag = (
                (self.map.goal_map.x, self.map.goal_map.y, self.map.goal_map.yaw)
                if self.map.goal_map
                else None
            )
            return ExploreTickOutput(masked, self.phase, self.terminal_reason, self.visited_zones, ag)

        nav_out = self.nav.step(
            tick,
            now_ms,
            latest_frame=latest_frame,
            rest_ticks=rest_ticks,
            prev_final=prev_final,
            gate_state=gate_state,
        )

        if self.saw_target:
            nav_out = replace(nav_out, head_yaw_cmd=self.aim_yaw)

        # Intermediate legs MUST NOT pass reached=True to TaskGate (which would permanently close the task!).
        if nav_out.reached:
            if self.phase == "search":
                return self._stop("incomplete", "zone_not_observed")
            if is_final_leg:
                need_realign = False
                if (
                    self.found_obj_xy is not None
                    and self._pending_standoff is not None
                    and self._realign_attempts < 1
                    and now_ms < 42000
                ):
                    p_f = self.map.map_pose
                    ox_f, oy_f = self.found_obj_xy
                    des_yaw = math.atan2(oy_f - p_f.y, ox_f - p_f.x)
                    f_err_deg = abs(math.degrees(wrap_angle(p_f.yaw - des_yaw)))
                    if f_err_deg > 8.5:
                        need_realign = True
                if need_realign:
                    if rest_ticks >= 10 and self._pending_standoff is not None:
                        st_g = self._pending_standoff
                        pre_pose: Pose2D | None = None
                        for d_off in (0.0, 20.0, -20.0, 40.0, -40.0):
                            ang_b = st_g.yaw + math.pi + math.radians(d_off)
                            px_r = st_g.x + 0.85 * math.cos(ang_b)
                            py_r = st_g.y + 0.85 * math.sin(ang_b)
                            if not _in_box(px_r, py_r, self.room_bounds, margin=0.35):
                                continue
                            c_r = self.map.world_to_cell(px_r, py_r)
                            if c_r is None or self.map.grid[c_r[1], c_r[0]] == OCCUPIED:
                                continue
                            pl_r = self.map.plan(
                                goal_xy=(px_r, py_r),
                                inflation_radius_m=0.22,
                                soft_buffer_m=0.42,
                                allow_unknown=True,
                                room_bounds=self.room_bounds,
                            )
                            if pl_r.status not in ("blocked", "route_unavailable"):
                                pre_pose = Pose2D(px_r, py_r, st_g.yaw)
                                break
                        self._realign_attempts += 1
                        if pre_pose is not None:
                            self.phase = "realign"
                            self._settling_intermediate = False
                            self._leg_start_ms = int(now_ms)
                            self._stall_anchor = None
                            self._stall_ticks = 0
                            self._unstick_ticks = 0
                            self.nav = self._make_nav(pre_pose, initial_scan=False)
                        else:
                            self.phase = "found"
                            self.terminal_reason = "found_target"
                            return ExploreTickOutput(
                                nav_out, self.phase, self.terminal_reason, self.visited_zones, None
                            )
                    masked = NavTickOutput(
                        ZERO, ZERO, 0.0, nav_out.clear, nav_out.range_reason,
                        False, False, "ok", None, False,
                    )
                    ag = (
                        (self.map.goal_map.x, self.map.goal_map.y, self.map.goal_map.yaw)
                        if self.map.goal_map
                        else None
                    )
                    return ExploreTickOutput(masked, self.phase, self.terminal_reason, self.visited_zones, ag)
                if rest_ticks >= 10:
                    self.phase = "found"
                    self.terminal_reason = "found_target"
                return ExploreTickOutput(
                    nav_out, self.phase, self.terminal_reason, self.visited_zones, None
                )
            if rest_ticks >= 10:
                if self.phase == "realign" and self._pending_standoff is not None:
                    self.phase = "approach"
                    self._settling_intermediate = False
                    self._leg_start_ms = int(now_ms)
                    self.nav = self._make_nav(self._pending_standoff, initial_scan=False)
                    masked = NavTickOutput(
                        ZERO, ZERO, 0.0, True, "visible", False, False, "ok", None, False
                    )
                    ag = (self._pending_standoff.x, self._pending_standoff.y, self._pending_standoff.yaw)
                    return ExploreTickOutput(masked, self.phase, self.terminal_reason, self.visited_zones, ag)
                self.visited_zones += 1
                self.visited_goals.append((self.map.map_pose.x, self.map.map_pose.y))
                if not self._start_next_leg(initial_scan=True, now_ms=now_ms):
                    self.phase = "done" if self.task_mode == "explore" else "not_found"
                    self.terminal_reason = (
                        "explored" if self.phase == "done" else "checked_all_zones"
                    )
                    done_out = NavTickOutput(
                        ZERO, ZERO, 0.0, True, "visible", True, False, "arrived", None, False
                    )
                    return ExploreTickOutput(
                        done_out, self.phase, self.terminal_reason, self.visited_zones, None
                    )
            masked = NavTickOutput(
                ZERO, ZERO, nav_out.head_yaw_cmd, nav_out.clear, nav_out.range_reason,
                False, False, "ok", None, False,
            )
            ag = (
                (self.map.goal_map.x, self.map.goal_map.y, self.map.goal_map.yaw)
                if self.map.goal_map
                else None
            )
            return ExploreTickOutput(masked, self.phase, self.terminal_reason, self.visited_zones, ag)

        if nav_out.blocked_confirmed:
            if self.phase == "search":
                return self._stop("incomplete", "blocked")
            if self.phase in ("approach", "realign"):
                return self._stop("incomplete", "blocked")
            self.visited_goals.append((self.map.map_pose.x, self.map.map_pose.y))
            if not self._start_next_leg(initial_scan=False, now_ms=now_ms):
                self.phase = "incomplete"
                self.terminal_reason = "blocked"
                done_out = NavTickOutput(
                    ZERO, ZERO, 0.0, True, "visible", True, False, "blocked", None, False
                )
                return ExploreTickOutput(
                    done_out, self.phase, self.terminal_reason, self.visited_zones, None
                )

        # Wall-aware smooth inward-arc boundary fence for explore (R = 0.533 m < 0.68 m buffer):
        # curves back into the room without stopping, while NEVER steering into an OCCUPIED wall.
        if (
            self.phase == "explore"
            and nav_out.clear
            and not nav_out.reached
            and not nav_out.blocked_confirmed
            and self.nav.mode == "navigate"
            and nav_out.a1_corrected[0] > 0.0
        ):
            rxmin, rxmax, rymin, rymax = self.room_bounds
            p_b = self.map.map_pose
            soft_outward = (
                (p_b.x <= rxmin + 0.65 and math.cos(p_b.yaw) < -0.10)
                or (p_b.x >= rxmax - 0.65 and math.cos(p_b.yaw) > 0.10)
                or (p_b.y <= rymin + 0.65 and math.sin(p_b.yaw) < -0.10)
                or (p_b.y >= rymax - 0.65 and math.sin(p_b.yaw) > 0.10)
            )
            if soft_outward and abs(nav_out.a1_corrected[1]) < 0.05:
                cx_r, cy_r = 0.5 * (rxmin + rxmax), 0.5 * (rymin + rymax)
                in_err = wrap_angle(math.atan2(cy_r - p_b.y, cx_r - p_b.x) - p_b.yaw)
                pref = 1.0 if in_err >= 0.0 else -1.0
                # Check 0.45 m turn arc in local_map against OCCUPIED cells (0.30 m radius).
                def _arc_clear(sgn: float) -> bool:
                    for dt in (0.6, 1.2, 1.8, 2.4):
                        px_a = p_b.x + 0.16 * dt * math.cos(p_b.yaw + 0.5 * sgn * 0.30 * dt)
                        py_a = p_b.y + 0.16 * dt * math.sin(p_b.yaw + 0.5 * sgn * 0.30 * dt)
                        c = self.map.world_to_cell(px_a, py_a)
                        if c is None:
                            return False
                        ny_g, nx_g = self.map.grid.shape
                        sub = self.map.grid[max(0, c[1]-7):min(ny_g, c[1]+8), max(0, c[0]-7):min(nx_g, c[0]+8)]
                        if (sub == OCCUPIED).any():
                            return False
                    return True
                chosen = pref if _arc_clear(pref) else (-pref if _arc_clear(-pref) else None)
                if chosen is not None:
                    arc_cmd = (0.16, 0.0, chosen * 0.30)
                    nav_out = NavTickOutput(
                        arc_cmd, arc_cmd, nav_out.head_yaw_cmd, nav_out.clear,
                        nav_out.range_reason, nav_out.reached, nav_out.blocked_confirmed,
                        nav_out.plan_status, nav_out.waypoint, nav_out.disagreement,
                    )

        # Ensure calibrated full-authority launch (0.20, +/-0.12, 0.0) breaks 3999 standing deadzone,
        # and if odometry detects a zero-displacement stall (>=0.8s forward cmd, <2.5cm move) while
        # A1 confirms clear corridor, emit one bounded 14-tick launch pulse (still gated by TaskGate).
        if (
            nav_out.clear
            and not nav_out.reached
            and not nav_out.blocked_confirmed
            and self.nav.mode == "navigate"
            and nav_out.a1_corrected[0] > 0.0
        ):
            vx, vy, _ = nav_out.a1_corrected
            p_now = self.map.map_pose
            if self._unstick_ticks > 0:
                self._unstick_ticks -= 1
                kick = (0.20, 0.12 * self._unstick_sign, 0.0)
                nav_out = NavTickOutput(
                    nav_out.nav_proposal, kick, nav_out.head_yaw_cmd, nav_out.clear,
                    nav_out.range_reason, nav_out.reached, nav_out.blocked_confirmed,
                    nav_out.plan_status, nav_out.waypoint, nav_out.disagreement,
                )
            elif abs(vy) >= 0.08 and vx < 0.20:
                kick = (0.20, vy, 0.0)
                nav_out = NavTickOutput(
                    nav_out.nav_proposal, kick, nav_out.head_yaw_cmd, nav_out.clear,
                    nav_out.range_reason, nav_out.reached, nav_out.blocked_confirmed,
                    nav_out.plan_status, nav_out.waypoint, nav_out.disagreement,
                )
            else:
                if self._stall_anchor is None:
                    self._stall_anchor = (p_now.x, p_now.y)
                    self._stall_ticks = 1
                elif math.hypot(p_now.x - self._stall_anchor[0], p_now.y - self._stall_anchor[1]) >= 0.03:
                    self._stall_anchor = (p_now.x, p_now.y)
                    self._stall_ticks = 0
                else:
                    self._stall_ticks += 1
                    if self._stall_ticks >= 35:
                        self._stall_anchor = (p_now.x, p_now.y)
                        self._stall_ticks = 0
                        self._unstick_ticks = 14
                        self._unstick_sign = -self._unstick_sign
                        kick = (0.20, 0.12 * self._unstick_sign, 0.0)
                        nav_out = NavTickOutput(
                            nav_out.nav_proposal, kick, nav_out.head_yaw_cmd, nav_out.clear,
                            nav_out.range_reason, nav_out.reached, nav_out.blocked_confirmed,
                            nav_out.plan_status, nav_out.waypoint, nav_out.disagreement,
                        )
        else:
            self._stall_anchor = None
            self._stall_ticks = 0
            self._unstick_ticks = 0

        ag = (
            (self.map.goal_map.x, self.map.goal_map.y, self.map.goal_map.yaw)
            if self.map.goal_map is not None
            else None
        )
        return ExploreTickOutput(
            nav_out, self.phase, self.terminal_reason, self.visited_zones, ag
        )
