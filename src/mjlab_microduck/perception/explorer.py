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

from dataclasses import dataclass
import math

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
from mjlab_microduck.navigation.rule_navigator import NavTickOutput, RuleWaypointNavigator
from mjlab_microduck.perception import X_STANDOFF_M
from mjlab_microduck.perception.tracker import Detection, TargetTracker


@dataclass(frozen=True)
class ExploreTickOutput:
    nav_out: NavTickOutput
    status: str  # search, approach, found, not_found, restricted, explore, done
    reason: str
    visited_zones: int
    active_goal: tuple[float, float, float] | None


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
    steps = max(2, int(math.ceil(usable / (local_map.resolution * 0.5))))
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
    inflation_radius_m: float = 0.24,
    min_dist_m: float = 0.70,
    room_margin_m: float = 0.58,
    visited_goals: list[tuple[float, float]] = (),
) -> Pose2D | None:
    """Pick the nearest A*-reachable frontier cell (FREE adjacent to UNKNOWN) inside room_bounds."""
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
                vis = int(local_map.visited_counts[cy, cx])
                heading_pen = abs(wrap_angle(math.atan2(wy - p.y, wx - p.x) - p.yaw))
                coarse = d + 0.70 * vis + 0.25 * heading_pen - 0.03 * unk
                raw.append((coarse, wx, wy, vis, unk))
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
        if all(math.hypot(wx - px, wy - py) >= 0.30 for px, py, _, _ in picked):
            picked.append((wx, wy, vis, unk))
        if len(picked) >= 12:
            break

    best_score = float("inf")
    best_pose: Pose2D | None = None
    for wx, wy, vis, unk in picked:
        plan = local_map.plan(
            goal_xy=(wx, wy),
            inflation_radius_m=0.20,
            soft_buffer_m=0.40,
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
        score = plan.path_length_m + 0.60 * vis + 0.25 * dep_err - 0.03 * unk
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
        return None, "behind_wall"
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1], "ok"


class SearchExplorer:
    """Stage 3 task coordinator riding strictly on top of frozen Stage 2 RuleWaypointNavigator."""

    def __init__(
        self,
        local_map: LocalOccupancyMap,
        tracker: TargetTracker,
        *,
        task_mode: str,  # "find", "absent", "explore", "restricted"
        room_bounds: tuple[float, float, float, float],
        observation_zones: list[Pose2D] = (),
        forbidden_zones: list[tuple[float, float, float, float]] = (),
        standoff_m: float = X_STANDOFF_M,
    ) -> None:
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
            initial_scan=initial_scan,
        )

    def _start_next_leg(self, *, initial_scan: bool, now_ms: int) -> bool:
        self._settling_intermediate = False
        self._leg_start_ms = int(now_ms)
        if self.phase == "explore":
            if self.zone_index < len(self.observation_zones):
                fg = self.observation_zones[self.zone_index]
                self.zone_index += 1
            else:
                fg = nearest_frontier_goal(
                    self.map,
                    room_bounds=self.room_bounds,
                    visited_goals=self.visited_goals,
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
        return False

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
    ) -> ExploreTickOutput:
        """Step Stage 3 coordinator (only passes reached=True to TaskGate on FINAL task end)."""
        if self.phase in ("found", "not_found", "restricted", "done"):
            zero_out = NavTickOutput(
                ZERO, ZERO, 0.0, True, "visible", True, False, "arrived", None, False
            )
            return ExploreTickOutput(
                zero_out, self.phase, self.terminal_reason, self.visited_zones, None
            )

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

        # Update deployable tracker on fresh camera/ToF frame (wait until initial scan finishes
        # mapping nearby barriers before evaluating behind-wall standoff feasibility!).
        if latest_frame is not None and self.task_mode != "explore":
            fnum = latest_frame[0]
            upd = self.tracker.update(
                frame_number=fnum,
                captured_ms=now_ms,
                now_ms=now_ms,
                robot_map=self.map.map_pose,
                head_yaw_rad=head_yaw_rad,
                detections=detections,
                valid_frame=True,
                clear_sightline=True,
            )
            if (
                upd.accepted
                and upd.matched_track is not None
                and upd.matched_track.status == "visible"
                and self.phase == "search"
                and (self.nav.mode != "scan" or self.map.last_frame_number >= 20)
            ):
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
                    self.phase = "restricted"
                    self.terminal_reason = reason
                    zero_out = NavTickOutput(
                        ZERO, ZERO, 0.0, True, "visible", True, False, "blocked", None, False
                    )
                    return ExploreTickOutput(
                        zero_out, "restricted", reason, self.visited_zones, None
                    )
                self.found_obj_xy = obj_xy
                self.phase = "approach"
                self._settling_intermediate = False
                self._leg_start_ms = int(now_ms)
                self.nav = self._make_nav(standoff, initial_scan=False)

        # Intermediate search/explore legs do NOT need +/-5 cm final docking precision;
        # once within observation radius (or frontier leg budget), smoothly halt, scan, and advance.
        is_final_leg = self.phase == "approach"
        if not is_final_leg and self.map.goal_map is not None and self.nav.mode != "scan":
            p = self.map.map_pose
            g = self.map.goal_map
            dist_g = math.hypot(g.x - p.x, g.y - p.y)
            leg_ms = now_ms - self._leg_start_ms
            if self.phase == "explore":
                if dist_g <= 0.34 or leg_ms >= 14000:
                    self._settling_intermediate = True
            elif self.task_mode == "find":
                if (dist_g <= 0.24 and abs(wrap_angle(g.yaw - p.yaw)) <= 0.45) or leg_ms >= 16000:
                    self._settling_intermediate = True
            elif self.task_mode == "absent":
                if dist_g <= 0.24:
                    self._settling_intermediate = True

        if self._settling_intermediate:
            if rest_ticks >= 10:
                self.visited_zones += 1
                self.visited_goals.append((self.map.map_pose.x, self.map.map_pose.y))
                if not self._start_next_leg(initial_scan=True, now_ms=now_ms):
                    self.phase = "done" if self.phase == "explore" else "not_found"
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

        # Intermediate legs MUST NOT pass reached=True to TaskGate (which would permanently close the task!).
        if nav_out.reached:
            if is_final_leg:
                if rest_ticks >= 10:
                    self.phase = "found"
                    self.terminal_reason = "found_target"
                return ExploreTickOutput(
                    nav_out, self.phase, self.terminal_reason, self.visited_zones, None
                )
            if rest_ticks >= 10:
                self.visited_zones += 1
                self.visited_goals.append((self.map.map_pose.x, self.map.map_pose.y))
                if not self._start_next_leg(initial_scan=True, now_ms=now_ms):
                    self.phase = "done" if self.phase == "explore" else "not_found"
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
            if self.phase == "approach":
                self.phase = "restricted"
                self.terminal_reason = "behind_wall"
                done_out = NavTickOutput(
                    ZERO, ZERO, 0.0, True, "visible", True, False, "blocked", None, False
                )
                return ExploreTickOutput(
                    done_out, "restricted", "behind_wall", self.visited_zones, None
                )
            self.visited_goals.append((self.map.map_pose.x, self.map.map_pose.y))
            if not self._start_next_leg(initial_scan=False, now_ms=now_ms):
                self.phase = "restricted" if self.task_mode == "restricted" else "not_found"
                self.terminal_reason = "behind_wall" if self.phase == "restricted" else "blocked"
                done_out = NavTickOutput(
                    ZERO, ZERO, 0.0, True, "visible", True, False, "blocked", None, False
                )
                return ExploreTickOutput(
                    done_out, self.phase, self.terminal_reason, self.visited_zones, None
                )

        ag = (
            (self.map.goal_map.x, self.map.goal_map.y, self.map.goal_map.yaw)
            if self.map.goal_map is not None
            else None
        )
        return ExploreTickOutput(
            nav_out, self.phase, self.terminal_reason, self.visited_zones, ag
        )
