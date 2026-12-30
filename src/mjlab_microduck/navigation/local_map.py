"""Deployable 2D local projected occupancy map, visited memory, and Dijkstra planner.

Strict invariants (verified by docs/brain_tests.md map/odometry counterexamples):
1. Three-state cells: UNKNOWN (0), FREE (1), OCCUPIED (2). Unseen space is never marked
   free or confirmed blocked. Floor hits are never projected as walls (S2).
2. Monotonic frame freshness: duplicate, out-of-order, or stale frames are rejected and
   cannot erase newer obstacle evidence or inflate coverage.
3. No false progress: visited memory and progress update strictly from measured odometry
   displacement, never from commanded velocity.
4. Transform consistency: map-to-odom correction transforms stored goal, visited history,
   and observed targets together without fabricating travel, coverage, arrival, or speed.
5. No ground-truth leakage: planning uses only cells observed by deployable ToF frames.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Iterable

import numpy as np

from mjlab_microduck.sim.tof import MAX_RANGE, STATUS_NO_TARGET, STATUS_VALID, ZONES

UNKNOWN = 0
FREE = 1
OCCUPIED = 2


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class Pose2D:
    x: float
    y: float
    yaw: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) for v in (self.x, self.y, self.yaw)):
            raise ValueError("Nonfinite Pose2D")


@dataclass(frozen=True)
class Transform2D:
    """Rigid 2D transform mapping odom coordinates into map coordinates."""

    dx: float = 0.0
    dy: float = 0.0
    dyaw: float = 0.0
    version: int = 0

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) for v in (self.dx, self.dy, self.dyaw)):
            raise ValueError("Nonfinite Transform2D")
        if type(self.version) is not int or self.version < 0:
            raise ValueError("Transform version must be a non-negative int")

    def apply_point(self, x: float, y: float) -> tuple[float, float]:
        c = math.cos(self.dyaw)
        s = math.sin(self.dyaw)
        return c * x - s * y + self.dx, s * x + c * y + self.dy

    def apply_pose(self, pose: Pose2D) -> Pose2D:
        mx, my = self.apply_point(pose.x, pose.y)
        return Pose2D(mx, my, wrap_angle(pose.yaw + self.dyaw))

    def inverse(self) -> Transform2D:
        c = math.cos(self.dyaw)
        s = math.sin(self.dyaw)
        ix = -(c * self.dx + s * self.dy)
        iy = s * self.dx - c * self.dy
        return Transform2D(ix, iy, wrap_angle(-self.dyaw), self.version)

    def compose(self, other: Transform2D) -> Transform2D:
        """Return self(other(p))."""
        nx, ny = self.apply_point(other.dx, other.dy)
        return Transform2D(nx, ny, wrap_angle(self.dyaw + other.dyaw), self.version)


@dataclass(frozen=True)
class MapUpdate:
    accepted: bool
    reason: str
    frame_number: int
    captured_ms: int
    transform_version: int
    new_observed: int
    hit_cells: int
    cleared_cells: int


@dataclass(frozen=True)
class PlanResult:
    status: str  # "ok", "replanned", "blocked", "route_unavailable", "arrived"
    path: tuple[tuple[float, float], ...]
    waypoint: tuple[float, float] | None
    path_length_m: float
    retries_used: int
    unknown_cells_on_path: int


@dataclass
class VisitRecord:
    odom_pose: Pose2D
    map_pose: Pose2D
    dwell_ticks: int
    last_ms: int


class LocalOccupancyMap:
    """2D projected occupancy grid with monotonic timestamps, visited memory, and Dijkstra."""

    def __init__(
        self,
        *,
        resolution: float = 0.05,
        bounds: tuple[float, float, float, float] = (-2.5, 4.5, -3.0, 3.0),
        frame_age_limit_ms: int = 100,
        empty_clear_range_m: float = 1.60,
        min_hit_range_m: float = 0.09,
        max_hit_range_m: float = MAX_RANGE,
        vertical_band: float = 0.14,
        floor_margin_m: float = 0.05,
        visit_spacing_m: float = 0.15,
        max_visit_history: int = 20,
        max_replan_retries: int = 5,
    ) -> None:
        if resolution <= 0 or not math.isfinite(resolution):
            raise ValueError("Invalid resolution")
        xmin, xmax, ymin, ymax = bounds
        if not (xmin < xmax and ymin < ymax):
            raise ValueError("Invalid bounds")
        self.resolution = float(resolution)
        self.bounds = (float(xmin), float(xmax), float(ymin), float(ymax))
        self.nx = int(round((xmax - xmin) / resolution))
        self.ny = int(round((ymax - ymin) / resolution))
        self.frame_age_limit_ms = int(frame_age_limit_ms)
        self.empty_clear_range_m = float(empty_clear_range_m)
        self.min_hit_range_m = float(min_hit_range_m)
        self.max_hit_range_m = float(max_hit_range_m)
        self.vertical_band = float(vertical_band)
        self.floor_margin_m = float(floor_margin_m)
        self.visit_spacing_m = float(visit_spacing_m)
        self.max_visit_history = int(max_visit_history)
        self.max_replan_retries = int(max_replan_retries)

        self.grid = np.full((self.ny, self.nx), UNKNOWN, dtype=np.uint8)
        self.cell_frame = np.full((self.ny, self.nx), -1, dtype=np.int64)
        self.cell_ms = np.full((self.ny, self.nx), -1, dtype=np.int64)
        self.visited_counts = np.zeros((self.ny, self.nx), dtype=np.int32)

        self.transform = Transform2D(0.0, 0.0, 0.0, version=0)
        self.odom_pose = Pose2D(0.0, 0.0, 0.0)
        self.map_pose = Pose2D(0.0, 0.0, 0.0)
        self._has_odom = False

        self.goal_odom: Pose2D | None = None
        self.goal_map: Pose2D | None = None
        self.tracked_object_odom: tuple[float, float] | None = None
        self.tracked_object_map: tuple[float, float] | None = None
        self.tracked_object_speed_m_s: float = 0.0

        self.last_frame_number: int = -1
        self.last_captured_ms: int = -1
        self.total_observed_cells: int = 0
        self.total_travel_m: float = 0.0
        self.last_step_displacement_m: float = 0.0
        self.expected_progress_m: float = 0.0
        self.actual_progress_m: float = 0.0
        self.visit_history: list[VisitRecord] = []

        self.replan_failures: int = 0
        self.last_plan_cells: tuple[tuple[int, int], ...] = ()
        self.audit_log: list[dict] = []

    def world_to_cell(self, x: float, y: float) -> tuple[int, int] | None:
        xmin, xmax, ymin, ymax = self.bounds
        if not (xmin <= x < xmax and ymin <= y < ymax):
            return None
        cx = int(math.floor((x - xmin) / self.resolution))
        cy = int(math.floor((y - ymin) / self.resolution))
        if 0 <= cx < self.nx and 0 <= cy < self.ny:
            return cx, cy
        return None

    def cell_to_world(self, cx: int, cy: int) -> tuple[float, float]:
        xmin, _, ymin, _ = self.bounds
        return xmin + (cx + 0.5) * self.resolution, ymin + (cy + 0.5) * self.resolution

    def set_goal(self, goal_map: Pose2D) -> None:
        self.goal_map = goal_map
        self.goal_odom = self.transform.inverse().apply_pose(goal_map)
        self.replan_failures = 0
        self.last_plan_cells = ()

    def set_tracked_object(self, x_map: float, y_map: float, *, speed_m_s: float = 0.0) -> None:
        self.tracked_object_map = (float(x_map), float(y_map))
        self.tracked_object_odom = self.transform.inverse().apply_point(x_map, y_map)
        self.tracked_object_speed_m_s = float(speed_m_s)

    def update_odometry(
        self,
        odom_pose: Pose2D,
        *,
        now_ms: int,
        commanded_vx: float = 0.0,
        gate_moving: bool = False,
        dt_s: float = 0.02,
    ) -> float:
        """Update robot pose and visited memory strictly from measured displacement."""
        prev_odom = self.odom_pose
        prev_map = self.map_pose
        self.odom_pose = odom_pose
        self.map_pose = self.transform.apply_pose(odom_pose)

        if not self._has_odom:
            self._has_odom = True
            self.last_step_displacement_m = 0.0
            self._record_visit(now_ms, moved=False, initial=True)
            return 0.0

        disp = math.hypot(odom_pose.x - prev_odom.x, odom_pose.y - prev_odom.y)
        self.last_step_displacement_m = disp
        self.expected_progress_m += max(0.0, float(commanded_vx)) * float(dt_s)

        if disp >= 1e-4:
            self.total_travel_m += disp
            if self.goal_map is not None:
                prev_d = math.hypot(self.goal_map.x - prev_map.x, self.goal_map.y - prev_map.y)
                curr_d = math.hypot(
                    self.goal_map.x - self.map_pose.x, self.goal_map.y - self.map_pose.y
                )
                self.actual_progress_m += prev_d - curr_d
            self._record_visit(now_ms, moved=True, initial=False)
        else:
            self._record_visit(now_ms, moved=False, initial=False)
        return disp

    def _record_visit(self, now_ms: int, *, moved: bool, initial: bool) -> None:
        cell = self.world_to_cell(self.map_pose.x, self.map_pose.y)
        if cell is not None and (moved or initial):
            cx, cy = cell
            self.visited_counts[cy, cx] += 1
        if not self.visit_history:
            self.visit_history.append(VisitRecord(self.odom_pose, self.map_pose, 1, now_ms))
            return
        last = self.visit_history[-1]
        step_from_last = math.hypot(
            self.odom_pose.x - last.odom_pose.x, self.odom_pose.y - last.odom_pose.y
        )
        if moved and step_from_last >= self.visit_spacing_m:
            self.visit_history.append(VisitRecord(self.odom_pose, self.map_pose, 1, now_ms))
            if len(self.visit_history) > self.max_visit_history:
                self.visit_history = self.visit_history[-self.max_visit_history :]
        else:
            last.dwell_ticks += 1
            last.last_ms = now_ms

    def apply_transform(self, new_transform: Transform2D, *, now_ms: int) -> dict:
        """Apply a map-to-odom localization correction without fabricating motion or coverage."""
        if new_transform.version <= self.transform.version:
            raise ValueError("Transform version must strictly increase")
        old = self.transform
        delta = new_transform.compose(old.inverse())
        self.transform = new_transform
        self.map_pose = new_transform.apply_pose(self.odom_pose)

        if self.goal_odom is not None:
            self.goal_map = new_transform.apply_pose(self.goal_odom)
        if self.tracked_object_odom is not None:
            self.tracked_object_map = new_transform.apply_point(*self.tracked_object_odom)
            self.tracked_object_speed_m_s = 0.0

        for rec in self.visit_history:
            rec.map_pose = new_transform.apply_pose(rec.odom_pose)

        new_visited = np.zeros_like(self.visited_counts)
        ys, xs = np.nonzero(self.visited_counts > 0)
        for cy, cx in zip(ys.tolist(), xs.tolist()):
            wx, wy = self.cell_to_world(cx, cy)
            nx, ny = delta.apply_point(wx, wy)
            nc = self.world_to_cell(nx, ny)
            if nc is not None:
                new_visited[nc[1], nc[0]] += self.visited_counts[cy, cx]
        self.visited_counts = new_visited

        new_grid = np.full_like(self.grid, UNKNOWN)
        new_frame = np.full_like(self.cell_frame, -1)
        new_ms = np.full_like(self.cell_ms, -1)
        oys, oxs = np.nonzero(self.grid != UNKNOWN)
        for cy, cx in zip(oys.tolist(), oxs.tolist()):
            wx, wy = self.cell_to_world(cx, cy)
            nx, ny = delta.apply_point(wx, wy)
            nc = self.world_to_cell(nx, ny)
            if nc is not None:
                ncx, ncy = nc
                cur_state = int(new_grid[ncy, ncx])
                src_state = int(self.grid[cy, cx])
                if cur_state == UNKNOWN or src_state == OCCUPIED:
                    new_grid[ncy, ncx] = src_state
                    new_frame[ncy, ncx] = max(int(new_frame[ncy, ncx]), int(self.cell_frame[cy, cx]))
                    new_ms[ncy, ncx] = max(int(new_ms[ncy, ncx]), int(self.cell_ms[cy, cx]))
        self.grid = new_grid
        self.cell_frame = new_frame
        self.cell_ms = new_ms

        entry = dict(
            event="transform",
            now_ms=int(now_ms),
            transform_version=new_transform.version,
            map_pose=(self.map_pose.x, self.map_pose.y, self.map_pose.yaw),
            goal_map=(self.goal_map.x, self.goal_map.y, self.goal_map.yaw) if self.goal_map else None,
            delta_coverage=0,
            delta_travel_m=0.0,
            arrival_triggered=False,
            tracked_speed_m_s=self.tracked_object_speed_m_s,
        )
        self.audit_log.append(entry)
        return entry

    def _ray_cells(
        self, x0: float, y0: float, x1: float, y1: float, *, include_end: bool
    ) -> list[tuple[int, int]]:
        dist = math.hypot(x1 - x0, y1 - y0)
        steps = max(1, int(math.ceil(dist / (self.resolution * 0.5))))
        seen: list[tuple[int, int]] = []
        last: tuple[int, int] | None = None
        end_idx = steps if include_end else max(0, steps - 1)
        for i in range(end_idx + 1):
            t = i / steps
            c = self.world_to_cell(x0 + t * (x1 - x0), y0 + t * (y1 - y0))
            if c is not None and c != last:
                seen.append(c)
                last = c
        return seen

    def update_from_tof(
        self,
        *,
        frame_number: int,
        captured_ms: int,
        now_ms: int,
        sensor_origin_map: tuple[float, float],
        rays_map_3d: np.ndarray,
        mm: Iterable[int],
        status: Iterable[int],
        completed: bool = True,
        sensor_z_m: float | None = None,
    ) -> MapUpdate:
        """Project one 15 Hz ToF frame into the 2D occupancy map using capture-time pose."""
        if (
            not completed
            or type(frame_number) is not int
            or type(captured_ms) is not int
            or type(now_ms) is not int
            or frame_number <= 0
            or captured_ms <= 0
        ):
            return MapUpdate(False, "initializing", frame_number, captured_ms, self.transform.version, 0, 0, 0)
        if captured_ms > now_ms or now_ms - captured_ms >= self.frame_age_limit_ms:
            return MapUpdate(False, "stale", frame_number, captured_ms, self.transform.version, 0, 0, 0)
        if frame_number <= self.last_frame_number or captured_ms <= self.last_captured_ms:
            return MapUpdate(False, "out_of_order", frame_number, captured_ms, self.transform.version, 0, 0, 0)

        mm_arr = np.asarray(mm, dtype=np.int64)
        st_arr = np.asarray(status, dtype=np.int64)
        rays = np.asarray(rays_map_3d, dtype=np.float64)
        if mm_arr.shape != (ZONES,) or st_arr.shape != (ZONES,) or rays.shape != (ZONES, 3):
            return MapUpdate(False, "shape", frame_number, captured_ms, self.transform.version, 0, 0, 0)
        if not np.isfinite(rays).all() or not all(math.isfinite(v) for v in sensor_origin_map):
            return MapUpdate(False, "nonfinite", frame_number, captured_ms, self.transform.version, 0, 0, 0)
        if sensor_z_m is not None and not math.isfinite(sensor_z_m):
            return MapUpdate(False, "nonfinite", frame_number, captured_ms, self.transform.version, 0, 0, 0)

        ox, oy = float(sensor_origin_map[0]), float(sensor_origin_map[1])
        self.last_frame_number = frame_number
        self.last_captured_ms = captured_ms

        frame_free: set[tuple[int, int]] = set()
        frame_occ: set[tuple[int, int]] = set()

        for z in range(ZONES):
            rx, ry, rz = float(rays[z, 0]), float(rays[z, 1]), float(rays[z, 2])
            if abs(rz) >= self.vertical_band:
                continue
            horiz = math.hypot(rx, ry)
            if horiz < 1e-6:
                continue
            ux, uy = rx / horiz, ry / horiz
            st = int(st_arr[z])
            dist_mm = int(mm_arr[z])

            if st == STATUS_VALID and self.min_hit_range_m * 1000.0 < dist_mm <= self.max_hit_range_m * 1000.0:
                dist_m = dist_mm * 0.001
                # S2: Never project floor hits as walls! Also never treat a floor hit as empty volume.
                if sensor_z_m is not None and rz < 0.0 and (sensor_z_m + dist_m * rz) <= self.floor_margin_m:
                    continue
                horiz_dist = dist_m * horiz
                hx = ox + horiz_dist * ux
                hy = oy + horiz_dist * uy
                clear_dist = max(0.0, horiz_dist - self.resolution * 0.8)
                if clear_dist > 0.0:
                    for c in self._ray_cells(
                        ox, oy, ox + clear_dist * ux, oy + clear_dist * uy, include_end=True
                    ):
                        frame_free.add(c)
                hc = self.world_to_cell(hx, hy)
                if hc is not None:
                    frame_occ.add(hc)
            elif st == STATUS_NO_TARGET and dist_mm == 0:
                # Only clear along near-horizontal empty rays that don't dip to the floor.
                if sensor_z_m is not None and rz < 0.0 and (sensor_z_m + self.empty_clear_range_m * rz) <= self.floor_margin_m:
                    continue
                clear_dist = self.empty_clear_range_m * horiz
                for c in self._ray_cells(
                    ox, oy, ox + clear_dist * ux, oy + clear_dist * uy, include_end=True
                ):
                    frame_free.add(c)

        frame_free.difference_update(frame_occ)

        new_observed = 0
        cleared = 0
        hits = 0

        for cx, cy in frame_free:
            if frame_number > self.cell_frame[cy, cx] and captured_ms > self.cell_ms[cy, cx]:
                if self.grid[cy, cx] == UNKNOWN:
                    new_observed += 1
                self.grid[cy, cx] = FREE
                self.cell_frame[cy, cx] = frame_number
                self.cell_ms[cy, cx] = captured_ms
                cleared += 1

        for cx, cy in frame_occ:
            if frame_number > self.cell_frame[cy, cx] and captured_ms > self.cell_ms[cy, cx]:
                if self.grid[cy, cx] == UNKNOWN:
                    new_observed += 1
                self.grid[cy, cx] = OCCUPIED
                self.cell_frame[cy, cx] = frame_number
                self.cell_ms[cy, cx] = captured_ms
                hits += 1

        self.total_observed_cells += new_observed
        self.audit_log.append(
            dict(
                event="tof",
                frame_number=frame_number,
                captured_ms=captured_ms,
                transform_version=self.transform.version,
                map_pose=(self.map_pose.x, self.map_pose.y, self.map_pose.yaw),
                visited_cells=int(np.count_nonzero(self.visited_counts > 0)),
                observed_cells=self.total_observed_cells,
                goal_map=(self.goal_map.x, self.goal_map.y, self.goal_map.yaw) if self.goal_map else None,
                expected_progress_m=round(self.expected_progress_m, 4),
                actual_progress_m=round(self.actual_progress_m, 4),
            )
        )
        return MapUpdate(
            True, "ok", frame_number, captured_ms, self.transform.version, new_observed, hits, cleared
        )

    def _dilate(self, mask: np.ndarray, radius_m: float) -> np.ndarray:
        if radius_m <= 0.0 or not mask.any():
            return mask.copy()
        r_cells = int(math.ceil(radius_m / self.resolution))
        yy, xx = np.ogrid[-r_cells : r_cells + 1, -r_cells : r_cells + 1]
        disk = (xx * xx + yy * yy) <= (radius_m / self.resolution + 1e-9) ** 2
        oy, ox = np.nonzero(mask)
        out = np.zeros_like(mask)
        dy_idx, dx_idx = np.nonzero(disk)
        dy_off = dy_idx - r_cells
        dx_off = dx_idx - r_cells
        for y0, x0 in zip(oy.tolist(), ox.tolist()):
            ys = y0 + dy_off
            xs = x0 + dx_off
            ok = (ys >= 0) & (ys < self.ny) & (xs >= 0) & (xs < self.nx)
            out[ys[ok], xs[ok]] = True
        return out

    def plan(
        self,
        *,
        goal_xy: tuple[float, float] | None = None,
        inflation_radius_m: float = 0.20,
        soft_buffer_m: float = 0.38,
        allow_unknown: bool = True,
        lookahead_m: float = 0.45,
        revisit_penalty: float = 0.30,
        room_bounds: tuple[float, float, float, float] | None = None,
    ) -> PlanResult:
        """Compute shortest traversable path strictly from the observed occupancy grid."""
        if goal_xy is None:
            if self.goal_map is None:
                return PlanResult("route_unavailable", (), None, 0.0, self.replan_failures, 0)
            gx, gy = self.goal_map.x, self.goal_map.y
        else:
            gx, gy = float(goal_xy[0]), float(goal_xy[1])

        start = self.world_to_cell(self.map_pose.x, self.map_pose.y)
        goal = self.world_to_cell(gx, gy)
        if start is None or goal is None:
            self.replan_failures += 1
            status = "route_unavailable" if self.replan_failures >= self.max_replan_retries else "blocked"
            return PlanResult(status, (), None, 0.0, self.replan_failures, 0)

        if math.hypot(gx - self.map_pose.x, gy - self.map_pose.y) <= 0.05:
            return PlanResult("arrived", ((gx, gy),), (gx, gy), 0.0, self.replan_failures, 0)

        occ = self.grid == OCCUPIED
        blocked = self._dilate(occ, inflation_radius_m)
        soft = self._dilate(occ, max(soft_buffer_m, inflation_radius_m)) if soft_buffer_m > inflation_radius_m else np.zeros_like(occ)

        if room_bounds is not None:
            rxmin, rxmax, rymin, rymax = room_bounds
            xs = self.bounds[0] + (np.arange(self.nx) + 0.5) * self.resolution
            ys = self.bounds[2] + (np.arange(self.ny) + 0.5) * self.resolution
            outside = (xs[None, :] < rxmin) | (xs[None, :] > rxmax) | (ys[:, None] < rymin) | (ys[:, None] > rymax)
            blocked |= outside

        # Never trap the robot on its immediate footprint if it skirted an inflation ring
        # (direct OCCUPIED cells always remain blocked).
        sx, sy = start
        if not occ[sy, sx]:
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nx_c, ny_c = sx + dx, sy + dy
                    if 0 <= nx_c < self.nx and 0 <= ny_c < self.ny and not occ[ny_c, nx_c]:
                        blocked[ny_c, nx_c] = False

        if blocked[goal[1], goal[0]]:
            self.replan_failures += 1
            status = "route_unavailable" if self.replan_failures >= self.max_replan_retries else "blocked"
            return PlanResult(status, (), None, 0.0, self.replan_failures, 0)

        previous_invalid = bool(
            self.last_plan_cells and any(blocked[cy, cx] for cx, cy in self.last_plan_cells)
        )

        inf = float("inf")
        dist = np.full((self.ny, self.nx), inf, dtype=np.float64)
        parent: dict[tuple[int, int], tuple[int, int]] = {}
        dist[sy, sx] = 0.0
        heap: list[tuple[float, int, int]] = [(0.0, sx, sy)]
        neighbors = (
            (1, 0, 1.0),
            (-1, 0, 1.0),
            (0, 1, 1.0),
            (0, -1, 1.0),
            (1, 1, math.sqrt(2.0)),
            (1, -1, math.sqrt(2.0)),
            (-1, 1, math.sqrt(2.0)),
            (-1, -1, math.sqrt(2.0)),
        )
        grid = self.grid
        visits = self.visited_counts
        nx, ny = self.nx, self.ny

        found = False
        while heap:
            cost, cx, cy = heapq.heappop(heap)
            if cost > dist[cy, cx]:
                continue
            if (cx, cy) == goal:
                found = True
                break
            for dx, dy, step_cost in neighbors:
                nx_c, ny_c = cx + dx, cy + dy
                if not (0 <= nx_c < nx and 0 <= ny_c < ny):
                    continue
                if blocked[ny_c, nx_c]:
                    continue
                if dx != 0 and dy != 0 and (blocked[cy, nx_c] or blocked[ny_c, cx]):
                    continue
                state = int(grid[ny_c, nx_c])
                if state == UNKNOWN and not allow_unknown:
                    continue
                mult = 1.0 if state == FREE else 1.35
                if soft[ny_c, nx_c]:
                    mult += 6.0
                if revisit_penalty > 0.0 and visits[ny_c, nx_c] > 0:
                    mult += revisit_penalty * min(4, int(visits[ny_c, nx_c]))
                nc = cost + step_cost * mult
                if nc < dist[ny_c, nx_c]:
                    dist[ny_c, nx_c] = nc
                    parent[(nx_c, ny_c)] = (cx, cy)
                    heapq.heappush(heap, (nc, nx_c, ny_c))

        if not found:
            self.replan_failures += 1
            status = "route_unavailable" if self.replan_failures >= self.max_replan_retries else "blocked"
            return PlanResult(status, (), None, 0.0, self.replan_failures, 0)

        cells: list[tuple[int, int]] = []
        cur = goal
        while cur != start:
            cells.append(cur)
            cur = parent[cur]
        cells.append(start)
        cells.reverse()

        world_path = tuple(self.cell_to_world(cx, cy) for cx, cy in cells)
        unknown_on_path = sum(1 for cx, cy in cells if grid[cy, cx] == UNKNOWN)
        total_len = 0.0
        waypoint = world_path[-1]
        for i in range(1, len(world_path)):
            seg = math.hypot(
                world_path[i][0] - world_path[i - 1][0],
                world_path[i][1] - world_path[i - 1][1],
            )
            total_len += seg
            if total_len >= lookahead_m and waypoint == world_path[-1]:
                waypoint = world_path[i]

        self.last_plan_cells = tuple(cells)
        self.replan_failures = 0
        status = "replanned" if previous_invalid else "ok"
        return PlanResult(status, world_path, waypoint, total_len, 0, unknown_on_path)

    def local_patch(self, size: int = 32) -> np.ndarray:
        """Extract robot-centered 3-channel (free, occupied, visited) deployable grid patch."""
        half = size // 2
        patch = np.zeros((3, size, size), dtype=np.float32)
        center = self.world_to_cell(self.map_pose.x, self.map_pose.y)
        if center is None:
            return patch
        c = math.cos(self.map_pose.yaw)
        s = math.sin(self.map_pose.yaw)
        for py in range(size):
            ly = (py - half) * self.resolution
            for px in range(size):
                lx = (px - half) * self.resolution
                wx = self.map_pose.x + c * lx - s * ly
                wy = self.map_pose.y + s * lx + c * ly
                cell = self.world_to_cell(wx, wy)
                if cell is None:
                    continue
                gx, gy = cell
                st = int(self.grid[gy, gx])
                if st == FREE:
                    patch[0, py, px] = 1.0
                elif st == OCCUPIED:
                    patch[1, py, px] = 1.0
                patch[2, py, px] = min(1.0, float(self.visited_counts[gy, gx]) / 5.0)
        return patch
