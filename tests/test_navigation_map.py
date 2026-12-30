"""Map & odometry counterexamples required before Stage 2 Navigation (docs/brain_tests.md).

Covers:
1. Unseen / Free / Occupied semantics + stale late-frame rejection + S2 floor-hit rejection.
2. False progress guard (normal motion vs TaskGate-zeroed vs approved-but-slipping).
3. Transform correction (T_map_odom shift while stationary) & replanning / retry exhaustion.
4. No ground-truth leakage + frozen Stage 1 Rule A1 & three-body contract verification.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from mjlab_microduck.avoidance import BODIES as AVOIDANCE_BODIES
from mjlab_microduck.navigation import BODIES, FROZEN_A1
from mjlab_microduck.navigation.local_map import (
    FREE,
    OCCUPIED,
    UNKNOWN,
    LocalOccupancyMap,
    Pose2D,
    Transform2D,
)
from mjlab_microduck.sim.tof import STATUS_NO_TARGET, STATUS_VALID, Tof, ZONES


def _flat_rays(yaw: float = 0.0) -> np.ndarray:
    """Intrinsic 8x8 VL53L5CX unit rays rotated by horizontal yaw."""
    dirs = Tof(None, 0).directions
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return dirs @ rot.T


def _raycast_boxes(
    origin_xy: tuple[float, float],
    rays: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic 2D+height box raycaster for unit-level map counterexamples."""
    ox, oy = origin_xy
    mm = np.zeros(ZONES, dtype=np.int64)
    st = np.full(ZONES, STATUS_NO_TARGET, dtype=np.int64)
    for z in range(ZONES):
        rx, ry, rz = rays[z]
        if abs(rz) >= 0.14:
            continue
        best = float("inf")
        for xmin, xmax, ymin, ymax in boxes:
            tx1 = (xmin - ox) / rx if abs(rx) > 1e-9 else (-float("inf") if xmin <= ox <= xmax else float("inf"))
            tx2 = (xmax - ox) / rx if abs(rx) > 1e-9 else (float("inf") if xmin <= ox <= xmax else -float("inf"))
            ty1 = (ymin - oy) / ry if abs(ry) > 1e-9 else (-float("inf") if ymin <= oy <= ymax else float("inf"))
            ty2 = (ymax - oy) / ry if abs(ry) > 1e-9 else (float("inf") if ymin <= oy <= ymax else -float("inf"))
            tmin = max(min(tx1, tx2), min(ty1, ty2))
            tmax = min(max(tx1, tx2), max(ty1, ty2))
            if tmax >= tmin and tmax > 0.0:
                hit = tmin if tmin > 0.0 else tmax
                if 0.09 < hit <= 4.0 and hit < best:
                    best = hit
        if math.isfinite(best):
            mm[z] = int(round(best * 1000.0))
            st[z] = STATUS_VALID
    return mm, st


def test_frozen_stage1_handoff_contract():
    assert BODIES == AVOIDANCE_BODIES
    assert FROZEN_A1["mode"] == "calibrated-rule-a1"
    assert FROZEN_A1["holdout_danger"] == 0
    assert FROZEN_A1["limits"] == (0.20, 0.12, 0.30)


def test_counterexample_1_unseen_free_occupied_and_stale_frame():
    """Unseen stays UNKNOWN; removing occluder updates only covered rays; stale frames never erase."""
    m = LocalOccupancyMap(resolution=0.05, bounds=(-1.0, 3.5, -2.0, 2.0), frame_age_limit_ms=100)
    rays = _flat_rays(0.0)
    far_wall = (2.22, 2.30, -1.5, 1.5)
    occluder = (0.97, 1.05, -0.35, 0.35)
    ray_y_at = lambda x: x * math.tan(math.radians(2.8125))

    mm1, st1 = _raycast_boxes((0.0, 0.0), rays, [occluder, far_wall])
    u1 = m.update_from_tof(
        frame_number=1, captured_ms=65, now_ms=80,
        sensor_origin_map=(0.0, 0.0), rays_map_3d=rays, mm=mm1, status=st1,
    )
    assert u1.accepted and u1.hit_cells > 0 and u1.new_observed > 0

    occ_cell = m.world_to_cell(0.97, ray_y_at(0.97))
    behind_cell = m.world_to_cell(1.60, ray_y_at(1.60))
    out_of_fov_cell = m.world_to_cell(0.50, 1.50)
    assert m.grid[occ_cell[1], occ_cell[0]] == OCCUPIED
    assert m.grid[behind_cell[1], behind_cell[0]] == UNKNOWN
    assert m.grid[out_of_fov_cell[1], out_of_fov_cell[0]] == UNKNOWN

    mm2, st2 = _raycast_boxes((0.0, 0.0), rays, [far_wall])
    u2 = m.update_from_tof(
        frame_number=2, captured_ms=130, now_ms=145,
        sensor_origin_map=(0.0, 0.0), rays_map_3d=rays, mm=mm2, status=st2,
    )
    assert u2.accepted and u2.cleared_cells > 0
    far_cell = m.world_to_cell(2.22, ray_y_at(2.22))
    assert m.grid[occ_cell[1], occ_cell[0]] == FREE
    assert m.grid[behind_cell[1], behind_cell[0]] == FREE
    assert m.grid[far_cell[1], far_cell[0]] == OCCUPIED
    assert m.grid[out_of_fov_cell[1], out_of_fov_cell[0]] == UNKNOWN

    new_bar = (1.22, 1.30, -0.35, 0.35)
    mm3, st3 = _raycast_boxes((0.0, 0.0), rays, [new_bar, far_wall])
    u3 = m.update_from_tof(
        frame_number=3, captured_ms=195, now_ms=210,
        sensor_origin_map=(0.0, 0.0), rays_map_3d=rays, mm=mm3, status=st3,
    )
    assert u3.accepted
    new_bar_cell = m.world_to_cell(1.22, ray_y_at(1.22))
    assert m.grid[new_bar_cell[1], new_bar_cell[0]] == OCCUPIED
    obs_before = m.total_observed_cells

    u_late = m.update_from_tof(
        frame_number=2, captured_ms=130, now_ms=260,
        sensor_origin_map=(0.0, 0.0), rays_map_3d=rays, mm=mm2, status=st2,
    )
    assert not u_late.accepted and u_late.reason in ("stale", "out_of_order")
    assert m.grid[new_bar_cell[1], new_bar_cell[0]] == OCCUPIED
    assert m.total_observed_cells == obs_before

    u_old_age = m.update_from_tof(
        frame_number=4, captured_ms=200, now_ms=300,
        sensor_origin_map=(0.0, 0.0), rays_map_3d=rays, mm=mm2, status=st2,
    )
    assert not u_old_age.accepted and u_old_age.reason == "stale"
    assert m.grid[new_bar_cell[1], new_bar_cell[0]] == OCCUPIED


def test_s2_floor_hits_never_become_walls():
    """Downward-tilted rays hitting z=0 floor must never paint phantom OCCUPIED walls."""
    m = LocalOccupancyMap(resolution=0.05, bounds=(-1.0, 3.5, -2.0, 2.0))
    rays = _flat_rays(0.0)
    sensor_z = 0.20
    mm = np.zeros(ZONES, dtype=np.int64)
    st = np.full(ZONES, STATUS_NO_TARGET, dtype=np.int64)
    for z in range(ZONES):
        rz = float(rays[z, 2])
        if rz < -0.02:
            d = sensor_z / (-rz)
            if 0.09 < d <= 4.0:
                mm[z] = int(round(d * 1000.0))
                st[z] = STATUS_VALID
    u = m.update_from_tof(
        frame_number=1, captured_ms=65, now_ms=80,
        sensor_origin_map=(0.0, 0.0), rays_map_3d=rays, mm=mm, status=st,
        sensor_z_m=sensor_z,
    )
    assert u.accepted and u.hit_cells == 0
    assert not (m.grid == OCCUPIED).any()


def test_counterexample_2_false_progress_normal_veto_and_slip():
    """Same forward request under (a) real motion, (b) gate veto, (c) in-place slip."""
    goal = Pose2D(1.5, 0.0, 0.0)
    rays = _flat_rays(0.0)
    mm, st = _raycast_boxes((0.0, 0.0), rays, [(2.52, 2.60, -1.0, 1.0)])

    def make_map() -> LocalOccupancyMap:
        mp = LocalOccupancyMap(resolution=0.05, bounds=(-1.0, 3.5, -2.0, 2.0))
        mp.set_goal(goal)
        mp.update_odometry(Pose2D(0.0, 0.0, 0.0), now_ms=0)
        mp.update_from_tof(
            frame_number=1, captured_ms=20, now_ms=20,
            sensor_origin_map=(0.0, 0.0), rays_map_3d=rays, mm=mm, status=st,
        )
        return mp

    m_normal, m_veto, m_slip = make_map(), make_map(), make_map()
    obs0 = m_normal.total_observed_cells

    for k in range(1, 26):
        now_ms = k * 20
        m_normal.update_odometry(
            Pose2D(0.004 * k, 0.0, 0.0), now_ms=now_ms, commanded_vx=0.20, gate_moving=True
        )
        m_veto.update_odometry(
            Pose2D(0.0, 0.0, 0.0), now_ms=now_ms, commanded_vx=0.20, gate_moving=False
        )
        m_slip.update_odometry(
            Pose2D(0.0, 0.0, 0.0), now_ms=now_ms, commanded_vx=0.20, gate_moving=True
        )

    assert m_normal.total_travel_m == pytest.approx(0.10, abs=1e-6)
    assert m_normal.actual_progress_m == pytest.approx(0.10, abs=1e-6)
    ahead_cell = m_normal.world_to_cell(0.10, 0.0)
    assert m_normal.visited_counts[ahead_cell[1], ahead_cell[0]] > 0

    for mp in (m_veto, m_slip):
        assert mp.total_travel_m == 0.0
        assert mp.actual_progress_m == 0.0
        assert mp.expected_progress_m == pytest.approx(0.10, abs=1e-6)
        assert mp.visited_counts[ahead_cell[1], ahead_cell[0]] == 0
        assert mp.total_observed_cells == obs0
        u_dup = mp.update_from_tof(
            frame_number=1, captured_ms=20, now_ms=60,
            sensor_origin_map=(0.0, 0.0), rays_map_3d=rays, mm=mm, status=st,
        )
        assert not u_dup.accepted and u_dup.new_observed == 0


def test_counterexample_3_transform_correction_and_replanning():
    """Stationary T_map_odom shift preserves relative geometry without fake coverage/speed;
    blocked corridor replans to open alternate or stops cleanly after retry budget."""
    m = LocalOccupancyMap(
        resolution=0.05, bounds=(-2.0, 4.0, -2.5, 2.5), max_replan_retries=3
    )
    m.set_goal(Pose2D(2.0, 0.0, 0.0))
    m.set_tracked_object(1.4, 0.3, speed_m_s=0.0)
    m.update_odometry(Pose2D(0.0, 0.0, 0.0), now_ms=0)
    m.update_odometry(Pose2D(0.20, 0.0, 0.0), now_ms=100, commanded_vx=0.20, gate_moving=True)
    m.update_odometry(Pose2D(0.40, 0.0, 0.0), now_ms=200, commanded_vx=0.20, gate_moving=True)

    rays = _flat_rays(0.0)
    mm, st = _raycast_boxes((0.40, 0.0), rays, [])
    m.update_from_tof(
        frame_number=1, captured_ms=200, now_ms=210,
        sensor_origin_map=(0.40, 0.0), rays_map_3d=rays, mm=mm, status=st,
    )

    rel_goal_before = (
        (m.goal_map.x - m.map_pose.x) * math.cos(-m.map_pose.yaw)
        - (m.goal_map.y - m.map_pose.y) * math.sin(-m.map_pose.yaw),
        (m.goal_map.x - m.map_pose.x) * math.sin(-m.map_pose.yaw)
        + (m.goal_map.y - m.map_pose.y) * math.cos(-m.map_pose.yaw),
    )
    obs_before = m.total_observed_cells
    travel_before = m.total_travel_m
    visits_before = len(m.visit_history)

    event = m.apply_transform(Transform2D(0.18, -0.12, 0.15, version=1), now_ms=250)
    assert event["delta_coverage"] == 0
    assert event["delta_travel_m"] == 0.0
    assert event["arrival_triggered"] is False
    assert event["tracked_speed_m_s"] == 0.0
    assert m.total_observed_cells == obs_before
    assert m.total_travel_m == travel_before
    assert len(m.visit_history) == visits_before

    rel_goal_after = (
        (m.goal_map.x - m.map_pose.x) * math.cos(-m.map_pose.yaw)
        - (m.goal_map.y - m.map_pose.y) * math.sin(-m.map_pose.yaw),
        (m.goal_map.x - m.map_pose.x) * math.sin(-m.map_pose.yaw)
        + (m.goal_map.y - m.map_pose.y) * math.cos(-m.map_pose.yaw),
    )
    assert math.hypot(
        rel_goal_after[0] - rel_goal_before[0], rel_goal_after[1] - rel_goal_before[1]
    ) < 1e-9

    m2 = LocalOccupancyMap(
        resolution=0.05, bounds=(-1.0, 3.5, -2.0, 2.0), max_replan_retries=3
    )
    m2.set_goal(Pose2D(2.2, 0.0, 0.0))
    m2.update_odometry(Pose2D(0.0, 0.0, 0.0), now_ms=0)
    p0 = m2.plan(inflation_radius_m=0.20, room_bounds=(-0.8, 3.0, -1.5, 1.5))
    assert p0.status == "ok" and p0.waypoint is not None

    for y in np.arange(-1.5, 0.36, 0.04):
        c = m2.world_to_cell(1.0, float(y))
        if c:
            m2.grid[c[1], c[0]] = OCCUPIED
    p1 = m2.plan(inflation_radius_m=0.20, room_bounds=(-0.8, 3.0, -1.5, 1.5))
    assert p1.status == "replanned" and p1.waypoint is not None
    assert max(y for _, y in p1.path) > 0.55

    for y in np.arange(0.35, 1.51, 0.04):
        c = m2.world_to_cell(1.0, float(y))
        if c:
            m2.grid[c[1], c[0]] = OCCUPIED
    r1 = m2.plan(inflation_radius_m=0.20, room_bounds=(-0.8, 3.0, -1.5, 1.5))
    r2 = m2.plan(inflation_radius_m=0.20, room_bounds=(-0.8, 3.0, -1.5, 1.5))
    r3 = m2.plan(inflation_radius_m=0.20, room_bounds=(-0.8, 3.0, -1.5, 1.5))
    assert r1.status == "blocked" and r2.status == "blocked"
    assert r3.status == "route_unavailable" and r3.retries_used == 3 and r3.waypoint is None


def test_no_ground_truth_leakage_behind_occluder():
    """Changing hidden walls behind an occluder produces bit-identical map & planner outputs."""
    rays = _flat_rays(0.0)
    occluder = (0.97, 1.05, -0.8, 0.8)
    hidden_a = (2.02, 2.10, -0.2, 0.8)
    hidden_b = (2.02, 2.10, -0.8, 0.2)

    def run_world(hidden):
        mp = LocalOccupancyMap(resolution=0.05, bounds=(-1.0, 3.5, -2.0, 2.0))
        mp.set_goal(Pose2D(2.5, 0.0, 0.0))
        mp.update_odometry(Pose2D(0.0, 0.0, 0.0), now_ms=0)
        mm, st = _raycast_boxes((0.0, 0.0), rays, [occluder, hidden])
        mp.update_from_tof(
            frame_number=1, captured_ms=65, now_ms=70,
            sensor_origin_map=(0.0, 0.0), rays_map_3d=rays, mm=mm, status=st,
        )
        return mp.grid.copy(), mp.plan(inflation_radius_m=0.20, room_bounds=(-0.8, 3.2, -1.5, 1.5))

    grid_a, plan_a = run_world(hidden_a)
    grid_b, plan_b = run_world(hidden_b)
    assert np.array_equal(grid_a, grid_b)
    assert plan_a == plan_b
