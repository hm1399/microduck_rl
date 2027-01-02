"""Stage 3 X4 & T3 memory counterexamples, T4 stale-frame guard, and frozen Stage 2 N contract."""
from __future__ import annotations

import numpy as np
import pytest

from mjlab_microduck.navigation import BODIES, FROZEN_A1
from mjlab_microduck.navigation.local_map import (
    OCCUPIED,
    LocalOccupancyMap,
    Pose2D,
    Transform2D,
)
from mjlab_microduck.navigation.rule_navigator import NavTickOutput
from mjlab_microduck.perception import FROZEN_N
from mjlab_microduck.perception.explorer import (
    NearField,
    SearchExplorer,
    compute_standoff_goal,
)
from mjlab_microduck.perception.tracker import Detection, TargetTracker


def test_frozen_stage2_n_handoff_contract():
    assert FROZEN_N["microduck_rl_commit"] == "0fb5276024c4f3c7955d79e11d3e7d8de16a151b"
    assert FROZEN_N["holdout_score"] == "180/180"
    assert FROZEN_N["holdout_danger"] == 0
    assert FROZEN_N["frozen_a1"] == FROZEN_A1
    assert FROZEN_N["frozen_bodies"] == BODIES


def test_x4_t3_memory_counterexamples_transform_occlusion_out_of_fov_and_removed():
    """Stationary transform shift creates 0 speed/travel/found; occluded & out-of-FOV keep hint;
    removed in clear view decays confidence; none fabricate motion or found."""
    tr = TargetTracker(target_category="sphere", target_color="red", target_signature="striped")
    pose = Pose2D(0.0, 0.0, 0.0)
    det = Detection("sphere", "red", "striped", 0.0, -0.10, 1.20, True, position_map_xy=(1.20, 0.0))

    u1 = tr.update(
        frame_number=1, captured_ms=65, now_ms=80,
        robot_map=pose, head_yaw_rad=0.0, detections=[det],
    )
    assert u1.accepted and u1.matched_track is not None
    tid = u1.matched_track.track_id
    conf0 = tr.tracks[tid].confidence

    # 1. Stationary map-to-odom correction -> zero fabricated speed, travel, or found!
    ev = tr.apply_transform(Transform2D(0.25, -0.15, 0.12, version=1))
    assert ev["delta_travel_m"] == 0.0
    assert ev["fabricated_speed"] == 0.0
    assert ev["found_triggered"] is False
    assert tr.tracks[tid].velocity_xy == (0.0, 0.0)

    # 2a. Occluded -> keeps old location as search_hint, preserves confidence.
    u_occ = tr.update(
        frame_number=2, captured_ms=130, now_ms=145,
        robot_map=Transform2D(0.25, -0.15, 0.12, version=1).apply_pose(pose),
        head_yaw_rad=0.0, detections=[], occluded=True, clear_sightline=False,
    )
    assert not u_occ.accepted
    assert tr.tracks[tid].status == "search_hint"
    assert tr.tracks[tid].confidence == pytest.approx(conf0)

    # 2b. Out of FOV (head turned away by 1.2 rad) -> keeps search_hint, preserves confidence.
    u_oof = tr.update(
        frame_number=3, captured_ms=195, now_ms=210,
        robot_map=Transform2D(0.25, -0.15, 0.12, version=1).apply_pose(pose),
        head_yaw_rad=1.2, detections=[], occluded=False, clear_sightline=True,
    )
    assert not u_oof.accepted
    assert tr.tracks[tid].status == "search_hint"
    assert tr.tracks[tid].confidence == pytest.approx(conf0)

    # 2c. Removed inside reliable clear FOV -> decays confidence sharply down to absent!
    pose_t = Transform2D(0.25, -0.15, 0.12, version=1).apply_pose(pose)
    for k in range(4, 7):
        tr.update(
            frame_number=k, captured_ms=k * 65, now_ms=k * 65 + 15,
            robot_map=pose_t, head_yaw_rad=0.0, detections=[],
            occluded=False, clear_sightline=True,
        )
    assert tr.tracks[tid].confidence < 0.25
    assert tr.tracks[tid].status == "absent"


def test_t3_ambiguous_crossing_refuses_to_guess_while_distinguishable_locks():
    """Indistinguishable crossing triggers ambiguous/rebind; distinguishable signature locks right ball."""
    # Ambiguous pair (same color + same signature "plain")
    tr_amb = TargetTracker(target_category="sphere", target_color="red", target_signature="plain")
    p = Pose2D(0.0, 0.0, 0.0)
    d1 = Detection("sphere", "red", "plain", 0.25, -0.1, 1.1, True, (1.06, 0.27))
    d2 = Detection("sphere", "red", "plain", -0.25, -0.1, 1.1, True, (1.06, -0.27))
    u1 = tr_amb.update(frame_number=1, captured_ms=65, now_ms=80, robot_map=p, head_yaw_rad=0.0, detections=[d1, d2])
    assert u1.accepted and not u1.ambiguous

    # Crossing overlap (bearing separation < 10 deg)
    c1 = Detection("sphere", "red", "plain", 0.02, -0.1, 1.1, True, (1.10, 0.02))
    c2 = Detection("sphere", "red", "plain", -0.02, -0.1, 1.1, True, (1.10, -0.02))
    u2 = tr_amb.update(frame_number=2, captured_ms=130, now_ms=145, robot_map=p, head_yaw_rad=0.0, detections=[c1, c2])
    assert u2.ambiguous and u2.rebind_requested

    # Only one remains after crossing -> MUST still refuse to guess!
    after = Detection("sphere", "red", "plain", 0.10, -0.1, 1.1, True, (1.09, 0.11))
    u3 = tr_amb.update(frame_number=3, captured_ms=195, now_ms=210, robot_map=p, head_yaw_rad=0.0, detections=[after])
    assert u3.ambiguous and u3.rebind_requested and u3.bearing_rad is None

    # Distinguishable pair (target_signature="striped" ignores closer "plain" distractor)
    tr_ok = TargetTracker(target_category="sphere", target_color="red", target_signature="striped")
    plain_near = Detection("sphere", "red", "plain", 0.0, -0.1, 0.8, True, (0.80, 0.0))
    striped_far = Detection("sphere", "red", "striped", 0.2, -0.1, 1.3, True, (1.27, 0.26))
    u_ok = tr_ok.update(
        frame_number=1, captured_ms=65, now_ms=80, robot_map=p, head_yaw_rad=0.0,
        detections=[plain_near, striped_far],
    )
    assert u_ok.accepted and not u_ok.ambiguous and u_ok.matched_track is not None
    assert u_ok.matched_track.signature == "striped"
    assert u_ok.matched_track.map_xy == pytest.approx((1.27, 0.26))


def test_t4_duplicate_and_stale_frames_never_count_as_multiple_sightings():
    """Three copies of the same frame count as 1 sighting; expired bearing clears after 200 ms."""
    tr = TargetTracker(target_category="sphere", target_color="red")
    p = Pose2D(0.0, 0.0, 0.0)
    det = Detection("sphere", "red", "plain", 0.15, -0.1, 1.1, True, (1.08, 0.16))

    u1 = tr.update(frame_number=1, captured_ms=65, now_ms=80, robot_map=p, head_yaw_rad=0.0, detections=[det])
    assert u1.accepted and u1.matched_track.distinct_sightings == 1

    # Two duplicate copies of frame 1 -> rejected, distinct_sightings stays 1!
    for now in (120, 160):
        ud = tr.update(frame_number=1, captured_ms=65, now_ms=now, robot_map=p, head_yaw_rad=0.0, detections=[det])
        assert not ud.accepted and ud.reason == "duplicate_or_order"
    assert tr.tracks[u1.matched_track.track_id].distinct_sightings == 1

    # After >= 200 ms age -> stale bearing cleared; after 3000 ms -> target_lost=True!
    u_exp = tr.update(frame_number=1, captured_ms=65, now_ms=280, robot_map=p, head_yaw_rad=0.0, detections=[det])
    assert not u_exp.accepted and u_exp.bearing_rad is None
    u_lost = tr.update(frame_number=1, captured_ms=65, now_ms=3400, robot_map=p, head_yaw_rad=0.0, detections=[det])
    assert u_lost.target_lost


def test_x5_out_of_bounds_and_forbidden_surface_refused():
    mp = LocalOccupancyMap(resolution=0.05, bounds=(-2.0, 4.0, -2.5, 2.5))
    mp.update_odometry(Pose2D(0.0, 0.0, 0.0), now_ms=0)
    room = (-1.5, 2.5, -1.8, 1.8)

    # Outside room bounds
    g1, r1 = compute_standoff_goal((3.0, 0.0), Pose2D(0.0, 0.0, 0.0), mp, room_bounds=room)
    assert g1 is None and r1 == "outside_region"

    # Inside forbidden uncertified drop zone
    g2, r2 = compute_standoff_goal(
        (1.5, 0.0), Pose2D(0.0, 0.0, 0.0), mp, room_bounds=room, forbidden_zones=[(1.2, 2.0, -0.5, 0.5)]
    )
    assert g2 is None and r2 == "unreachable_surface"


def test_standoff_ignores_target_own_surface_but_blocks_intervening_wall():
    """Target sphere's own ToF hit at (ox, oy) must not block deg=0 standoff, while a wall must."""
    lmap = LocalOccupancyMap(resolution=0.05, bounds=(-2.0, 3.5, -2.5, 2.5))
    lmap.update_odometry(Pose2D(0.0, 0.0, 0.0), now_ms=0)
    # Mark the target sphere's own front surface at (2.07, 0.0) OCCUPIED (8 cm before center 2.15).
    c_surf = lmap.world_to_cell(2.07, 0.0)
    assert c_surf is not None
    lmap.grid[c_surf[1], c_surf[0]] = OCCUPIED
    goal, reason = compute_standoff_goal(
        (2.15, 0.0), Pose2D(0.0, 0.0, 0.0), lmap, room_bounds=(-1.6, 3.2, -2.2, 2.2)
    )
    assert reason == "ok" and goal is not None
    assert abs(goal.x - 1.15) <= 0.05 and abs(goal.y) <= 0.05

    # Now add a real wall at x=1.50 between standoff (1.15,0) and target (2.15,0) spanning the corridor.
    for y_i in range(-16, 17):
        cw = lmap.world_to_cell(1.50, y_i * 0.05)
        if cw is not None:
            lmap.grid[cw[1], cw[0]] = OCCUPIED
    goal2, reason2 = compute_standoff_goal(
        (2.15, 0.0), Pose2D(0.0, 0.0, 0.0), lmap, room_bounds=(-1.6, 3.2, -0.75, 0.75)
    )
    assert goal2 is None and reason2 == "behind_wall"


def _observe(tracker, seq, t, xy=(1.2, .1), valid=True):
    obj = Detection("sphere", "red", "plain", .1, -.1, 1.2 if valid else None, valid, xy)
    return tracker.update(frame_number=seq, captured_ms=t, now_ms=t+5,
                          robot_map=Pose2D(0., 0., 0.), head_yaw_rad=0., detections=[obj])


def test_range_required_for_projection_and_reset_velocity_on_gap():
    t = TargetTracker()
    visual = _observe(t, 1, 70, valid=False)
    assert visual.accepted and visual.matched_track is None and t.bound_track_id is None
    for i in range(2, 5):
        assert _observe(t, i, i*65).estimated_speed_m_s is None
    assert _observe(t, 5, 335).estimated_speed_m_s == pytest.approx(0.)
    assert _observe(t, 6, 650, (1.21, .1)).estimated_speed_m_s is None
    assert _observe(t, 7, 715).estimated_speed_m_s is None


def test_far_lookalike_cannot_take_over_or_restore_an_ambiguous_track():
    t = TargetTracker()
    _observe(t, 1, 70)
    update = _observe(t, 2, 135, (2.1, .1))
    assert update.ambiguous and update.rebind_requested and update.bearing_rad is None
    assert _observe(t, 3, 200).matched_track is None
    assert t.tracks[t.bound_track_id].distinct_sightings == 1


def _explorer(mode="find"):
    mp = LocalOccupancyMap(resolution=.05, bounds=(-2., 4., -2.5, 2.5), frame_age_limit_ms=100)
    mp.update_odometry(Pose2D(0., 0., 0.), now_ms=0)
    return SearchExplorer(mp, TargetTracker(), task_mode=mode, room_bounds=(-1., 3., -2., 2.),
                          observation_zones=[Pose2D(.8, 0., 0.)])


def _step(x, seq, t, now, *, target=False, occluded=False, rest=10, previous=(0., 0., 0.)):
    mm = np.zeros(64, dtype=int)
    st = np.full(64, 255, dtype=int)
    axes = np.zeros(64)
    x.map.last_frame_number = seq
    x.map.last_captured_ms = t
    return x.step(now//20, now, latest_frame=(seq, mm, st, axes, axes),
                  captured_ms=t, capture_pose=x.map.map_pose, gate_state="ready", rest_ticks=rest,
                  head_yaw_rad=0., prev_final=previous, target_occluded=occluded,
                  detections=[Detection("sphere", "red", "plain", .1, -.1, 1.2, True, (1.2, .1))]
                  if target else [])


def test_no_task_answer_and_no_false_report_when_route_is_blocked():
    for key in ("absent", "restricted"):
        with pytest.raises(ValueError):
            _explorer(key)
    x = _explorer()
    zero = (0., 0., 0.)
    x.nav.step = lambda *a, **kw: NavTickOutput(zero, zero, 0., False, "panel", False, True,
                                                "blocked", None, False)
    out = _step(x, 1, 70, 80)
    assert out.status == "incomplete" and out.visited_zones == 0


@pytest.mark.parametrize("now", [60, 180])
def test_future_or_expired_input_cannot_start_search(now):
    x = _explorer()
    out = _step(x, 1, 70, now, target=True)
    assert out.status == "incomplete" and out.reason == "invalid_capture"
    assert not any(out.nav_out.a1_corrected)


def test_three_sightings_require_distinct_frames_and_unchanged_capture_time():
    x = _explorer()
    for now in (80, 100, 120):
        out = _step(x, 1, 70, now, target=True)
        assert out.status == "search" and not any(out.nav_out.a1_corrected)
        assert x.confirmed == 1 and x.confirmed_at == 70
    _step(x, 2, 135, 140, target=True)
    assert _step(x, 3, 200, 200, target=True).status == "approach"
    lost = _step(x, 4, 270, 280)
    assert not lost.nav_out.clear and not any(lost.nav_out.a1_corrected)
    assert x.confirmed == 0


def test_zone_visit_waits_for_rest_and_three_unique_frames():
    x = _explorer()
    x.map.update_odometry(Pose2D(.79, 0., 0.), now_ms=60)
    x.nav.mode = "navigate"
    for now in (80, 100, 120):
        assert _step(x, 1, 70, now).visited_zones == 0
    assert _step(x, 2, 135, 140, rest=9).visited_zones == 0
    assert _step(x, 3, 200, 200).visited_zones == 0
    assert _step(x, 4, 270, 280).visited_zones == 0
    out = _step(x, 5, 335, 340)
    assert out.status == "not_found" and out.visited_zones == 1


def test_exploration_retains_hidden_divider_only_as_a_bounded_veto():
    points = np.zeros((64, 3))
    points[0] = (.85, .1, .12)
    seen = np.arange(64) == 0
    missing = np.zeros(64, dtype=bool)
    pose = Pose2D(.59, .1, 0.)
    turning = (.16, 0., -.30)
    search = NearField()
    explore = NearField(exploration=True)
    for guard in (search, explore):
        guard.update(70, points, seen)
        guard.update(12_070, points, missing)
    assert not search.blocked(pose, turning)
    assert explore.blocked(pose, turning)
    assert not explore.blocked(pose, (-.16, 0., 0.))
    assert not explore.blocked(pose, (0., 0., 0.))
    explore.update(15_070, points, missing)
    assert explore.blocked(pose, turning)
    explore.update(15_071, points, missing)
    assert not explore.blocked(pose, turning)


def test_low_obstacle_guard_accounts_for_closing_motion_and_expires_points():
    guard = NearField()
    p = Pose2D(0., 0., 0.)
    points = np.zeros((64, 3))
    good = np.ones(64, dtype=bool)
    points[2] = (.28, 0., .02)  # near floor
    guard.update(70, points, good)
    assert not guard.blocked(p, (.2, 0., .3))
    points[2, 2] = .10
    guard.update(135, points, good)
    assert guard.blocked(p, (.2, 0., .3))
    assert not guard.blocked(p, (-.2, 0., 0.))
    assert guard.blocked(Pose2D(.12, 0., 0.), (.2, -.12, 0.))
    assert not guard.blocked(p, (0., 0., 0.))
    with pytest.raises(ValueError):
        guard.update(135, points, good)
    points[2, 2] = np.nan
    with pytest.raises(ValueError, match="Nonfinite depth projection"):
        guard.update(290, points, good)
    assert guard.blocked(p, (.2, 0., .3))
    guard.update(3150, points, ~good)
    assert not guard.blocked(p, (.2, 0., .3))


def test_third_range_interruption_closes_request_and_held_frames_do_not_count():
    x = _explorer()
    x.saw_target = True
    move = (.16, 0., 0.)
    for i, now in enumerate((80, 1080, 2080), 1):
        out = _step(x, i, now-10, now, previous=move, rest=0)
        assert not any(out.nav_out.a1_corrected) and len(x.range_stops) == i
        if i < 3:
            assert out.reason == "range_unconfirmed"
            _step(x, i, now-10, now+20)
            assert len(x.range_stops) == i
    assert out.status == "incomplete" and out.reason == "repeated_range_loss"
    for k in range(4, 9):
        out = _step(x, k, 2200+k*65, 2210+k*65, target=True)
        assert out.status == "incomplete" and not any(out.nav_out.a1_corrected)


def test_well_separated_interruptions_do_not_accumulate_forever():
    x = _explorer()
    x.saw_target = True
    for i, now in enumerate((80, 1880, 3680), 1):
        x.wait_since = None  # restored between independent failures
        out = _step(x, i, now-10, now, previous=(.16, 0., 0.), rest=0)
        assert out.reason == "range_unconfirmed" and not any(out.nav_out.a1_corrected)


def test_observation_stop_must_still_be_inside_zone_at_capture():
    x = _explorer()
    x.map.update_odometry(Pose2D(.79, 0., 0.), now_ms=60)
    x.nav.mode = "navigate"
    assert _step(x, 1, 70, 80).reason == "observing"
    x.map.update_odometry(Pose2D(1., 0., 0.), now_ms=130)
    out = _step(x, 2, 135, 140)
    assert out.status == "incomplete" and out.visited_zones == 0
    assert out.reason == "zone_uncertain"
