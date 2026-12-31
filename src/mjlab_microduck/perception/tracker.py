"""Deployable object memory, egomotion-compensated target tracker, and identity guard.

Implements strict Stage 3 invariants (docs/brain_tests.md X4/T3 memory counterexamples & T1-T4):
- Rejects stale (>= 200 ms), duplicate, or out-of-order frames (3 copies != 3 sightings).
- Removes self/head motion before estimating object map position and velocity (T1 P95 <= 0.03 m/s).
- Stationary T_map_odom localization correction transforms stored coordinates atomically with
  zero fabricated speed, travel, coverage, or found events.
- Distinguishes occluded / out-of-FOV (keep search_hint) vs cleared-in-view (decay confidence).
- Visual appearance matching only (never sim IDs); flags ambiguous indistinguishable crossings (T3).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from mjlab_microduck.navigation.local_map import Pose2D, Transform2D, wrap_angle
from mjlab_microduck.perception import SIGHT_AGE_LIMIT_MS


@dataclass(frozen=True)
class Detection:
    """Single deployable visual+range detection in capture-time camera/local level frame."""

    category: str  # e.g. "sphere", "box"
    color: str  # e.g. "red", "blue"
    signature: str  # observable visual feature, e.g. "plain", "striped" (never sim geom id)
    bearing_rad: float  # azimuth relative to trunk forward (+left) in capture frame
    elevation_rad: float  # elevation relative to level horizontal (+up)
    range_m: float | None  # None when range cannot be certified (look-only!)
    range_valid: bool
    position_map_xy: tuple[float, float] | None = None  # projected using capture pose + odom


@dataclass
class TrackState:
    track_id: int
    category: str
    color: str
    signature: str
    odom_xy: tuple[float, float]
    map_xy: tuple[float, float]
    velocity_xy: tuple[float, float] = (0.0, 0.0)
    confidence: float = 0.8
    last_seen_ms: int = 0
    last_frame_number: int = 0
    distinct_sightings: int = 1
    status: str = "visible"  # visible, search_hint, absent, ambiguous
    speed_history: list[float] = field(default_factory=list)
    locations: list[tuple[int, float, float]] = field(default_factory=list)


@dataclass(frozen=True)
class TrackerUpdate:
    accepted: bool
    reason: str
    frame_number: int
    captured_ms: int
    matched_track: TrackState | None
    ambiguous: bool
    rebind_requested: bool
    target_lost: bool
    bearing_rad: float | None
    elevation_rad: float | None
    estimated_speed_m_s: float | None


class TargetTracker:
    """Egomotion-compensated visual+range target tracker with X4/T3 memory counterexample guards."""

    def __init__(
        self,
        *,
        target_category: str = "sphere",
        target_color: str = "red",
        target_signature: str | None = None,
        frame_age_limit_ms: int = SIGHT_AGE_LIMIT_MS,
        fov_half_rad: float = math.radians(28.0),
        reacquire_timeout_ms: int = 3000,
        max_assoc_dist_m: float = 0.45,
        vel_alpha: float = 0.35,
    ) -> None:
        self.target_category = target_category
        self.target_color = target_color
        self.target_signature = target_signature
        self.frame_age_limit_ms = int(frame_age_limit_ms)
        self.fov_half_rad = float(fov_half_rad)
        self.reacquire_timeout_ms = int(reacquire_timeout_ms)
        self.max_assoc_dist_m = float(max_assoc_dist_m)
        self.vel_alpha = float(vel_alpha)

        self.transform = Transform2D(0.0, 0.0, 0.0, version=0)
        self.tracks: dict[int, TrackState] = {}
        self._next_id = 1
        self.bound_track_id: int | None = None
        self.ambiguous: bool = False
        self.rebind_requested: bool = False
        self.target_lost: bool = False
        self.last_frame_number: int = -1
        self.last_captured_ms: int = -1
        self.lost_since_ms: int | None = None
        self.seen_frames: set[int] = set()
        self.last_good_bearing: float | None = None
        self.last_good_elevation: float | None = None
        self.last_good_ms: int = -1
        self.indistinguishable_overlap_seen: bool = False

    def apply_transform(self, new_transform: Transform2D) -> dict:
        """Transform stored tracks atomically when T_map_odom updates while stationary."""
        if new_transform.version <= self.transform.version:
            raise ValueError("Transform version must strictly increase")
        self.transform = new_transform
        for tr in self.tracks.values():
            tr.map_xy = new_transform.apply_point(*tr.odom_xy)
            # Stationary transform shift must never fabricate object velocity.
            tr.velocity_xy = (0.0, 0.0)
            tr.locations.clear()
        return {
            "transform_version": new_transform.version,
            "delta_travel_m": 0.0,
            "fabricated_speed": 0.0,
            "found_triggered": False,
        }

    def matches(self, det: Detection) -> bool:
        if det.category != self.target_category or det.color != self.target_color:
            return False
        return self.target_signature is None or det.signature == self.target_signature

    def _project_detection(self, det: Detection, robot_map: Pose2D) -> tuple[float, float] | None:
        if (not det.range_valid or det.range_m is None or not math.isfinite(det.range_m)
                or det.range_m <= 0.0):
            return None
        if det.position_map_xy is not None:
            return det.position_map_xy if all(map(math.isfinite, det.position_map_xy)) else None
        ang = robot_map.yaw + det.bearing_rad
        horiz = det.range_m * math.cos(det.elevation_rad)
        return robot_map.x + horiz * math.cos(ang), robot_map.y + horiz * math.sin(ang)

    def _mark_unseen_bound(
        self,
        *,
        now_ms: int,
        robot_map: Pose2D,
        head_yaw_rad: float,
        occluded: bool,
        clear_sightline: bool,
    ) -> None:
        """Apply X4/T3 disappearance rules to the bound track."""
        if self.bound_track_id is None or self.bound_track_id not in self.tracks:
            return
        tr = self.tracks[self.bound_track_id]
        dx = tr.map_xy[0] - robot_map.x
        dy = tr.map_xy[1] - robot_map.y
        cam_yaw = wrap_angle(robot_map.yaw + head_yaw_rad)
        rel_ang = abs(wrap_angle(math.atan2(dy, dx) - cam_yaw))
        in_fov = rel_ang <= self.fov_half_rad

        if not in_fov or occluded:
            # Out of FOV or occluded: preserve old location as search hint only.
            tr.status = "search_hint"
            tr.velocity_xy = (0.0, 0.0)
        elif clear_sightline:
            # Inside reliable unobstructed FOV and absent: decay confidence!
            tr.confidence *= 0.45
            tr.velocity_xy = (0.0, 0.0)
            tr.status = "absent" if tr.confidence < 0.25 else "search_hint"
        else:
            tr.status = "search_hint"

    def update(
        self,
        *,
        frame_number: int,
        captured_ms: int,
        now_ms: int,
        robot_map: Pose2D,
        head_yaw_rad: float,
        detections: list[Detection],
        valid_frame: bool = True,
        occluded: bool = False,
        clear_sightline: bool = False,
    ) -> TrackerUpdate:
        """Process one camera+ToF observation frame with strict freshness & identity checks."""
        if type(now_ms) is not int or now_ms < 0:
            raise ValueError("Invalid monotonic clock")
        # Stale / duplicate / invalid frame rejection (T4).
        if (
            not valid_frame
            or type(frame_number) is not int
            or type(captured_ms) is not int
            or frame_number <= 0
            or captured_ms <= 0
        ):
            return self._handle_missing(now_ms, "invalid", frame_number, captured_ms)
        if captured_ms > now_ms or now_ms - captured_ms >= self.frame_age_limit_ms:
            return self._handle_missing(now_ms, "stale", frame_number, captured_ms)
        if frame_number <= self.last_frame_number or captured_ms <= self.last_captured_ms:
            # Duplicate or out-of-order frame NEVER increments sighting count or renews bearing.
            return self._handle_missing(now_ms, "duplicate_or_order", frame_number, captured_ms)

        self.last_frame_number = frame_number
        self.last_captured_ms = captured_ms
        self.seen_frames.add(frame_number)

        matching = [d for d in detections if self.matches(d)
                    and math.isfinite(d.bearing_rad) and math.isfinite(d.elevation_rad)]

        # Detect crossing / mutual occlusion between two visually indistinguishable targets (T3).
        if len(matching) >= 2:
            sigs = [d.signature for d in matching]
            if len(set(sigs)) < len(sigs):
                # Check if two same-signature detections are closely overlapping in bearing or 3D.
                for i in range(len(matching)):
                    for j in range(i + 1, len(matching)):
                        if matching[i].signature == matching[j].signature:
                            ang_sep = abs(wrap_angle(matching[i].bearing_rad - matching[j].bearing_rad))
                            p_i = self._project_detection(matching[i], robot_map)
                            p_j = self._project_detection(matching[j], robot_map)
                            dist_ij = (
                                math.hypot(p_i[0] - p_j[0], p_i[1] - p_j[1])
                                if (p_i and p_j)
                                else 9.9
                            )
                            if ang_sep <= math.radians(12.0) or dist_ij <= 0.25:
                                self.indistinguishable_overlap_seen = True

        if not matching:
            self._mark_unseen_bound(
                now_ms=now_ms,
                robot_map=robot_map,
                head_yaw_rad=head_yaw_rad,
                occluded=occluded,
                clear_sightline=clear_sightline,
            )
            return self._handle_missing(now_ms, "no_target", frame_number, captured_ms)

        # If two indistinguishable targets previously overlapped/occluded and now only 1 remains
        # (or 2 are still ambiguous without a distinguishing signature), refuse to guess (T3)!
        if self.indistinguishable_overlap_seen or self.rebind_requested:
            self.ambiguous = True
            self.rebind_requested = True
            if self.bound_track_id is not None and self.bound_track_id in self.tracks:
                self.tracks[self.bound_track_id].status = "ambiguous"
            self.last_good_bearing = None
            self.last_good_elevation = None
            return TrackerUpdate(
                accepted=True,
                reason="ambiguous_identity",
                frame_number=frame_number,
                captured_ms=captured_ms,
                matched_track=None,
                ambiguous=True,
                rebind_requested=True,
                target_lost=False,
                bearing_rad=None,
                elevation_rad=None,
                estimated_speed_m_s=None,
            )

        # Select best matching detection: closest to existing bound track if bound, else nearest valid.
        chosen: Detection | None = None
        if self.bound_track_id is not None and self.bound_track_id in self.tracks:
            bound = self.tracks[self.bound_track_id]
            best_d = float("inf")
            for d in matching:
                pmap = self._project_detection(d, robot_map)
                if pmap is None:
                    if chosen is None:
                        chosen = d
                    continue
                dist = math.hypot(pmap[0] - bound.map_xy[0], pmap[1] - bound.map_xy[1])
                if dist < best_d:
                    best_d = dist
                    chosen = d
            if math.isfinite(best_d) and best_d > self.max_assoc_dist_m:
                # A distant lookalike cannot inherit a previously bound identity.
                self.ambiguous = self.rebind_requested = True
                self.last_good_bearing = self.last_good_elevation = None
                bound.status = "ambiguous"
                return self._handle_missing(now_ms, "ambiguous_identity", frame_number, captured_ms)
        else:
            # First lock: if multiple indistinguishable candidates exist with no prior binding,
            # require disambiguation if target_signature is specified vs not.
            chosen = min(matching, key=lambda d: d.range_m if (d.range_valid and d.range_m) else 99.0)

        assert chosen is not None
        pmap = self._project_detection(chosen, robot_map)
        self.lost_since_ms = None
        self.target_lost = False
        self.last_good_bearing = chosen.bearing_rad
        self.last_good_elevation = chosen.elevation_rad
        self.last_good_ms = captured_ms

        est_speed: float | None = None
        if pmap is not None:
            podom = self.transform.inverse().apply_point(*pmap)
            if self.bound_track_id is not None and self.bound_track_id in self.tracks:
                tr = self.tracks[self.bound_track_id]
                # Estimate velocity from a short history of actual range
                # measurements. Differencing adjacent noisy rays exaggerates speed.
                if captured_ms - tr.last_seen_ms >= self.frame_age_limit_ms:
                    tr.locations.clear()
                    tr.velocity_xy = (0., 0.)
                tr.locations = [pt for pt in tr.locations if captured_ms - pt[0] <= 500]
                tr.locations.append((captured_ms, *pmap))
                # An isolated range or a 65 ms baseline is not a velocity.
                if len(tr.locations) >= 3 and captured_ms - tr.locations[0][0] >= 200:
                    ts, xs, ys = np.asarray(tr.locations).T
                    rel = (ts - ts.mean()) * .001
                    raw_vx = float(rel @ xs / (rel @ rel))
                    raw_vy = float(rel @ ys / (rel @ rel))
                    vx = self.vel_alpha * raw_vx + (1.0 - self.vel_alpha) * tr.velocity_xy[0]
                    vy = self.vel_alpha * raw_vy + (1.0 - self.vel_alpha) * tr.velocity_xy[1]
                    tr.velocity_xy = (vx, vy)
                    est_speed = math.hypot(vx, vy)
                    tr.speed_history.append(est_speed)
                tr.odom_xy = podom
                tr.map_xy = pmap
                tr.last_seen_ms = captured_ms
                tr.last_frame_number = frame_number
                tr.distinct_sightings += 1
                tr.confidence = min(1.0, tr.confidence + 0.15)
                tr.status = "visible"
            else:
                tid = self._next_id
                self._next_id += 1
                tr = TrackState(
                    track_id=tid,
                    category=chosen.category,
                    color=chosen.color,
                    signature=chosen.signature,
                    odom_xy=podom,
                    map_xy=pmap,
                    velocity_xy=(0.0, 0.0),
                    confidence=0.85,
                    last_seen_ms=captured_ms,
                    last_frame_number=frame_number,
                    locations=[(captured_ms, *pmap)],
                    distinct_sightings=1,
                    status="visible",
                )
                self.tracks[tid] = tr
                self.bound_track_id = tid
            matched = tr
        else:
            # Valid sight without certified range: look-only (never invent map position).
            matched = None
            if self.bound_track_id is not None:
                self.tracks[self.bound_track_id].status = "search_hint"

        return TrackerUpdate(
            accepted=True,
            reason="tracked",
            frame_number=frame_number,
            captured_ms=captured_ms,
            matched_track=matched,
            ambiguous=False,
            rebind_requested=False,
            target_lost=False,
            bearing_rad=chosen.bearing_rad,
            elevation_rad=chosen.elevation_rad,
            estimated_speed_m_s=est_speed,
        )

    def _handle_missing(
        self, now_ms: int, reason: str, frame_number: int, captured_ms: int
    ) -> TrackerUpdate:
        # Stop using stale bearing once age >= frame_age_limit_ms (T4).
        if self.last_good_ms >= 0 and (now_ms - self.last_good_ms) >= self.frame_age_limit_ms:
            self.last_good_bearing = None
            self.last_good_elevation = None
            if self.lost_since_ms is None:
                self.lost_since_ms = now_ms
            if (now_ms - self.lost_since_ms) >= self.reacquire_timeout_ms:
                self.target_lost = True
        elif self.last_good_ms < 0:
            if self.lost_since_ms is None:
                self.lost_since_ms = now_ms
            if (now_ms - self.lost_since_ms) >= self.reacquire_timeout_ms:
                self.target_lost = True

        return TrackerUpdate(
            accepted=False,
            reason=reason,
            frame_number=frame_number,
            captured_ms=captured_ms,
            matched_track=None,
            ambiguous=self.ambiguous,
            rebind_requested=self.rebind_requested,
            target_lost=self.target_lost,
            bearing_rad=self.last_good_bearing,
            elevation_rad=self.last_good_elevation,
            estimated_speed_m_s=None,
        )
