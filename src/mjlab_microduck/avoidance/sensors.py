"""15 Hz range sensor for the calibrated planar fixture, independent of the learned actor."""
from __future__ import annotations

import torch
from mjlab_microduck.sim.tof import Tof
from . import MAX_AGE, SIGNATURE, in_path

HALF = (.025, .85, .30)


def ray_grid(device, dtype=torch.float32):
    # Directions depend on intrinsic calibration alone.
    return torch.as_tensor(Tof(None, 0).directions, dtype=dtype, device=device)


def panels(layout, wall_x, tick, enter):
    """Training or audit only. 0 clear, 1/2 open, 3/4 narrow, 5 closed, 6/7 crossing."""
    side = torch.where((layout == 1) | (layout == 3) | (layout == 6), 1., -1.)
    slot = (layout >= 1) & (layout <= 4)
    narrow = (layout == 3) | (layout == 4)
    t = tick/200 - enter
    moving = torch.maximum(2.5-t, t-4.5).clamp(0., 2.5) * .6 * side
    y = torch.where(layout == 5, 0., torch.where(layout >= 6, moving, 4.))
    y = torch.where(slot, -.80*side, y)
    other = torch.where(slot, torch.where(narrow, .95*side, 4.*side), -4.)
    h = torch.full_like(wall_x, .30)
    return torch.stack((torch.stack((wall_x, y, h), -1), torch.stack((wall_x, other, h), -1)), 1)


def cast(origin, rays, centers, half, noise):
    """Ray / axis-aligned box slabs and floor. Parallel rays outside any slab miss the box."""
    offset = centers[:, None] - origin[:, None, None]
    vectors = rays[:, :, None]
    parallel = vectors.abs() < 1e-8
    inv = torch.where(parallel, 1., vectors).reciprocal()
    a, b = (offset-half)*inv, (offset+half)*inv
    near = torch.where(parallel, -1e6, torch.minimum(a, b)).amax(-1)
    far = torch.where(parallel, 1e6, torch.maximum(a, b)).amin(-1)
    hits = (far >= near) & (far > 0) & ~(parallel & (offset.abs() > half)).any(-1)
    board = torch.where(hits, torch.where(near >= 0., near, far), 1e6).amin(-1)
    floor = torch.where(rays[..., 2] < -1e-8,
                        -origin[:, None, 2] / rays[..., 2].clamp(max=-1e-8), 1e6)
    distance = torch.minimum(floor, board)
    ready = (torch.isfinite(rays).all(-1) & ((rays.square().sum(-1)-1.).abs() < 1e-4)
             & torch.isfinite(origin).all(-1)[:, None] & (origin[:, 2:3] > 0)
             & torch.isfinite(noise))
    good = ready & (distance <= 4.) & (distance > 0.)
    measured = (distance + (.003+.005*distance)*noise).clamp(min=0.)
    mm = torch.where(good, torch.floor(measured*1000), 0.)
    return mm, torch.where(good, 5, torch.where(ready, 255, 0))


def project(rays, trunk, yaw):
    """Body-frame rays and gyro yaw. No global position or world yaw reaches the actor."""
    local = rays @ trunk
    up = trunk[:, 2]
    left = torch.stack((torch.zeros_like(yaw), up[:, 2], -up[:, 1]), -1)
    left = torch.nn.functional.normalize(left, dim=-1)
    front = torch.linalg.cross(left, up)
    axis = left*yaw.cos()[:, None] + front*yaw.sin()[:, None]
    return (local*up[:, None]).sum(-1), (local*axis[:, None]).sum(-1)


def channels(mm, status, vertical, lateral):
    hit = (status == 5) & (mm > 0.) & (mm <= 4000.)
    empty = (status == 255) & (mm == 0.)
    return torch.stack((torch.where(hit, mm/1000, 0.), hit, empty, vertical, lateral), 1)


def approaching(frames, ages):
    """Measured near-field returns can request a lower speed, never permission."""
    metres, hit, empty, up, side = frames.unbind(2)
    recent = (ages >= 0.) & (ages < SIGNATURE["approach_age_ms"] / 1000.)
    close = ((hit == 1.) & (empty == 0.) & (metres >= .09)
             & (metres <= SIGNATURE["approach_range_m"]) & (up.abs() < .14)
             & (side.abs() <= 1.) & ((metres*side).abs() <= SIGNATURE["approach_half_width_m"]))
    return (close.any(-1) & recent).any(-1)


def vote(frame):
    distance, valid, empty, vertical, _ = frame.unbind(1)
    horizon = vertical.abs() < .14
    near = (horizon & valid.bool() & (distance <= 1.)).view(-1, 8, 8).any(1)
    far = (horizon & (empty.bool() | (valid.bool() & (distance > 1.2)))).view(-1, 8, 8).any(1)
    free = far & ~near
    left = free[:, :2].all(1) & near[:, -2:].all(1)
    right = free[:, -2:].all(1) & near[:, :2].all(1)
    return torch.where(near[:, 3:5].any(1), left.long()-right.long(), 0)


def visibility(frame, waiting, route, watch):
    distance, valid, empty, up, sideways = frame.unbind(1)
    known = valid.bool() | empty.bool()
    horizon = up.abs() < .14
    covered = (known & horizon).view(-1, 8, 8).any(1).all(1)
    healthy = (covered & torch.isfinite(frame).all((1, 2))
               & ~((distance < .09) & valid.bool()).any(1)
               & (up.abs() <= 1.).all(1) & (sideways.abs() <= 1.).all(1))
    close = valid.bool() & horizon & (distance <= torch.where(waiting, 1.2, 1.)[:, None])
    blocked = (close & in_path(distance, up, sideways, route[:, None])).any(1)
    # Use actual horizontal coverage of the entering edge before releasing a held task.
    projected = watch[:, None]*sideways
    visible = ((known & horizon & (projected <= .03)).any(1)
               & (known & horizon & (projected >= .43)).any(1))
    clear = healthy & ~blocked & ((watch == 0) | ~waiting | visible)
    # Compute the midpoint median to agree with the scalar replay on even counts.
    values = torch.where(close, sideways, 2.).sort(dim=1).values
    n = close.sum(1, keepdim=True)
    mid = values.gather(1, (n//2).clamp_max(63)) + values.gather(1, ((n-1)//2).clamp_min(0))
    entry = torch.where(n[:, 0] > 0, mid.squeeze(1).sign(), 0.)
    return healthy, clear, entry
