"""PPO development environment for tall panel avoidance on the frozen flat-ground body."""
from __future__ import annotations

import torch

from . import DIM, LAUNCH_TICKS, RESTART_SPEED, SHAPE, SIGNATURE, WEIGHTS, in_bend, launch_right
from .body import Body
from .sensors import (HALF, MAX_AGE, approaching, cast, channels, panels, project, ray_grid,
                      visibility, vote)

PREPARE = 65
HOLD = 100
EXIT = 1.20
LAYOUTS = ("straight", "left", "right", "narrow_left", "narrow_right",
           "closed", "cross_left", "cross_right")


def terms(*, progress, passage, finish, stop, margin, rejected, change, danger, timeout, refused):
    """The only positive terms are new progress and one-shot, verified task events."""
    raw = torch.stack((progress, passage, finish, stop, (1.-margin/.16).clamp(0., 1.),
                       rejected, change, danger, timeout, refused), -1)
    return raw


def next_distance(best, actual, executing, safe):
    # Even a retreat and future re-entry cannot earn progress for the same segment twice.
    furthest = torch.maximum(actual.clamp(0., EXIT), best)
    new = torch.where(safe & executing, furthest-best, 0.)
    return furthest, new


def valid_proposal(proposal):
    """A stop must select the standing body and clear all three velocity channels."""
    forward, lateral, turn = proposal.unbind(dim=1)
    stopped = (proposal == 0.).all(dim=1)
    moving = ((forward > 0.) & (forward <= .20) & (lateral.abs() <= .12) & (turn.abs() <= .30))
    return torch.isfinite(proposal).all(dim=1) & (stopped | moving)


def requested_speed(active, interrupted, route, drive, approach):
    """Slow a straight cruise on a recent nearby return or after an actual stop."""
    slower = (interrupted | approach) & (route == 0.) & (drive >= LAUNCH_TICKS)
    return torch.where(active, torch.where(slower, RESTART_SPEED, .20), 0.)


def proposal_costs(proposal, veto, allowed, pending, sealed):
    """Keep every veto in the audit. Score only decisions the actor can influence."""
    return veto & ~pending, (proposal[:, 0] == 0) & allowed & ~sealed


def opening_compatible(route, yaw, drive, proposal):
    """Check the proposed turn against the measured corridor, before releasing motion."""
    error = route - yaw
    turn = proposal[:, 2]
    # All three possible targets lie on the same side of the duck outside this band.
    offset = SIGNATURE["adjustment_rad"]
    straight_ok = (error.abs() <= .095 + offset + 1e-6) & (turn == 0.)
    arc_ok = ((error.abs() >= .095 - offset - 1e-6) & (turn * error > 0.)
              & ((turn.abs() - .30).abs() <= 1e-6))
    speed_ok = ~in_bend(route, yaw, drive) | (proposal[:, 0] <= SIGNATURE["bend_speed_m_s"])
    return speed_ok & ((route == 0.) | (drive < LAUNCH_TICKS) | (proposal[:, 0] == 0.) | straight_ok | arc_ok)


def select_layout(stage, draw):
    if stage not in range(4):
        raise ValueError("Unrecognized curriculum")
    # All earlier difficulties remain in the mix, at least a quarter in aggregate.
    return torch.floor(draw * (1, 3, 6, 8)[stage]).long()


class Course:
    """One body tick per step. World coordinates never enter observe() or the gate."""

    def __init__(self, count, device, seed, lower):
        self.n, self.device = count, device
        self.body = Body(count, device, seed, lower)
        self.half = torch.tensor(HALF, device=device)
        self.rays = ray_grid(device)
        self.weights = torch.tensor(list(WEIGHTS.values()), device=device)
        self.stages = 0
        self.indices = self.body.ids
        self.buffers = {}
        for name in ("tick", "layout", "seen", "confirmed", "drive", "report", "quiet",
                     "held", "blocked", "freeze", "after", "last_clear", "receipt"):
            self.allocate(name, dtype=torch.long)
        for name in ("waiting", "fault", "arrived", "moved", "passed", "initial", "cancelled",
                     "walked", "interrupted", "approach", "invalid", "route_seen", "gave_way", "resumed"):
            self.allocate(name, dtype=torch.bool)
        for name in ("route", "watch", "look", "wall", "enter", "best", "start", "minimum",
                     "stop_dist", "furthest_stop", "turn_side"):
            self.allocate(name)
        self.allocate("frames", *SHAPE[:2], 64)
        self.allocate("clock", 3, dtype=torch.long)
        self.allocate("previous", 3)
        self.allocate("request", 3)
        self.allocate("origin", 2)
        self.allocate("last_xy", 2)
        self.allocate("events", 2, dtype=torch.long)
        self.reset(self.indices)

    def allocate(self, name, *dims, dtype=torch.float32):
        self.buffers[name] = torch.zeros((self.n, *dims), device=self.device, dtype=dtype)
        setattr(self, name, self.buffers[name])

    def reset(self, ids, *, layouts=None, clean=False):
        n = ids.numel()
        if not n:
            return
        for data in self.buffers.values():
            data[ids] = 0
        draw = torch.rand((n, 6), device=self.device)
        angle = (draw[:, 0]-.5)*.08
        noise = torch.randn((n, 14), device=self.device)*.008
        self.body.reset(ids, angle, noise)
        chosen = select_layout(self.stages, draw[:, 1]) if layouts is None else layouts
        self.layout[ids] = chosen
        self.tick[ids] = -PREPARE
        self.wall[ids] = torch.where((chosen >= 1) & (chosen <= 4),
                                     .825+.03*draw[:, 2], .9+.045*draw[:, 2])
        self.enter[ids] = .30 + .40*draw[:, 3]
        self.minimum[ids] = 5.
        self.clock[ids] = -1000
        self.after[ids] = -1
        self.receipt[ids] = -1
        self.initial[ids] = True
        # A dropped burst expires the existing request, never grants a new one.
        self.freeze[ids] = torch.where((draw[:, 4] < .1) & (self.stages == 3) & (not clean),
                                       (draw[:, 5]*120).long()+30, 10000)

    def geometry(self, substep):
        return panels(self.layout, self.wall, (4*self.tick+substep).clamp_min(0), self.enter)

    def measure(self, i):
        d = self.body.d
        if i < 4:
            xy = d.qpos[:, :2]
            self.travel += (xy - self.last_xy).norm(dim=-1)
            self.last_xy.copy_(xy)
        boxes = self.body.bounds()
        now = self.tick*4 + i
        centers = self.geometry(i)
        delta = torch.maximum(boxes[:, None, :2]-centers[:, :, :2],
                              centers[:, :, :2]-boxes[:, None, 2:])-self.half[:2]
        margin = delta.clamp_min(0.).norm(dim=-1).amin(1)
        self.closest = torch.minimum(self.closest, margin)
        self.outside |= boxes[:, (1, 3)].abs().amax(1) > self.bound
        self.exit_edge = boxes[:, 0]
        if i == 0:
            return
        due = ((now > 0) & ((now * 15)//200 > ((now-1)*15)//200)
               & (self.tick < self.freeze))
        if not due.any():
            return
        if i < 4:
            # Forward kinematics in a post-step buffer belong to the pre-integration pose.
            self.body.env.sim.forward()
        unit = self.rays @ d.site_xmat[:, self.body.site].transpose(1, 2)
        mm, status = cast(d.site_xpos[:, self.body.site], unit, centers, self.half,
                          torch.randn((self.n, 64), device=self.device))
        up, lateral = project(unit, d.xmat[:, self.body.trunk], self.body.yaw)
        frame = channels(mm, status, up, lateral)
        for k in (2, 1):
            self.frames[:, k] = torch.where(due[:, None, None], self.frames[:, k-1], self.frames[:, k])
            self.clock[:, k] = torch.where(due, self.clock[:, k-1], self.clock[:, k])
        self.frames[:, 0] = torch.where(due[:, None, None], frame, self.frames[:, 0])
        self.clock[:, 0] = torch.where(due, now*5, self.clock[:, 0])
        self.seen += due.long()

    def observe(self):
        sensors = self.body.read()
        ages = ((self.tick[:, None]*20-self.clock)*.001).clamp(0., 1.)
        active = (self.tick >= 0) & ~self.arrived & ~self.fault & ~self.cancelled
        self.approach.copy_(approaching(self.frames, ages))
        self.request[:, 0] = requested_speed(active, self.interrupted, self.route, self.drive,
                                             self.approach)
        result = torch.cat((self.frames.flatten(1), ages, sensors[:, :6],
                            sensors[:, 6:20][:, self.body.head], self.previous, self.request[:, :1],
                            self.route[:, None], self.initial.float()[:, None], self.body.yaw[:, None],
                            self.drive.float()[:, None].clamp_max(LAUNCH_TICKS),
                            self.body.rest.float()[:, None].clamp_max(10.)), -1)
        if result.shape != (self.n, DIM):
            raise ValueError("Malformed observation")
        return result

    def gate(self, proposed):
        # Mirror the calibrated 10 Hz caller and local 50 Hz gate, on a shared integer clock.
        now = self.tick*20
        valid_task = (self.tick >= 0) & ~self.arrived & ~self.cancelled & ~self.fault
        ready = valid_task & (self.seen > 0)
        issued = valid_task & ~self.waiting & (self.tick % 5 == 0)
        self.receipt[issued] = now[issued]
        fresh = (self.receipt >= 0) & (now < self.receipt+150)
        initial = (self.seen == 3) & ~self.moved & ~self.route_seen
        if initial.any():
            votes = vote(self.frames.flatten(0, 1)).reshape(-1, 3)
            same = (votes == votes[:, :1]).all(1)
            self.route[initial] = (.71*votes[:, 0]*same)[initial]
            self.route_seen |= initial
        healthy, clear, edge = visibility(self.frames[:, 0], self.waiting, self.route, self.watch)
        timely = (now >= self.clock[:, 0]) & (now < self.clock[:, 0]+MAX_AGE)
        bad = ~valid_proposal(proposed)
        self.fault |= ready & (~healthy | ~timely | bad | ((self.receipt >= 0) & ~fresh))
        ready &= ~self.fault
        blocked = ready & ~clear
        entering = blocked & (self.route == 0.) & self.walked & ~self.waiting
        self.watch[entering] = edge[entering]
        self.waiting |= blocked
        self.receipt[self.waiting] = -1
        confirm = ready & self.waiting & clear & (self.body.rest >= 10)
        frame = self.seen > self.last_clear
        self.confirmed[~confirm] = 0
        self.confirmed += (confirm & frame).long()
        self.last_clear.copy_(self.seen)
        release = self.waiting & (self.confirmed >= 3)
        self.waiting[release] = False
        self.watch[release] = 0.
        scan = self.waiting & (self.watch != 0.) & ((self.body.rest >= 10) | (self.look != 0.))
        target = (.245*self.watch-self.body.yaw).clamp(-.70, .70)
        self.look.copy_(torch.where(scan & ready, self.look+(target-self.look).clamp(-.035, .035), 0.))
        eligible = (ready & clear & (self.walked | (self.body.rest >= 10))
                    & self.request[:, 0].gt(0.))
        allowed = eligible & fresh & ~release & ~self.waiting
        # A clear, settled duck must still wait for three frames and a fresh
        # command. In this interval neither proposal can change the outcome.
        pending = eligible & ~allowed
        # A clear arc does not imply that driving straight through the panel is safe.
        mismatch = allowed & (~opening_compatible(self.route, self.body.yaw, self.drive, proposed)
                              | (proposed[:, 0] > self.request[:, 0]))
        self.fault |= mismatch
        cmd = torch.where((allowed & ~mismatch)[:, None], proposed, 0.)
        # A newly confirmed opening can be newer than the observation used
        # for this proposal. Recheck the side without converting a stop into motion.
        launching = (self.drive < LAUNCH_TICKS) & cmd[:, 0].gt(0.)
        start_side = torch.where(launch_right(self.route, self.initial, self.body.yaw), -.12, .12)
        cmd[:, 1] = torch.where(launching, start_side, 0.)
        cmd[:, 2] = torch.where(launching, 0., cmd[:, 2])
        self.gave_way |= blocked & self.walked
        self.resumed |= self.gave_way & cmd[:, 0].gt(0.)
        self.blocked.copy_(torch.where(blocked & ~self.moved & (self.body.rest >= 10),
                                       self.blocked+1, 0))
        return cmd, blocked, ready, allowed & ~mismatch, pending


    def step(self, proposal, *, auto_reset=True, audit=False):
        if proposal.shape != (self.n, 3) or not torch.isfinite(proposal).all():
            raise FloatingPointError("Invalid absolute velocity proposal")
        tw, blocked, ready, allowed, pending = self.gate(proposal)
        launch_state = torch.stack((self.route, self.initial, self.body.yaw, self.drive), -1)
        speed_state = torch.stack((self.walked, self.interrupted, self.request[:, 0],
                                   self.approach), -1)
        moving = tw[:, 0] > 0.
        stop = self.walked & ~moving
        self.interrupted |= stop
        self.held.copy_(torch.where(stop, 1, torch.where(self.held > 0, self.held+1, 0)))
        self.held[moving] = 0
        self.stop_dist[stop] = 0.
        self.closest = torch.full_like(self.minimum, 5.)
        self.outside = torch.zeros_like(moving)
        self.bound = torch.where((self.layout >= 1) & (self.layout <= 4), 1.65, .85)
        self.last_xy.copy_(self.body.d.qpos[:, :2])
        self.travel = torch.zeros_like(self.best)
        impact, support = self.body.advance(tw, self.look, self.measure)
        self.tick.add_(1)
        prepared = self.tick == 0
        self.invalid |= prepared & (self.body.rest < 10)
        self.body.yaw[prepared] = 0.
        self.start[prepared] = self.body.d.qpos[prepared, 0]
        self.origin[prepared] = self.body.d.qpos[prepared, :2]
        self.minimum.copy_(torch.minimum(self.minimum, self.closest))
        self.moved |= moving
        self.walked.copy_(moving)
        self.drive.copy_(torch.where(moving, self.drive+1, 0))
        self.initial &= self.drive < LAUNCH_TICKS
        self.stop_dist += torch.where(self.held > 0, self.travel, 0.)
        self.furthest_stop.copy_(torch.maximum(self.stop_dist, self.furthest_stop))
        planned_left = self.route > 0.
        planned_right = self.route < 0.
        tlim = torch.where(planned_left, 60, torch.where(planned_right, 62, 74))
        dlim = torch.where(planned_left, .0836793411, torch.where(planned_right, .0846621541, .0882201681))
        over = (self.held > 0) & ((self.held > tlim) | (self.stop_dist > dlim))
        if audit:
            # Keep the pre-reset counters, including the tick that first reached rest.
            braking = torch.stack((self.held, tlim, self.stop_dist, dlim, self.body.rest,
                                   self.arrived, self.waiting, self.body.yaw), dim=1)
            # Post-step physical state, never read by the upper model. Copy before auto-reset.
            delayed = self.body.late & (self.body.ticks > 1)
            effective_imu = self.body.imu & delayed[:, None]
            body_trace = torch.cat((self.body.d.qpos[:, :3], self.body.d.qvel[:, :6],
                                    support[:, None], self.travel[:, None], self.body.last_lags,
                                    effective_imu, speed_state), dim=1)
        self.held[self.body.rest >= 10] = 0
        risks = torch.stack((impact, self.outside, self.closest <= .05, self.invalid, over,
                             self.fault), dim=1)
        danger = risks[:, :5].any(dim=1)
        running = (self.tick > 0) & ~self.arrived
        pos = self.body.d.qpos[:, 0] - self.start
        best, progress = next_distance(self.best, pos, moving, running & ~danger & (self.closest > .16))
        self.best.copy_(torch.where(running, best, self.best))
        gap = (self.layout == 1) | (self.layout == 2)
        through = ((self.exit_edge >= self.wall+.025) & gap & self.moved & ~self.passed
                   & ~danger & running)
        self.passed |= through
        sealed = (self.layout >= 3) & (self.layout <= 5)
        crossing = self.layout >= 6
        hit_exit = running & (self.exit_edge >= EXIT) & self.moved & ~sealed
        reported = running & (self.blocked >= 51) & sealed
        ended = hit_exit | reported | self.fault
        self.after.copy_(torch.where(~self.arrived & ended, self.tick, self.after))
        self.arrived |= ended
        self.quiet.copy_(torch.where(self.arrived & (self.body.rest >= 1), self.quiet+1, 0))
        final = self.arrived & (self.tick-self.after >= HOLD)
        deadline = torch.where(self.layout == 0, 1000, torch.where(sealed, 500, 1500))
        timeout = ~self.arrived & (self.tick >= deadline)
        complete = (final & (self.quiet >= 50) & ~danger & ~self.fault &
                    (~gap | self.passed) & (~crossing | (self.gave_way & self.resumed)))
        done = danger | timeout | final
        veto = (proposal[:, 0] > 0) & ~moving & ready
        rejected, refused = proposal_costs(proposal, veto, allowed, pending, sealed)
        delta = (tw-self.previous).abs().sum(1)
        raw = terms(progress=progress, passage=through, finish=complete & ~sealed,
                    stop=complete & sealed, margin=self.closest, rejected=rejected,
                    change=delta, danger=danger, timeout=timeout, refused=refused)
        reward = raw @ self.weights
        self.previous.copy_(tw)
        stats = dict(executed=tw, visible=ready, waiting=self.waiting.clone(), pending=pending,
                     allowed=allowed, measured_block=blocked, launch_state=launch_state, speed_state=speed_state,
                     rejected=veto, danger=danger, complete=complete, timed_out=timeout,
                     fault=self.fault.clone(), risks=risks, layout=self.layout.clone(), length=self.tick.clone(),
                     cleared=self.minimum.clone(), support=support, raw=raw,
                     distance=self.body.d.qpos[:, 0]-self.start, travel=self.travel,
                     physical=self.body.last_obs, profile=self.body.late)
        if audit:
            stats["braking"] = braking
            stats["body_trace"] = body_trace
        if auto_reset and done.any():
            self.reset(done.nonzero().flatten())
        return self.observe(), reward, done, stats
