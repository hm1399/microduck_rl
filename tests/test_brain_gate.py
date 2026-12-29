"""U1–U4, U8 and the simulation-only task and skill boundaries."""
from dataclasses import replace

import pytest

from mjlab_microduck.brain_gate import Decision, Frame, Proposal, Request, TaskGate, ZERO

V = (.2, 0., 0.)
REQ = Request("session", "paired", "job", 7, "navigate", None, 0, 5000, True, "test")
CMD = Proposal("session", "paired", "job", 20, 0, V)
DEPTH = Frame(1, 0, True)


def quietly(gate, n, support=True):
    for _ in range(n):
        gate.skill.observe(height=.1, tilt=15., speed=.08, angular=.3, supported=support, idle=True)


def gate(n=10):
    g = TaskGate("session", "paired", limits=(.25, .12, .60), region="test")
    quietly(g, n)
    return g


def step(g, now=0, **kw):
    return g.decide(now, **dict(dict(depth=DEPTH, clear=True, corrected=V), **kw))


def running(**kw):
    g = gate()
    assert g.start(replace(REQ, **kw), 0) == "accepted"
    assert g.propose(CMD, 0) == "accepted"
    return g


@pytest.mark.parametrize("bad,reason", [
    (REQ, "replay"), (replace(REQ, serial=6, key="older"), "replay"),
    (replace(REQ, session="old"), "session"), (replace(REQ, source="x"), "source"),
    (replace(REQ, issued=-1, serial=10, key="bad"), "task_time"),
    (replace(REQ, expires=50, serial=10, key="new"), "task_time"),
])
def test_untrusted_and_replayed_requests_do_not_renew(bad, reason):
    g = running()
    assert step(g).twist == V
    assert g.start(bad, 50) == reason
    assert g.task == REQ and g.action == CMD
    assert step(g, 149).twist == V
    assert step(g, 150) == Decision("expired", "command_expired")
    assert step(g, 170).twist == ZERO


@pytest.mark.parametrize("mode", ["sit", "run", "print(0)", "path/to/policy.onnx", ""])
def test_no_arbitrary_skills(mode):
    g = gate()
    assert g.start(replace(REQ, mode=mode), 0) == "mode"
    assert step(g) == Decision("idle", "no_task")


@pytest.mark.parametrize("mode,outcome", [("answer", "answer"), ("look", "head_only")])
def test_nonmoving_task_cannot_walk(mode, outcome):
    g = gate()
    assert g.start(replace(REQ, mode=mode, target="red"), 0) == "accepted"
    assert g.propose(CMD, 0) == "no_motion"
    assert step(g) == Decision("ready", outcome)


def test_permission_and_explicit_search():
    g = gate()
    assert g.start(replace(REQ, mode="follow", target="red", move=False), 0) == "permission"
    assert g.start(replace(REQ, mode="follow"), 0) == "target"
    assert g.start(replace(REQ, mode="search", region="outside"), 0) == "permission"
    assert g.start(replace(REQ, mode="search"), 0) == "accepted"
    assert g.propose(CMD, 0) == "accepted"
    assert step(g).twist == V


def test_cancel_is_terminal_for_old_actions_even_after_reconnect():
    g = running()
    assert step(g).twist == V
    assert step(g, 20, cancel=True) == Decision("cancelled", "cancel")
    assert step(g, 40, cancel=True) == Decision("cancelled", "no_task")
    assert g.propose(replace(CMD, serial=21), 50) == "task"
    assert g.start(replace(REQ, serial=8), 55) == "replay"
    assert step(g, 60, sight=Frame(3, 60, True, "red")).twist == ZERO
    assert step(g, 80, connected=False) == Decision("closed", "disconnected")
    assert g.start(replace(REQ, serial=9, key="next"), 90) == "clock"
    new = TaskGate("new", "paired", limits=(.25, .12, .6), region="test")
    assert new.propose(CMD, 90) == new.start(REQ, 90) == "session"
    assert step(new, 100).twist == ZERO


@pytest.mark.parametrize("fault", [-1, None, "other-clock", 9, float("nan")])
def test_bad_clock_cannot_resurrect_action(fault):
    g = running()
    assert step(g, 10).twist == V
    assert step(g, fault) == Decision("closed", "clock")
    assert step(g, 100).twist == ZERO


def test_rest_requires_unbroken_physical_support():
    g = gate(9)
    assert g.start(REQ, 0) == g.propose(CMD, 0) == "accepted"
    assert step(g).reason == "waiting_for_rest"
    quietly(g, 1, support=False)
    quietly(g, 9)
    assert step(g, 20).twist == ZERO
    quietly(g, 1)
    assert step(g, 40).twist == V
    quietly(g, 1, support=False)
    assert step(g, 60, reached=True) == Decision("settling", "settling")
    assert g.propose(replace(CMD, serial=21), 70) == "settling"
    assert step(g, 80).twist == ZERO
    quietly(g, 10)
    assert step(g, 280, reached=True) == Decision("done", "arrived")
    assert step(g, 300).twist == ZERO


def test_follow_reacquires_same_target_only_after_three_new_observations_and_rest():
    g = running(mode="follow", target="red")
    def see(n, t, target="red"):
        return Frame(n, t, True, target)
    assert step(g, sight=see(1, 0)).twist == V
    assert step(g, 20, sight=Frame(2, 20, False)).reason == "target_lost"
    assert g.propose(replace(CMD, serial=22), 30) == "paused"
    assert step(g, 40, sight=see(3, 40, "blue")).reason == "target_lost"
    assert step(g, 50, sight=see(2, 20)).reason == "target_lost"
    quietly(g, 1, support=False)
    for t, f in [(60, see(4, 60)), (80, see(4, 60)), (100, see(5, 100)), (120, see(6, 120))]:
        assert step(g, t, sight=f) == Decision("paused", "reacquiring")
    assert g.good_frames == 3
    quietly(g, 10)
    assert step(g, 140).reason == "reacquired"
    assert step(g, 150).twist == ZERO
    assert g.propose(replace(CMD, issued=100, serial=21), 150) == "command_time"
    assert g.propose(replace(CMD, issued=150, serial=21), 150) == "accepted"
    assert step(g, 160).twist == V
    assert step(g, 170, cancel=True).twist == step(g, 180, sight=see(7, 180)).twist == ZERO


def test_loss_times_out_and_stale_depth_never_renews():
    g = running(mode="follow", target="red")
    assert step(g).reason == "target_lost"
    assert step(g, 3000).reason == "reacquire_timeout"
    g = running()
    assert step(g).twist == V
    assert g.propose(replace(CMD, issued=100, serial=21), 100) == "accepted"
    assert step(g, 199).twist == V
    assert step(g, 200) == Decision("blocked", "range_age")
    assert step(g, 220, depth=Frame(2, 220, True)).twist == ZERO


@pytest.mark.parametrize("bad,reason", [
    (dict(source="unpaired"), "source"), (dict(session="old"), "session"),
    (dict(key="stale"), "task"), (dict(serial=19), "replay"), (dict(serial=20), "replay"),
    (dict(issued=21), "command_time"), (dict(issued=-1), "command_time"),
    (dict(desired=(.2, 0., float("nan"))), "bounds"),
    (dict(desired=(-.1, 0., .1)), "bounds"), (dict(desired=(.3, 0., 0.)), "bounds"),
])
def test_rejected_packets_cannot_extend_the_lease(bad, reason):
    g = running()
    packet = replace(CMD, **dict(dict(serial=21), **bad))
    assert g.propose(packet, 20) == reason and g.action == CMD
    assert step(g, 150) == Decision("expired", "command_expired")


def test_correction_cannot_override_request_or_clearance():
    g = running()
    assert step(g, clear=False) == Decision("blocked", "clearance")
    assert step(g, 20).twist == ZERO
    g = running()
    assert step(g, corrected=(.251, 0., 0.)) == Decision("blocked", "bounds")
    g = running()
    assert g.propose(replace(CMD, serial=21, desired=ZERO), 0) == "accepted"
    assert step(g).twist == ZERO
    g = running()
    assert step(g, upright=False).reason == "posture"


def test_exact_expiry_and_earliest_deadline_win():
    g = running(expires=40)
    assert step(g, 39).twist == V
    assert step(g, 40) == Decision("expired", "task_expired")
    g = running()
    assert step(g, 19, depth=Frame(2, 20, True)) == Decision("blocked", "range_age")
    for ttl in (0, 151, 999):
        with pytest.raises(ValueError):
            TaskGate("s", "p", limits=(0., 0., 0.), region="r", command_ms=ttl)


def test_navigation_releases_only_after_new_clear_frames_and_new_proposal():
    g = running()
    assert step(g).twist == V
    assert step(g, 20, clear=False, wait_for_clear=True) == Decision("yielding", "obstacle")
    assert g.action is None and g.propose(replace(CMD, serial=21, issued=30), 30) == "yielding"
    quietly(g, 1, support=False)
    assert step(g, 40, depth=Frame(2, 40, True)).twist == ZERO
    quietly(g, 10)
    for i in (3, 3, 5, 6):
        assert step(g, i*20, depth=Frame(i, i*20, True)).reason == "confirming_clearance"
    assert step(g, 140, depth=Frame(7, 140, True)) == Decision("ready", "cleared")
    assert g.propose(replace(CMD, serial=21, issued=120), 160) == "command_time"
    assert g.propose(replace(CMD, serial=22, issued=160), 160) == "accepted"
    assert step(g, 160, depth=None).twist == V


@pytest.mark.parametrize("fault", [{"cancel": True}, {"connected": False},
                                   {"upright": False}, {"depth": Frame(2, 40, False)}])
def test_yield_never_revives_faulted_task(fault):
    g = running()
    assert step(g, 20, clear=False, wait_for_clear=True).state == "yielding"
    assert step(g, 40, **fault).twist == ZERO and g.task is None
    for i in range(3, 8):
        assert step(g, i*20, depth=Frame(i, i*20, True)).twist == ZERO
    assert g.propose(replace(CMD, serial=21, issued=160), 160) != "accepted"
