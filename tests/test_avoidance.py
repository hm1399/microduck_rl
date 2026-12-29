"""Portable regression checks for the upper PPO contract. No body weights or network needed."""
import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mjlab_microduck.avoidance import DIM, SIGNATURE, WEIGHTS
from mjlab_microduck.avoidance.environment import (
    next_distance, opening_compatible, proposal_costs, requested_speed, select_layout, terms, valid_proposal,
)
from mjlab_microduck.avoidance.policy import Avoidance, corridor_features, fingerprint
from mjlab_microduck.avoidance.ppo import Curriculum, PPO, STEPS, read_checkpoint, returns, seed_all
from mjlab_microduck.avoidance.sensors import (HALF, approaching, cast, channels, panels, project,
                                               ray_grid, visibility, vote)
from mjlab_microduck.sim.tof import Tof


def test_signature_and_immutable_lower():
    assert DIM == 982 and SIGNATURE["limits"] == [.20, .12, .30]
    assert len(SIGNATURE["frozen"]) == 3
    assert SIGNATURE["proposal"] == "opening-offset-v5"
    assert SIGNATURE["features"][-6:] == ["requested_forward_m_s:1", "measured_opening_rad:1",
            "first_launch:1", "gyro_yaw_rad:1", "drive_ticks:1", "rest_ticks:1"]
    assert SIGNATURE["output"] == ["vx_m_s", "vy_m_s", "yaw_rad_s"]
    with pytest.raises(ValueError):
        PPO({}, torch.nn.Linear(1, 1), "cpu")


def test_launch_held_and_zero_overrides():
    actor = Avoidance()
    x = torch.zeros(4, DIM)
    actions = torch.arange(4)
    assert not actor.proposal(x, actions).any()
    x[:, -6] = .20
    x[:, -5] = torch.tensor([.71, 0., .71, -.71])
    for age in (0, 13):
        x[:, -2] = age
        proposal = actor.proposal(x, actions)
        assert torch.equal(proposal[:, 1], torch.tensor([0., .12, .12, -.12]))
        assert not proposal[:, 2].any()
    x[:, -2] = 14
    assert torch.equal(actor.proposal(x, actions), torch.tensor([
        [0., 0., 0.], [.20, 0., 0.], [.20, 0., .30], [.20, 0., -.30]]))
    x[:, 4] = float("nan")
    assert not actor.proposal(x, actions).any()


@pytest.mark.parametrize("side", [-1., 1.])
def test_measured_opening_bounds_and_independent_veto(side):
    actor = Avoidance()
    x = torch.zeros(4, DIM)
    x[:, -6], x[:, -5], x[:, -2] = .2, .71 * side, 14.
    actions = torch.arange(4)
    for yaw, turns in [(0., [0, 1, 1, 1]), (.60, [0, 1, 0, 1]),
                       (.63, [0, 0, 0, 1]), (.71, [0, 0, 0, 0]), (1., [0, -1, -1, -1])]:
        x[:, -3] = yaw * side
        proposal = actor.proposal(x, actions)
        assert torch.equal(proposal[:, 2], torch.tensor(turns) * .30 * side)
        assert opening_compatible(x[:, -5], x[:, -3], x[:, -2], proposal).all()
    x[:, -3] = 0.
    wrong = torch.tensor([[.2, 0., 0.], [.2, 0., -.30 * side],
                          [.2, 0., .30 * side], [0., 0., 0.]])
    assert opening_compatible(x[:, -5], x[:, -3], x[:, -2], wrong).tolist() == [False, False, True, True]
    x[:, -6] = 0.
    assert not actor.proposal(x, actions).any()


def test_only_three_zeroes_count_as_a_stop():
    cases = torch.tensor([[0., 0., 0.], [0., .12, 0.], [0., 0., -.3], [0., 0., 1e-6],
                          [-.1, 0., 0.], [.2, .12, 0.], [.2, 0., -.3], [.2, 0., .301],
                          [.201, 0., 0.], [float("nan"), 0., 0.]])
    assert valid_proposal(cases).tolist() == [True, False, False, False, False, True, True,
                                              False, False, False]


def test_course_logs_only_active_first_failures_before_aborting(monkeypatch, capsys):
    from mjlab_microduck.avoidance import train

    ids = torch.arange(160)
    first = torch.zeros(160, dtype=torch.bool)
    first[[3, 100]] = True
    risks = torch.zeros(160, 6, dtype=torch.bool)
    risks[:, 2] = first
    report = dict(complete=~first, danger=first, fault=torch.zeros_like(first), risks=risks)
    env = SimpleNamespace(indices=ids, body=SimpleNamespace(late=ids % 2 == 1),
                          reset=lambda *a, **kw: None,
                          step=lambda _: (None, None, torch.ones_like(first), report))
    agent = SimpleNamespace(device="cpu", actor=lambda _: None, curriculum=Curriculum())
    monkeypatch.setattr(train, "prepare", lambda _: None)
    with pytest.raises(ValueError, match="Unsafe deterministic"):
        train.check_course(agent, 100, 42, env)
    text = capsys.readouterr().out
    assert "groups=[10, 9] unsafe=1" in text
    assert '"row": 3' in text and '"row": 100' not in text and '"clearance"' in text


def test_no_opening_reuses_measured_gyro_correction_after_launch():
    x = torch.zeros(4, DIM)
    x[:, -6], x[:, -2] = .2, 14.
    x[:, -3] = torch.tensor([.15, -.10, .30, -.30])
    x[0, -4] = 1.
    result = Avoidance().proposal(x, torch.tensor([1, 1, 2, 3]))
    assert torch.allclose(result[:, 2], torch.tensor([0., .15, -.30, .30]))


def test_extremes_finite_log_prob_of_real_sample_and_deterministic_output():
    x = torch.full((8, DIM), 1e5)
    x[1::2] *= -1
    net = Avoidance()
    logits, v = net.evaluate(x)
    assert torch.isfinite(logits).all() and torch.isfinite(v).all()
    dist = torch.distributions.Categorical(logits=logits)
    ids = dist.sample()
    assert torch.allclose(dist.log_prob(ids), logits.log_softmax(-1).gather(1, ids[:, None])[:, 0])
    assert torch.equal(net(x), net(x.clone()))
    assert (net(x).abs() <= torch.tensor(SIGNATURE["limits"])).all()


def test_actual_command_probability_and_immediate_stop():
    net = Avoidance().eval()
    x = torch.zeros(6, DIM)
    x[:, -6], x[:, -5] = .2, -.71
    x[1:, -2] = 14.
    x[1:4, -3] = torch.tensor([-.615, -.71, -.54])
    x[4, -6] = 0.
    x[:, 128:192] = 1.
    x[5, 17] = float("nan")
    # During launch all three go labels are identical. At -.615 two vote
    # for a straight path and one for a turn. They must then compete separately.
    with torch.no_grad():
        net.actor.weight.zero_()
        net.stop_odds.weight.zero_()
        net.stop_odds.weight[0, 2] = math.log(.4/.6)
        net.actor.bias.copy_(torch.tensor([.18, .17, .25]).log())
        cmd = net(x)
        assert torch.equal(cmd[0], torch.tensor([.20, -.12, 0.]))
        assert not cmd[1].any()
        assert torch.equal(cmd[2], torch.tensor([.16, 0., 0.]))
        assert torch.equal(cmd[3], torch.tensor([.20, 0., -.30]))
        assert not cmd[4:].any()
        net.stop_odds.weight[0, 2] = math.log(.6/.4)
        net.actor.bias.copy_(torch.tensor([.15, .15, .1]).log())
        assert not net(x[:5]).any()
        assert not net.proposal(x, torch.zeros(6, dtype=torch.long)).any()


@pytest.mark.parametrize("side", [-1., 1.])
def test_bend_limit_uses_signed_gyro_and_verified_launch(side):
    net = Avoidance()
    x = torch.zeros(6, DIM)
    x[:, -6], x[:, -5] = .2, side*.71
    x[:, -3] = side * torch.tensor([.549, .55, .7, -.65, .6, .7])
    x[:, -2] = torch.tensor([14, 14, 14, 14, 13, 14])
    x[-1, -5] = 0.
    cmd = net.proposal(x, torch.ones(6, dtype=torch.long))
    assert torch.equal(cmd[:, 0], torch.tensor([.2, .16, .16, .2, .2, .2]))
    assert opening_compatible(x[:, -5], x[:, -3], x[:, -2], cmd).all()
    cmd[:, 0] = .20
    valid = opening_compatible(x[:, -5], x[:, -3], x[:, -2], cmd)
    assert valid.tolist() == [True, False, False, True, True, True]


def test_command_wait_does_not_penalize_either_choice_or_hide_a_real_block():
    # Hold and go while waiting, blocked go, permitted stop and go, sealed stop,
    # unsteady stop and attempted restart before settling.
    proposed = torch.zeros(8, 3)
    proposed[[1, 2, 4, 7], 0] = .20
    ids = torch.arange(8)
    veto = (ids == 1) | (ids == 2) | (ids == 7)
    allowed = (ids == 3) | (ids == 4) | (ids == 5)
    rejected, refused = proposal_costs(proposed, veto, allowed, ids < 2, ids == 5)
    assert veto.nonzero().flatten().tolist() == [1, 2, 7]
    assert rejected.nonzero().flatten().tolist() == [2, 7]
    assert refused.nonzero().flatten().tolist() == [3]


def test_failure_trace_preserves_unsafe_input_before_reset(tmp_path, monkeypatch):
    from mjlab_microduck.avoidance import train
    ids = torch.arange(160)
    inputs = torch.zeros(160, DIM)
    inputs[:, -6] = .2
    inputs[3, 2] = 9.
    bad = (ids == 3) | (ids == 100)
    flags = torch.zeros(160, 6, dtype=torch.bool)
    flags[:, 4] = bad
    measured = torch.zeros(160, 8)
    measured[3] = torch.tensor([39, 60, .0841, .08368, 2, 1, 0, .7])
    physical = torch.zeros(160, 21)
    physical[3, 10] = .00043
    physical[3, 11:15] = torch.tensor([1, 4, 2, 3])
    def step(cmd, *, audit):
        assert audit
        return torch.zeros_like(inputs), None, torch.ones_like(bad), dict(
            complete=~bad, danger=bad, fault=~(ids >= 0), risks=flags,
            braking=measured, body_trace=physical, executed=cmd, rejected=torch.zeros_like(bad),
            distance=ids.float(), cleared=ids.float())
    e = SimpleNamespace(indices=ids, body=SimpleNamespace(late=ids % 2 == 1),
                        reset=lambda *a, **kw: None, step=step)
    agent = SimpleNamespace(device="cpu", actor=Avoidance(), curriculum=Curriculum(),
                            config={"count": 512}, body_id="frozen")
    monkeypatch.setattr(train, "prepare", lambda _: inputs)
    path = tmp_path / "avoidance_failure.bin"
    with pytest.raises(ValueError, match="Unsafe deterministic"):
        train.check_course(agent, 100, 42, e, failure_path=path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert state["update"] == 100 and state["seed"] == 100142
    assert "optimizer" not in state and not list(tmp_path.glob("model_*.pt"))
    row, = state["records"]
    assert torch.equal(row["observation"], inputs[3])
    assert row["event"]["row"] == 3 and row["event"]["causes"] == ["braking"]
    assert row["trace"].shape == (1, len(state["columns"]))
    assert row["event"]["at_failure"]["travel_m"] > row["event"]["at_failure"]["limit_m"]
    assert torch.equal(row["trace"][0, -21:], physical[3])
    assert row["event"]["at_failure"]["lag_3"] == 3
    replay = Avoidance()
    replay.load_state_dict(state["actor"])
    assert fingerprint(replay) == fingerprint(agent.actor)
    with pytest.raises(ValueError, match="diagnostic"):
        read_checkpoint(path)


def test_pose_projection_and_clocked_crossing():
    grid = ray_grid("cpu")
    assert grid[0, 1] > 0. and grid[7, 1] < 0.
    assert grid[0, 2] > 0. and grid[-1, 2] < 0.
    up, side = project(grid[None], torch.eye(3)[None], torch.zeros(1))
    assert torch.allclose(up[0], grid[:, 2]) and torch.allclose(side[0], grid[:, 1])
    layout = torch.tensor([6, 7])
    centers = panels(layout, torch.ones(2), torch.tensor([500, 900]), torch.zeros(2))
    assert not centers[:, 0, 1].any()
    assert panels(layout, torch.ones(2), torch.zeros(2), torch.zeros(2))[0, 0, 1] > 0.


def test_analytic_ray_parallel_miss_floor_and_invalid():
    pos = torch.tensor([[0., 0., .20]])
    centers = torch.tensor([[[.825, 0., .30], [.825, 4., .30]]])
    rays = torch.tensor([[[1., 0., 0.], [0., 1., 0.], [0., 0., -1.], [0., 0., 0.]]])
    mm, states = cast(pos, rays, centers, torch.tensor(HALF), torch.zeros(1, 4))
    assert states.tolist() == [[5, 255, 5, 0]]
    assert torch.all((mm-torch.tensor([[800., 0., 200., 0.]])).abs() <= 1.)
    with pytest.raises(ValueError):
        Tof(None, 0).frame(None, standard_noise=[1., 2.])
    with pytest.raises(ValueError):
        Tof(None, 0).frame(None, standard_noise=np.full(64, np.nan))


def test_visible_wide_narrow_unknown_and_watch():
    layout = torch.arange(6)
    centers = panels(layout, torch.full((6,), .825), torch.zeros(6), torch.zeros(6))
    pos = torch.tensor([[0., 0., .20]]).repeat(6, 1)
    directions = ray_grid("cpu").expand(6, -1, -1)
    mm, state = cast(pos, directions, centers, torch.tensor(HALF), torch.zeros(6, 64))
    frame = channels(mm, state, directions[..., 2], directions[..., 1])
    zeros = torch.zeros(6)
    assert vote(frame).tolist() == [0, 1, -1, 0, 0, 0]
    good, clear, _ = visibility(frame, zeros.bool(), zeros, zeros)
    assert good.all() and clear.tolist() == [True, False, False, False, False, False]
    # Not seeing anything while facing away cannot clear the waiting latch.
    assert not visibility(frame, ~zeros.bool(), zeros, zeros+1.)[1][0]
    for k in (0, 255):
        frame[0] = channels(torch.ones((1, 64)), torch.full((1, 64), k),
                            directions[:1, :, 2], directions[:1, :, 1])[0]
        assert not visibility(frame, zeros.bool(), zeros, zeros)[0][0]


def test_task_reward_not_a_speed_or_loitering_proxy():
    def score(track, success=False, danger=False, yield_stop=False):
        best, total = torch.zeros(1), 0.
        for i, pos in enumerate(track):
            at_end = i == len(track)-1
            bad = danger and at_end
            best, progress = next_distance(best, torch.tensor([float(pos)]),
                                           torch.tensor([not yield_stop]), torch.tensor([not bad]))
            zero = torch.zeros_like(best)
            raw = terms(progress=progress, passage=zero, finish=zero+float(at_end and success),
                        stop=zero, margin=zero+1., rejected=zero, change=zero, danger=zero+float(bad),
                        timeout=zero, refused=zero)
            total += float(raw[0] @ torch.tensor(list(WEIGHTS.values())))
        return total
    ideal = score([0., .6, 1.2], True)
    assert ideal > score([0., .2, .2]) > score([0., 0.])
    assert math.isclose(score([0., .2, 0., .2]), score([0., .2]))
    assert score([0., -.2, 0.]) == 0. == score([0., .1], yield_stop=True)
    assert score([0., .2, .4], danger=True) < 0.


def test_curriculum_fails_closed_and_keeps_easy_rooms():
    c = Curriculum()
    c.record(100, [9, 8], False)
    c.record(200, [7, 10], False)
    assert c.streak == c.stage == 0
    c.record(300, [8, 9], False)
    c.record(400, [9, 9], False)
    assert c.stage == 1
    with pytest.raises(ValueError):
        c.record(500, [10]*6, True)
    assert set(select_layout(3, torch.arange(100)/100).tolist()) == set(range(8))


def test_returns_do_not_leak_across_done():
    r = torch.tensor([[1.], [100.]])
    zeros = torch.zeros_like(r)
    a, _ = returns(r, zeros, torch.tensor([[True], [False]]), torch.tensor([50.]))
    assert a[0] == 1. and a[1] > 100.


def test_restore_then_update_on_identical_rollout(tmp_path):
    torch.set_num_threads(1)
    seed_all(42)
    lower = torch.nn.Module().eval()
    lower.register_buffer("locked", torch.ones(4))
    cfg = dict(count=4, total=5, seed=42, commit="preflight")
    p = PPO(cfg, lower, "cpu")
    before = fingerprint(lower)
    obs = torch.randn(STEPS, 4, DIM)
    data = dict(obs=obs, action=torch.randint(4, (STEPS, 4)), log_prob=torch.full((STEPS, 4), -1.4),
                advantage=torch.randn(STEPS, 4), target=torch.randn(STEPS, 4),
                allowed=torch.arange(STEPS)[:, None].expand(-1, 4) % 3 == 1,
                measured_block=torch.arange(STEPS)[:, None].expand(-1, 4) % 3 == 2,
                physical=torch.randn(STEPS, 4, 61))
    p.update(data)
    path = tmp_path/"model_0.pt"
    p.snapshot(path, data)
    state = read_checkpoint(path)
    p.update(data)
    seed_all(42)
    resumed = PPO(cfg, lower, "cpu")
    resumed.restore(path, 0)
    resumed.update(data)
    assert fingerprint(resumed.actor) == fingerprint(p.actor)
    assert fingerprint(lower) == before and int(p.actor.norm.count) == STEPS*8
    with pytest.raises(ValueError):
        read_checkpoint(path, expected=2)
    with pytest.raises(ValueError):
        read_checkpoint(path, dict(cfg, count=8))
    for key in ("lower", "course", "optimizer", "signature"):
        damaged = copy.deepcopy(state)
        if key == "optimizer":
            damaged[key]["state"] = {}
        elif key == "course":
            damaged[key]["stage"] = 3
        else:
            damaged[key] = "wrong"
        torch.save(damaged, path)
        with pytest.raises(ValueError):
            resumed.restore(path, 0)


def test_restart_uses_gyro_sign_only_after_a_straight_launch():
    net = Avoidance()
    x = torch.zeros(8, DIM)
    x[:, -6] = .2
    x[:, -5] = torch.tensor([0., 0., 0., 0., .71, -.71, 0., 0.])
    x[:, -4] = torch.tensor([0., 0., 1., 0., 0., 0., 0., 0.])
    x[:, -3] = torch.tensor([.23, -.23, .23, 0., .23, -.23, .23, .23])
    x[:, -2] = torch.tensor([0., 13., 0., 1., 3., 7., 14., 8.])
    actions = torch.ones(8, dtype=torch.long)
    actions[-1] = 0
    a = net.proposal(x, actions)
    assert torch.equal(a[:, 1], torch.tensor([-.12, .12, .12, .12, .12, -.12, 0., 0.]))
    assert not a[:6, 2].any() and a[6, 2] < 0 and not a[-1].any()
    x[:, -6] = 0.
    assert not net.proposal(x, actions).any()


def test_decision_supervision_leaves_protocol_wait_and_offsets_alone():
    from mjlab_microduck.avoidance.ppo import decision_loss

    logits = torch.zeros(4, 4, requires_grad=True)
    allowed = torch.tensor([True, False, False, False])
    blocked = torch.tensor([False, True, False, False])
    loss = decision_loss(logits, allowed, blocked)
    assert loss.item() == pytest.approx((-math.log(.75)-math.log(.25))/4)
    loss.backward()
    g = logits.grad
    assert g[0, 0] > 0 and g[1, 0] < 0
    assert torch.equal(g[:, 1], g[:, 2]) and torch.equal(g[:, 2], g[:, 3])
    assert not g[2:].any()
    assert decision_loss(logits, allowed & False, blocked & False) == 0.


def test_cues_are_measured_in_the_corridor_and_expire_per_frame():
    x = torch.zeros(9, DIM)
    frames = x[:, :960].view(-1, 3, 5, 64)
    frames[:, :, 2] = 1.
    # Single hit against a background of known empty returns.
    frames[:, 0, :3, 4] = torch.tensor([.9, 1., 0.])
    frames[1, 0, 4, 4] = .55  # sideways, out of the straight corridor
    frames[2, 0, 3, 4] = -.3  # floor
    frames[3, 0, 0, 4] = 1.19
    frames[4, 0, :, 0::8] = 0.  # column missing
    frames[5, 0, 0, 4] = .08  # too close to read
    x[6, 960:963] = torch.tensor([.1, .17, .24])
    x[7, 960:963] = torch.tensor([.099, .169, .239])
    frames[8, 0, 4, 4] = float("nan")
    features = corridor_features(x).reshape(-1, 3, 4)
    assert (features.sum(-1) == 1.).all()
    ids = features.argmax(-1)
    assert ids[:, 0].tolist() == [0, 2, 2, 1, 3, 3, 3, 0, 3]
    assert ids[6].tolist() == [3, 3, 3] and ids[7].tolist() == [0, 2, 2]
    x[:, -6] = .20
    assert (Avoidance()(x)[:, 0] > 0).tolist() == [False, True, True, False, False,
                                                     False, False, False, False]


@pytest.mark.parametrize("side", [-1., 1.])
def test_opening_projection_and_learned_stop_gradient(side):
    x = torch.zeros(2, DIM)
    x[:, -5] = .71 * side
    x[:, 128:192] = 1.
    x[:, 0], x[:, 64], x[:, 128] = .90, 1., 0.
    x[0, 256], x[1, 256] = math.sin(.71)*side, -math.sin(.71)*side
    assert corridor_features(x)[:, :4].argmax(1).tolist() == [0, 2]
    net = Avoidance()
    logits, _ = net.evaluate(x)
    p = logits.softmax(-1)[:, 0]
    assert torch.allclose(p, torch.tensor([4., -4.]).sigmoid())
    loss = -p[0].log() - (1.-p[1]).log()
    loss.backward()
    assert net.stop_odds.weight.grad[0, 0] < 0 < net.stop_odds.weight.grad[0, 2]
    assert torch.allclose(net.actor.bias.grad, torch.zeros(3), atol=1e-6)


def test_active_cruise_after_interruption_uses_the_existing_request_slot():
    interrupted = torch.tensor([False, False, True, True, True, True, True])
    active = torch.tensor([False, True, True, True, True, True, False])
    route = torch.tensor([0., 0., 0., 0., .71, -.71, 0.])
    drive = torch.tensor([0, 40, 13, 14, 30, 30, 30])
    req = requested_speed(active, interrupted, route, drive, torch.zeros_like(active))
    assert torch.equal(req, torch.tensor([0., .2, .2, .16, .2, .2, 0.]))
    x = torch.zeros(len(req), DIM)
    x[:, -6], x[:, -5], x[:, -2] = req, route, drive
    net = Avoidance()
    assert torch.equal(net.proposal(x, torch.ones_like(drive))[:, 0], req)
    assert not net.proposal(x, torch.zeros_like(drive)).any()


def test_approaching_an_edge_slows_cruise_without_granting_motion():
    frames = torch.zeros(8, 3, 5, 64)
    ages = torch.tensor([[.02, .09, .16]]).repeat(8, 1)
    frames[:, 2, 0, 5] = 1.2
    frames[:, 2, 1, 5] = 1.
    frames[:, 2, 4, 5] = -.50  # exactly 60 cm to the right
    frames[1, 2, 4, 5] = .501
    frames[2, 2, 3, 5] = -.14
    frames[3, 2, 2, 5] = 1.
    frames[4, 2, 0, 5] = .08
    frames[5, 2, 0, 5] = 1.201
    ages[6, 2] = .240
    frames[7, 2, 4, 5] = .49
    near = approaching(frames, ages)
    assert near.tolist() == [True, False, False, False, False, False, False, True]
    active = torch.tensor([True, True, True, True, False])
    route = torch.tensor([0., 0., .71, -.71, 0.])
    age = torch.tensor([14, 13, 22, 22, 40])
    speed = requested_speed(active, torch.zeros_like(active), route, age, near[0].expand(5))
    assert torch.equal(speed, torch.tensor([.16, .2, .2, .2, 0.]))


def test_smoke_replay_matches_incident_seed_and_leaves_training_alone(monkeypatch, capsys):
    from mjlab_microduck.avoidance import train

    ids = torch.arange(160)
    first = torch.zeros_like(ids, dtype=torch.bool)
    report = dict(complete=~first, danger=first.clone(), fault=first.clone(),
                  risks=torch.zeros(160, 6, dtype=torch.bool))
    draws = []
    def reset(indices, *, layouts, clean):
        assert clean and torch.equal(indices, ids) and torch.equal(layouts, ids // 20)
        draws.append(torch.rand(3))
    def build(size, device, seed, lower):
        assert (size, device, seed, lower) == (160, "cpu", 100142, "fixed")
        torch.rand(97)
        return SimpleNamespace(indices=ids, body=SimpleNamespace(late=ids % 2 == 1),
                               reset=reset, step=lambda _: (None, None, ~first, report))
    monkeypatch.setattr(train, "Course", build)
    monkeypatch.setattr(train, "prepare", lambda _: None)
    agent = SimpleNamespace(device="cpu", actor=lambda _: None, lower="fixed", curriculum=Curriculum())
    before = torch.get_rng_state()
    env = train.check_course(agent, 5, 42, None, smoke_replay=True)
    assert "smoke_replay update=5 seed=100942 stage=3" in capsys.readouterr().out
    assert torch.equal(draws[0], torch.rand(3, generator=torch.Generator().manual_seed(100942)))
    report["complete"][[1, 3, 5]] = False
    with pytest.raises(ValueError, match="Incident smoke replay"):
        train.check_course(agent, 5, 42, env, smoke_replay=True)
    report["complete"].fill_(True)
    report["complete"][125] = False
    report["danger"][125] = True
    report["risks"][125, 4] = True
    with pytest.raises(ValueError, match="Incident smoke replay"):
        train.check_course(agent, 5, 42, env, smoke_replay=True)
    assert '"row": 125' in capsys.readouterr().out
    assert agent.curriculum == Curriculum() and torch.equal(before, torch.get_rng_state())
    assert all(torch.equal(draws[0], sample) for sample in draws)
