"""Portable regression checks for the upper PPO contract. No body weights or network needed."""
import copy
import math

import numpy as np
import pytest
import torch

from mjlab_microduck.avoidance import DIM, SIGNATURE, WEIGHTS
from mjlab_microduck.avoidance.environment import next_distance, select_layout, terms
from mjlab_microduck.avoidance.policy import Avoidance, fingerprint
from mjlab_microduck.avoidance.ppo import Curriculum, PPO, STEPS, read_checkpoint, returns, seed_all
from mjlab_microduck.avoidance.sensors import (HALF, cast, channels, panels, project, ray_grid,
                                               visibility, vote)
from mjlab_microduck.sim.tof import Tof


def test_signature_and_immutable_lower():
    assert DIM == 982 and SIGNATURE["limits"] == [.20, .12, .30]
    assert len(SIGNATURE["frozen"]) == 3
    assert SIGNATURE["output"] == ["vx_m_s", "vy_m_s", "yaw_rad_s"]
    with pytest.raises(ValueError):
        PPO({}, torch.nn.Linear(1, 1), "cpu")


def test_launch_held_and_zero_overrides():
    actor = Avoidance()
    x = torch.zeros(4, DIM)
    actions = torch.arange(4)
    assert not actor.proposal(x, actions).any()
    x[:, -6] = .20
    assert torch.equal(actor.proposal(x, actions)[:, 1], torch.tensor([0., .12, .12, -.12]))
    x[:, -2] = 13
    x[:, -8] = .12
    assert actor.proposal(x, actions)[3, 1] == .12
    x[:, -2] = 14
    assert torch.equal(actor.proposal(x, actions), actor.commands)
    x[:, 4] = float("nan")
    assert not actor.proposal(x, actions).any()


def test_extremes_finite_log_prob_of_real_sample_and_deterministic_output():
    x = torch.full((8, DIM), 1e5)
    x[1::2] *= -1
    net = Avoidance()
    logits, v = net.evaluate(x)
    assert torch.isfinite(logits).all() and torch.isfinite(v).all()
    dist = torch.distributions.Categorical(logits=logits)
    ids = dist.sample()
    assert torch.allclose(dist.log_prob(ids), logits.log_softmax(-1).gather(1, ids[:, None])[:, 0])
    assert torch.equal(net(x), net.proposal(x, logits.argmax(1)))
    assert (net(x).abs() <= torch.tensor(SIGNATURE["limits"])).all()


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
