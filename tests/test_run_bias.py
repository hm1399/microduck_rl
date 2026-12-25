import json
import math
import sys
from dataclasses import asdict
from types import SimpleNamespace as NS

import pytest
import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_handoff_env_cfg import RunBiasCommand, WalkHandoffCommand
from mjlab_microduck.skill_contract import OBS

TASK = "Mjlab-Run-Bias-Flat-MicroDuck"
V2 = "Mjlab-Run-Bias-V2-Flat-MicroDuck"
BASE = "Mjlab-Run-Stop-V5-Flat-MicroDuck"


def test_rollout_recorder_keeps_unfinished_episodes_without_mutating_rewards(capsys):
    cfg = load_env_cfg(TASK).recorders["run_bias_rewards"]
    assert "run_bias_rewards" not in load_env_cfg(TASK, play=True).recorders
    assert "run_bias_rewards" not in load_env_cfg(BASE).recorders
    terms = ["stable_run_direction", "upright", "straight_run_progress", "running_flight_phase"]
    buf = torch.tensor([[.02, 1., .20, 0.], [0., 1., .70, 0.]])
    before = buf.clone()
    env = NS(device="cpu", num_envs=2, reward_manager=NS(active_terms=terms, _step_reward=buf))
    recorder = cfg.func(cfg, env)
    capsys.readouterr()
    for _ in range(119):
        recorder.record_post_step()
    assert not capsys.readouterr().out
    torch.testing.assert_close(buf, before)
    buf[0, 3] = .5
    recorder.record_post_step()
    recorder.record_post_step()
    out = capsys.readouterr().out
    assert json.loads(out.split("[run-bias] positive_steps ")[1]) == {
        "samples": 240, "stable_run_direction": 120,
        "straight_run_progress": 240, "running_flight_phase": 1,
    }
    assert out.count("positive_steps") == 1


@pytest.mark.parametrize("task,envs,iters", [(TASK, 64, 5), (V2, 64, 5), (V2, 2048, 1500)])
def test_run_bias_train_cli_accepts_the_recorder(monkeypatch, task, envs, iters):
    from mjlab.scripts import train

    parsed = []
    monkeypatch.setattr(train, "launch_training", lambda **kw: parsed.append(kw))
    monkeypatch.setattr(sys, "argv", [
        "train", task, "--env.scene.num-envs", str(envs), "--agent.max_iterations", str(iters),
        "--agent.seed", "42", "--agent.logger", "tensorboard", "--agent.resume", "True",
        "--agent.load_run", "warm_start_base", "--agent.load_checkpoint", "base_ckpt.pt",
    ])
    train.main()
    record, = parsed
    assert record["task_id"] == task
    assert "run_bias_rewards" in record["args"].env.recorders
    assert record["args"].agent.algorithm.symmetry_cfg["mirror_loss_coeff"] == (2. if task == V2 else .5)


def test_v2_only_changes_training_mirror_weight_and_run_name():
    before, after = load_rl_cfg(TASK), load_rl_cfg(V2)
    assert before.algorithm.symmetry_cfg["mirror_loss_coeff"] == .5
    assert after.algorithm.symmetry_cfg["use_mirror_loss"]
    assert not after.algorithm.symmetry_cfg["use_data_augmentation"]
    before.experiment_name = before.run_name = "microduck_run_bias_v2"
    before.algorithm.symmetry_cfg["mirror_loss_coeff"] = 2.
    assert asdict(before) == asdict(after)
    assert load_rl_cfg(TASK).algorithm.symmetry_cfg["mirror_loss_coeff"] == .5
    for play in (True, False):
        v1, v2 = (load_env_cfg(task, play=play) for task in (TASK, V2))
        assert v1.commands["twist"] == v2.commands["twist"]
        assert tuple(v2.observations["actor"].terms) == OBS
        assert v1.rewards.keys() == v2.rewards.keys()
        for name in v1.rewards:
            assert v1.rewards[name].weight == v2.rewards[name].weight


def test_bias_uses_existing_observations_commands_and_delays():
    cfg, old = load_env_cfg(TASK), load_env_cfg(BASE)
    assert tuple(cfg.observations["actor"].terms) == OBS
    assert list(cfg.observations["critic"].terms) == list(old.observations["critic"].terms)
    assert vars(cfg.commands["twist"]) == vars(old.commands["twist"])
    assert set(cfg.rewards) - set(old.rewards) == {"stable_run_direction"}
    for name in old.rewards:
        assert cfg.rewards[name].weight == old.rewards[name].weight
    flight = cfg.rewards["running_flight_phase"]
    assert flight.weight == 5. and flight.params["max_flight_s"] == .08
    assert cfg.rewards["stable_run_direction"].params["flight_params"] == flight.params
    assert "stable_run_direction" not in load_env_cfg(TASK, play=True).rewards
    lag = cfg.scene.entities["robot"].articulation.actuators[0]
    assert (lag.delay_min_lag, lag.delay_max_lag) == (0, 6)
    rl = load_rl_cfg(TASK)
    assert rl.experiment_name == rl.run_name == "microduck_run_bias"
    assert rl.max_iterations == 1500 and rl.num_steps_per_env == 24


def test_signed_rate_wrap_and_partial_reset(monkeypatch):
    c = object.__new__(RunBiasCommand)
    c._env = NS(step_dt=.02)
    c.previous_yaw = torch.tensor([math.pi-.001, -math.pi+.001, .8])
    c.robot = NS(data=NS(heading_w=torch.tensor([-math.pi+.001, math.pi-.001, .9])))
    c.rate, c.bias, c.elapsed = torch.zeros(3), torch.zeros(3), torch.ones(3)
    c.straight = torch.ones(3, dtype=torch.bool)
    monkeypatch.setattr(WalkHandoffCommand, "_update_command",
                        lambda cmd: cmd.straight.__setitem__(2, False))
    c._update_command()
    torch.testing.assert_close(c.rate, torch.tensor([.1, -.1, 0.])/21, atol=1e-6, rtol=0)
    torch.testing.assert_close(c.bias, c.rate/21)
    assert c.elapsed[2] == 0
    before = c.bias.clone()
    c.next_rates(c.robot.data.heading_w)
    torch.testing.assert_close(c.bias, before)
    monkeypatch.setattr(WalkHandoffCommand, "reset", lambda *args: {})
    c.reset(torch.tensor([0]))
    assert all(x[0] == 0. for x in (c.rate, c.bias, c.previous_yaw, c.elapsed))
    assert c.bias[1] == before[1] < 0


def test_steady_straight_running_pays_more_than_side_bias_or_hopping():
    n = 13
    data = NS(heading_w=torch.zeros(n), root_link_lin_vel_b=torch.tensor([[.5, 0., 0.]]).repeat(n, 1),
              root_link_pos_w=torch.tensor([[0., 0., .12]]).repeat(n, 1),
              projected_gravity_b=torch.tensor([[0., 0., -1.]]).repeat(n, 1),
              body_link_quat_w=torch.tensor([[[.7071068, 0., -.7071068, 0.]]]).repeat(n, 1, 1))
    class Scene(dict):
        pass

    feet = NS(found=torch.zeros(n, 2), current_air_time=torch.tensor([[.02, .06]]).repeat(n, 1))
    scene = Scene(robot=NS(data=data))
    scene.terrain = NS(env_origins=torch.zeros(n, 3))
    scene.sensors = {"feet_ground_contact": NS(data=feet)}
    cmd = dict(twist=data.root_link_lin_vel_b.clone(), head_pose=torch.zeros(n, 4))
    bias = torch.zeros(n)
    term = NS(elapsed=torch.ones(n), straight=torch.ones(n, dtype=torch.bool),
              start_heading=torch.zeros(n), next_rates=lambda _: (None, bias))
    env = NS(scene=scene, _level_head_body_id=0,
             command_manager=NS(get_term=lambda _: term, get_command=cmd.get))
    bias[1:3] = torch.tensor([.08, -.08])
    feet.current_air_time[3] = .04  # synchronous jump gets no flight credit
    feet.current_air_time[4] += .1  # excessive flight
    data.root_link_lin_vel_b[5, 0] = .25
    data.root_link_pos_w[6, 2] = .07
    term.straight[7] = False
    data.heading_w[8] = math.pi
    bias[9] = torch.nan
    cmd["head_pose"][10, 1] = .2
    term.elapsed[11] = 0.
    cmd["twist"][12] = 0.
    params = load_env_cfg(TASK).rewards["stable_run_direction"].params
    actual = mdp.stable_run_direction(env, **params)
    torch.testing.assert_close(actual, torch.tensor([4., 2., 2., 1., 1.] + [0.]*8))
    with pytest.raises(ValueError):
        mdp.stable_run_direction(env, width=0, flight_params={})
