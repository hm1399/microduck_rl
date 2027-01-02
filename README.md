# Microduck RL

<img width="2215" height="884" alt="image" src="https://github.com/user-attachments/assets/5db7cc83-b3ce-4f7c-83f0-0572a63baed7" />


RL training environments for [Microduck](https://github.com/pollen-robotics/microduck) —
a ~800 g, ~25 cm tall bipedal robot — built on
[mjlab](https://github.com/mujocolab/mjlab) (MuJoCo Warp) with PPO.
Policies are trained here at 50 Hz, exported to ONNX, and deployed on the real
robot by the runtime in [pollen-robotics/microduck](https://github.com/pollen-robotics/microduck).

### Local avoidance in simulation

`Mjlab-Avoidance-A1-Flat-MicroDuck` has a dedicated Colab entry point. It runs a
982-input upper policy at 50 Hz on the calibrated flat, tall-panel fixture. Its three
outputs are absolute speed proposals in m/s, m/s and rad/s. They require the
clearance, command-age and cancellation checks. Keep this model out of the
61-input joint policy loader and hardware publisher.

A1 revision five uses `opening-offset-v5`. A three-frame range vote supplies a
remembered opening angle. The upper policy learns the odds of stopping from
measurements in the current corridor. Each of the three frames contributes
one of four states (occupied within 1 m, buffer up to 1.2 m, clear or unknown).
Their age cutoffs are 100, 170 and 240 ms respectively. The full range image
and feedback determine the conditional approach and value. The independent
release gate still requires fresh measurements, visibility and permission.

The forward request at input index 976 is zero when inactive and normally
0.20 m/s when active. After 14 consecutive straight drive ticks, the request
drops to 0.16 m/s for a recent horizontal hit within 1.20 m and 0.60 m of
the path axis. Only the last three measurements younger than 240 ms count.
The same limit applies to straight cruising after an actual movement and
stop until episode reset. An initially denied launch does not count as a stop.
The four actions select an immediate stop or a calibrated approach with zero,
−0.03 or +0.03 rad adjustment to the turn magnitude. The release gate
checks turn compatibility separately. An empty corridor uses the calibrated
gyro correction. After 14 consecutive drive ticks and at least 0.55 rad of
measured rotation towards the opening, forward speed is limited to 0.16 m/s.
Both the proposal and the independent gate enforce this limit. For the first
14 ticks of a straight restart after a completed launch, both use the side
opposite the sign of the integrated yaw. The initial transfer and confirmed
openings retain their calibrated side. A zero proposal always stops.

An auxiliary binary loss (weight 0.05) compares the stop logit to the total
probability of the three moving choices. It uses current measured blockage
and permission to move. Unresolved waits supply no label. A checkpoint
stores the measured block, permission, pending waits and the pre-step
launch, interruption and speed request. The first and final smoke receipts
check the actual side, vetoes, restart speed and per-environment resets.

PPO samples one of four labels and uses its own log probability. Deterministic
inference adds probabilities only for labels that currently give identical
three-axis commands. Stop wins a tie. Cancellation still zeroes all axes.
Each rollout records both permission and mandatory waits. When a clear,
stable body is waiting for its confirmation frames or next fresh command,
motion remains blocked and logged. Neither waiting nor asking to move then
incurs a choice penalty. Requests into an obstacle still incur a penalty.
Use a fresh upper policy, optimizer and run tag for this version. The earlier
A1 runs are only suitable for diagnosis with their matching code.

The workspace launcher verifies and stages three private, normalized exports
under `build/avoidance-bodies/<name>/policy.onnx`. It starts the upper actor,
critic and optimizer from scratch. The following commands document the inner
Colab worker after staging. Use the workspace handoff for backups and release.

```bash
uv run python -m mjlab_microduck.avoidance.train Mjlab-Avoidance-A1-Flat-MicroDuck \
  --env.scene.num-envs 64 --agent.max_iterations 5 --agent.seed 42
uv run scripts/export.py Mjlab-Avoidance-A1-Flat-MicroDuck \
  --checkpoint-file "$RUN/model_4.pt" --num-envs 1 --onnx-file "$RUN/proposal.onnx"
```

See [the observation and body contract](src/mjlab_microduck/avoidance/__init__.py),
[training environment](src/mjlab_microduck/avoidance/environment.py) and
[upper-policy tests](tests/test_avoidance.py). A continuation restores the saved
optimizer, normalization, training step, curriculum and Torch random stream.
Simulation starts again from a verified standing pose, so later trajectories may differ.

The five-update GPU smoke also checks the incident development seed (100942
for training seed 42) on 160 evaluation rows after update five. It keeps the
64 training environments, performs no extra updates and leaves the curriculum
unchanged. Each of the 16 groups needs at least eight completions out of ten
with zero unsafe rows overall. A successful smoke cannot replace subsequent
checks of the changing policy during training.

An unsafe development check terminates the run before publishing that
update as a checkpoint. The trainer tries to save `avoidance_failure.bin` next
to the segment receipt (in the run directory for a standalone job). This
diagnostic has the upper policy, the failing input and per-tick commands and
braking measurements. It also records torso position and velocity, support
throughout each control tick, travel, effective delays and request history.
Those fields are for audit only. The diagnostic has no optimizer, cannot
resume training and cannot be exported. Use the private segmented launcher to retain it on a failed run.

<!-- HERO VIDEO — real robot montage: walking, standup, roulade, roller skating.
     Keep it short (~30 s) and real-robot-first: this is the "why should I care" shot. -->

https://github.com/user-attachments/assets/50c3d537-8db2-4005-9d9c-3472faeec4d0

The repo encodes the full sim2real recipe: [BAM](https://github.com/Rhoban/bam)
actuator physics, domain randomization, backlash simulation, and the
reward-design lessons that made it work
(see [AGENTS.md](AGENTS.md) for the distilled playbook).

## Quickstart

Requires a CUDA GPU (training runs through MuJoCo Warp) and [uv](https://docs.astral.sh/uv/).

> **On ARM boxes (DGX Spark / GB10, Jetson):** `uv sync` pulls ~2 GB of CUDA
> wheels on first run and uv's default 30 s HTTP timeout can abort mid-download.
> Export `UV_HTTP_TIMEOUT=600` for the first sync. 

```bash
git clone https://github.com/pollen-robotics/microduck_rl
cd microduck_rl

# train the walking policy (uses your GPU; ~1-2 h for a usable gait at 4096 envs)
uv run train Mjlab-Velocity-Flat-MicroDuck --env.scene.num-envs 4096

# watch a trained policy in the viewer
uv run play Mjlab-Velocity-Flat-MicroDuck --wandb-run-path <entity/project/run_id>

# export to ONNX for deployment
uv run scripts/export.py Mjlab-Velocity-Flat-MicroDuck --wandb-run-path <...>
uv run publish --onnx output.onnx --repo <user>/microduck-<name> --kind episodic --duration-s 4.0   # share it (see "Publishing a policy")

# drive the exported policy in CPU MuJoCo with the keyboard
uv run scripts/infer_policy.py --walking output.onnx
```

Resume from a checkpoint:

```bash
uv run train Mjlab-Velocity-Flat-MicroDuck --env.scene.num-envs 4096 \
    --agent.run-name resume --agent.load-checkpoint model_29999.pt --agent.resume True
```

For managed Colab runs the workspace launcher supplies
`MICRODUCK_TRAINING_SEGMENT` to `MicroduckOnPolicyRunner`. This internal
single-device setting records the overall update target, the previous saved
index, a monotonic deadline and a local receipt path. The launcher passes only
the remaining updates to `learn`. A saved `model_1.pt` contains two completed
updates, so the next index is 2. The runner checks the curriculum step counter
and restores the optimizer's adaptive learning rate. It saves at the configured
interval, after five minutes at the next update, and before a planned pause.
The launcher verifies the private backup and release before another allocation.
Active simulation episodes restart on the new runtime. Ordinary training
without this setting keeps the original runner behaviour.

No GPU? Add `--hf-jobs` to any train command to run it on Hugging Face Jobs
instead of locally (see [scripts/hf/README.md](scripts/hf/README.md)).

Train the randomized stand-up task with the exact task ID below. Its W&B
experiment name and run name are both `v6-StandUp`:

```bash
uv run train v6-StandUp --env.scene.num-envs 4096 --agent.max_iterations 15000
```

## Tasks

`uv run list-envs` prints the live registry. Flat/Rough variants exist where noted.

<!-- SHOWCASE GRID — one short GIF per task family (sim or real), 3 per row.
     Priority order if you only record a few: Velocity, VelStand (fall+recover),
     Roulade, SitStand, Rollers/Swizzle, BallKick. -->

| Task id | Terrain | Description |
|---|---|---|
| `Mjlab-Velocity-{Flat,Rough}-MicroDuck` | flat/rough | **The main task**: walking with velocity commands + head-pose commands |
| `Mjlab-Velocity-Sym-Rough-MicroDuck` | groundcontact, ramps, low boards | Transfer Velocity-Sym v1 checkpoint 3999 at its final curriculum settings. Includes flat ground, 3% and 6% grades and 4 mm and 8 mm surface changes. Uses the v2 lag range and the replay collision model, including in the backlash variant. The 61-D actor has no terrain input. [Colab training and evaluation plan](https://github.com/hm1399/mujoco/blob/main/docs/terrain_walk.md). |
| `Mjlab-Velocity-Sym-Rough-V2-MicroDuck` | groundcontact, ramps, low boards | Same 3999 transfer and terrain. Rehearse −0.20 m/s straight reverse on 20% of general moving draws. Keep standing, spin and forward-only practice. Play and export retain the original commands. |
| `Mjlab-Velocity-Sym-Rough-V3-MicroDuck` | groundcontact, ramps, low boards | Inherits v2 verbatim (including −0.20 m/s reverse rehearsal) and adds forward-only `straight_walk_progress` (weight 1.5, 12° heading cone) to suppress lateral lane drift on ramps and low boards without touching reverse/strafe/turn. |
| `Mjlab-Velocity-Sym-Rough-V4-MicroDuck` | groundcontact, ramps, low boards | Inherits v3 verbatim (reverse rehearsal, 5 terrains, delay envelope, forward-only `straight_walk_progress`) and increases PPO bilateral `mirror_loss_coeff` from `0.5` to `2.0` to eliminate systematic one-sided yaw bias on latency forward walks and reverse. |
| `Mjlab-Velocity-Sym-Rough-V5-MicroDuck` | groundcontact, ramps, low boards | Inherits v4 verbatim (including 4× bilateral `mirror_loss_coeff=2.0`) and adds neutral-command world-frame `level_head_walking` (weight 2.0, gated on `head_pose==0`, upright & velocity tracking) to bring terrain world head pitch P95 below 10°. |
| `Mjlab-Velocity-Sym-Rough-V6-MicroDuck` | groundcontact, ramps, low boards | Inherits v5 verbatim (reverse rehearsal, 5 terrains, delay envelope, 4× mirror loss, `level_head_walking w=2.0`) and scales `straight_walk_progress` weight from `1.5` to `6.0` to eliminate remaining `up6`/`boards8` lane-edge misses. |
| `Mjlab-Velocity-Sym-Rough-V7-MicroDuck` | groundcontact, ramps, low boards | Starts from the same 3999 walker and v5 rewards, including straight progress at 1.5. Of eligible general movement samples, 20% remain pure reverse, 8% each request left and right at 0.20 m/s, and 64% retain the sampled twist. Standing, spin, forward-only, play and export commands are unchanged. |
| `Mjlab-Velocity-Sym-Rough-V8-MicroDuck` | groundcontact, ramps, low boards | v7 sampling plus training-only `lateral_walk_progress` at weight 1.5. Scores supported side steps along the left/right axis at command onset with 12° yaw tolerance. No change to play or observation inputs. |
| `Mjlab-Velocity-Sym-Rough-V9-MicroDuck` | groundcontact, ramps, low boards | Each side receives 4% of eligible movement draws, down from 8% in v8. Keeps v8 rewards, 20% straight reverse, identical delays and play commands. |
| `Mjlab-Velocity-Sym-Rough-V10-MicroDuck` | groundcontact, ramps, low boards | v8 draws and rewards. Captures the command-start heading after forward kinematics refresh the reset pose. Retains the original heading until the next command. |
| `Mjlab-Velocity-Sym-Rough-V11-MicroDuck` | groundcontact, ramps, low boards | Keeps v10's fixed axes and draws. A small net turn over the last 50 steps can earn partial lateral credit, capped at half scale and attenuated by heading error. Training only. |
| `Mjlab-Velocity-Sym-Rough-V12-MicroDuck` | groundcontact, ramps, low boards | Keeps v11's commands and rewards. Both variants resample training actuator lag every 1,000 target writes with staggered phases and the same 0–6 range. At 200 Hz this takes 5 s without resets. Partial episode resets add a batch write and shorten the interval. Sensing and playback are unchanged. |
| `Mjlab-Velocity-Sym-Rough-V13-MicroDuck` | groundcontact, ramps, low boards | v11 with immediate position targets on every eighth training row. All rows advance the 0–6 lag buffer every write and resample every 200 writes. Both variants preserve sensing and playback. |
| `Mjlab-Velocity-Sym-Rough-V14-MicroDuck` | groundcontact, ramps, low boards | v11 with a bounded cost for the last second of net yaw on pure side commands (24° width, −0.5 weight). Both variants keep v11 actuator timing, observations and playback. |
| `Mjlab-Velocity-Sym-Rough-V15-MicroDuck` | groundcontact, ramps, low boards | v14 with the PPO mirror loss coefficient raised from 2.0 to 4.0. Both variants reuse v14 training and play environments. No action blending or data augmentation. |
| `Mjlab-Velocity-Sym-Rough-V16-MicroDuck` | groundcontact, ramps, low boards | v15 plus training-only `forward_yaw_drift` (−0.5, 18°) on pure forward commands. Tracks net yaw since the command began, capped at one second of history. Both standard and backlash retain the v15 latency and play settings. |
| `Mjlab-Velocity-Sym-Rough-V17-MicroDuck` | groundcontact, ramps, low boards | Replaces v16's rolling forward yaw cost with `forward_heading_error` (−0.5, 18°) against the heading at command onset. Reuses the post-reset reference in both variants. Keeps the side cost, commands and observations unchanged. |
| `Mjlab-Velocity-Sym-Rough-V18-MicroDuck` | groundcontact, ramps, low boards | Integrates body gyro and projected vertical at 200 Hz on straight forward draws ≥0.25 m/s. Sends a bounded 50 Hz yaw-rate request after one tick, with a 0.10 rad deadband, gain 2 and 0.60 rad/s limit. Keeps v17 rewards on the original intent. Warm start from terrain v5 checkpoint 1500 with a fresh optimizer. |
| `Mjlab-Velocity-Sym-Rough-V19-MicroDuck` | groundcontact, ramps, low boards | Keeps v18 and doubles the level-head walking weight from 2 to 4. |
| `Mjlab-Velocity-Sym-Rough-V20-MicroDuck` | groundcontact, ramps, low boards | Adds a bounded cross-track cost (0.18 m scale, −0.35 weight) on straight forward draws in training. Capture the position and heading together after each reset or command change. Both v20 variants retain v19 observations, playback, actuator timing and the terrain v5 checkpoint 1500 warm start. |
| `Mjlab-Velocity-Sym-Rough-V21-MicroDuck` | groundcontact, ramps, low boards | Splits v20’s lateral yaw cost equally between the last second and the command-start heading. Same weight, width, observations, and play configuration. |
| `Mjlab-Velocity-Sym-Rough-V22-MicroDuck` | groundcontact, ramps, low boards | Starts from the v19 recipe and raises the supported lateral progress weight from 1.5 to 3.0 in training. Same v5-1500 warm start and play settings. |
| `Mjlab-Velocity-Sym-Rough-V23-MicroDuck` | groundcontact, ramps, low boards | Uses v22 with immediate actuator targets on one in eight training rows. Other rows retain lag 0–6. Observation timing, rewards, v5-1500 warm start and play stay unchanged. |
| `Mjlab-Velocity-Sym-Rough-V24-MicroDuck` | groundcontact, ramps, low boards | Uses v22 with immediate actuator targets on one in sixteen training rows (stride 16 vs v23's stride 8). Other rows retain lag 0–6. Observation timing, rewards, v5-1500 warm start and play stay unchanged. |
| `Mjlab-Velocity-Sym-Rough-V25-MicroDuck` | groundcontact, ramps, low boards | Keeps v24 verbatim (v5-1500 warm start, lhw 4, mirror 4, lateral progress 3, stride 16) and disables training-time IMU yaw-rate heading feedback so unassisted yaw drift is directly exposed to PPO. |
| `Mjlab-Velocity-Sym-Rough-V26-MicroDuck` | V22 + lateral-only immediate targets on 50% of pure-lateral commands (IMU ON, 100% 0–6 lag on terrain) |
| `Mjlab-Velocity-Sym-Rough-V27-MicroDuck` | V26 + 50/50 mixed IMU heading feedback (odd envs assisted, even envs unassisted) |
| `Mjlab-VelStand-{Flat,Rough}-MicroDuck` | flat/rough | Walking + fall recovery in one policy |
| `Mjlab-StandUp-{Flat,Rough}-MicroDuck` | flat/rough | Stand up from face-down/face-up/sitting, then hold the stand + body-pose control |
| `v6.11-FaceUpStand` | flat | Rear-tilt recovery from the original v6 checkpoint. Recovery time scores zero at 3 s, with quadratic early credit and increasing late cost. The longest uninterrupted stand earns up to 8 points over 5 s. |
| `v6-StandUp` / `v6-StandUp-Rough` | flat/rough | Broad randomized standing/sitting/fallen starts, progressively widened during training |
| `Mjlab-SitStand-{Flat,Rough}-MicroDuck` | flat/rough | Commanded sit ↔ stand in one policy, gently, head commandable |
| `Mjlab-SitStand-Level-Flat-MicroDuck` | flat | Independent sit/stand experiment. Rewards world-level gaze at rest, with neutral, yaw-only and full head commands. Use `--sitstand` and `--new-cmd-obs` for standalone replay. |
| `Mjlab-SitStand-Level-V2-Flat-MicroDuck` | flat | Same 61→14 interface and listening curriculum. Penalizes head-ground contact in every posture and excessive uncommanded head tilt throughout transitions. Check the descent and rise even if the final posture is level. |
| `Mjlab-SitStand-Level-V3-Flat-MicroDuck` | flat | Retains v2 and scores signed progress of trunk height and both knees toward the moving target. Verify that each rise begins seated and each descent begins standing. |
| `Mjlab-SitStand-Level-V4-Flat-MicroDuck` | flat | Uses both knees for the Gaussian and L1 tracking terms. Keeps the full leg pose in the composite score and v3's progress and impact constraints. Check shin support to distinguish sitting from squatting. |
| `Mjlab-SitStand-Level-V5-Flat-MicroDuck` | flat | Retains v4's knee tracking and adds a qpos-side limit-proximity penalty on the 10 leg joints (6° interior margin) to prevent seated hip-roll pinning past ±22°. |
| `Mjlab-SitStand-Level-V6-Flat-MicroDuck` | flat | Retains v5's knee tracking and 6° leg limit margin. Changes `head_tilt` calibration from 45° to 25°, keeping ≤8° free. [Verify a completed rise](https://github.com/hm1399/mujoco/blob/main/docs/scoring.md) before comparing pitch. The calibration imposes no hard angular bound. |
| `Mjlab-GroundPick-{Flat,Rough}-MicroDuck` | flat/rough | Crouch and touch the ground with the mouth tip, return to stand |
| `Mjlab-BallKick-Flat-MicroDuck` | flat | Kick a 70 mm / 15 g ball forward (actor is ball-blind) |
| `Mjlab-Roulade-Flat-MicroDuck` | flat | Forward roll over the head, land back on the feet |
| `Mjlab-Run-Level-Flat-MicroDuck` | flat | Run-Sym v1 warm start, neutral-gaze world head leveling at 0.50 m/s and 0.42 m/s turns. Evaluate without `--level-run-head`. |
| `Mjlab-Run-Handoff-Flat-MicroDuck` | groundcontact | Run-Level warm start. Half of resets sample single-support walking states. Reward level gaze and original-heading progress during straight runs. |
| `Mjlab-Run-Line-Flat-MicroDuck` | groundcontact | Run-Handoff 750 warm start. Adds a precision reward for sustained forward alignment. Keeps the same observation and action layout. |
| `Mjlab-Run-Stop-Flat-MicroDuck` | groundcontact | Run-Handoff 750 warm start. Schedules mid-stride 0.50 m/s -> zero-twist stops alongside full runs and rewards rapid upright braking with a world-level head. Keeps the 61 -> 14 contract. |
| `Mjlab-Run-Stop-V2-Flat-MicroDuck` | groundcontact | Run-Handoff 750 warm start. Preserves all Run-Handoff rewards and 10 s straight runs, widening actuator lag DR to 0..6 physics steps (200-step periodic) and `joint_vel` lag to 0..1 steps (64-step periodic) so nominal 0-lag braking is in-distribution alongside 15-30 ms latency. |
| `Mjlab-Run-Stop-V3-Flat-MicroDuck` | groundcontact | Retains v2's 0..6 physics-step delay envelope and adds `running_flight_phase` (alternating double-flight reward gated on `vx >= 0.40` and world-level head, zero during walk/stop) to preserve a true >=5% running flight phase across nominal and latency. |
| `Mjlab-Run-Stop-V4-Flat-MicroDuck` | groundcontact | Calibrates v3's `running_flight_phase` weight from 1.5 to 12.0 with an 80 ms flight-burst cap (`max_flight_s=0.08`) to overcome the Fr=0.255 fast-walk basin while preserving v2's 0..6 delay envelope and dual-profile braking. |
| `Mjlab-Run-Stop-V5-Flat-MicroDuck` | groundcontact | Tunes v4's `running_flight_phase` weight from 12.0 down to 5.0 (keeping `max_flight_s=0.08` and v2's 0..6 delay envelope) to hold the ~15–20% alternating flight and zero hip-yaw limit-excess basin through full latency-stop convergence. |
| `Mjlab-Run-Bias-Flat-MicroDuck` | groundcontact | Transfer Run-Stop v5 checkpoint 1250. Score sustained yaw bias during actual forward progress with extra credit for alternating flight. The actor still uses the same 61 inputs, with no simulator position feedback. [Plan and tests](https://github.com/hm1399/mujoco/blob/main/docs/run_bias.md). |
| `Mjlab-Run-Bias-V2-Flat-MicroDuck` | groundcontact | Same 1250 transfer and environment. Increase the PPO mirror-loss coefficient from 0.5 to 2.0. Inference still uses a single raw actor. |
| `Mjlab-Velocity-Flat-MicroDuck-Rollers` | flat | Roller-skate velocity tracking (passive wheels under the feet) |
| `Mjlab-Velocity-Swizzle-MicroDuck` | flat | Classic symmetric swizzle skating |
| `Mjlab-RollerCrouch-Flat-MicroDuck` | flat | Crouch while gliding on rollers |
| `Mjlab-RollerSlope-Flat-MicroDuck` | slope | Glide down slopes on rollers |
| `Mjlab-RollerStandUp-Flat-MicroDuck` | flat | Stand up from the ground onto the wheels |
| `Mjlab-Spin-Flat-MicroDuck` | flat | Fast spin in place on rollers |

The v18 ONNX still consumes 61 observations and returns 14 joint actions.
Heading feedback is separate simulation state. For paired simulation, call
`PolicyInference.enable_terrain_heading()` before the first action, reset on a
new command or episode, and run four 5 ms physics solves per inference.
Use the workspace `review_terrain_heading.py` to compare against the raw walker.
Keep the default raw evaluation and any hardware runtime unchanged.

At deployment the runtime hot-swaps these policies (walk / recover / trick)
behind a shared 61-dimensional observation contract, so any of them can take
over the robot at any moment. `scripts/infer_policy.py` rehearses exactly that:

```bash
uv run scripts/infer_policy.py --walking walk.onnx --standing stand.onnx \
    --sitstand sitstand.onnx --roulade roulade.onnx --new-cmd-obs
```

Keyboard-driven (velocity commands, `G` ground pick, `Y` sit/stand, `R` roulade,
`K`/`L` kicks); `--debug`, `--save-csv`, `--record` support sim2real comparisons.
The servos are simulated with the same BAM M6 XL330 model the policies are
trained against (voltage control + load-dependent friction, via
`bam.mujoco.MujocoController`); `--vin` / `--vin-drop-gain` / `--kp-fw` pin the
training DR ranges to one value, `--no-bam` falls back to the XML PD actuators.

For local simulation with an arrow pad, add `--running run.onnx --run-speed 0.50
--control-port 8767 --auto-recover` to a session with `--walking`, `--standing`
and `--new-cmd-obs`. Send the JSON velocity packet
`{"type":"velocity","x":0.5,"y":0,"yaw":0,"run":true}` to the local UDP port
while Shift is held. Omit `run` or set it to false to walk. Zero velocity
selects standing. Fall recovery takes priority until upright confirmation.
The terminal arrow controls are unchanged.

For Run-Sym v1 only, add `--level-run-head` at action scale 1 to compensate
head pitch in CPU simulation. This option uses the neck and head joints and
projected gravity at forward run commands of 0.40–0.50 m/s. It adjusts the
head pitch command and the pitch action before recording action history.
On release, zero twist takes effect immediately. The runner brakes for up
to 35 control ticks before the standing policy takes over. Switching to walk
selects the walker immediately with brief pitch support. Manual head control
and recovery take priority. The exported ONNX and hardware runtime do not
include this compensation.

### Terrain v28

`Mjlab-Velocity-Sym-Rough-V28-MicroDuck` and its Backlash variant use v26
heading feedback and lateral target gating. Only during training, the actor
resamples its angular velocity lag (0 or 1 control step) every 8 control
steps. Look for `[terrain-v28] actor_gyro lag=0-1 period=8` and the v27
history marker. Play, deployment clocks and the 61-to-14 interface stay
unchanged. Start from the v5 iteration 1500 checkpoint with a fresh optimizer.

### Terrain fault history

Training runs for V27 and V28 (including Backlash) keep a device-local ring of the latest 16
physics samples at 200 Hz. Play and older recipes retain their previous hooks.
Look for `[terrain-history] armed` in the private training log. The first
`[terrain-v18] nonfinite` line identifies the affected row and total count.
For that row, read the subsequent `[terrain-history] {` lines as JSON after
removing the prefix. Require consecutive indices from zero to `total - 1`.
The records stop at termination, before reset, and exclude earlier episodes.
Nonfinite numbers appear as strings (`nan`, `inf`, `-inf`).

`step` is the one-based control counter and `substep` runs from 1 to 4.
`episode_tick` counts completed control steps before this tick. Each signal
is a flattened row in simulator order. Foot sites and forces are left then
right. Subtract `origin` from world positions to inspect the local deck.
`sampled_lag` is the buffer draw. Use `target` for the actual position target
after delay and immediate bypass. `push_tick_dv` contains the most recent
push tick and recorded world velocity change (−1 if absent). Derived site
and force readings may lag the integrated state by one physics substep.
This diagnostic record cannot restore a simulation or certify a policy.

### Walking takeovers and skill checks

Generate the walking bank before constructing a Run-Handoff or Run-Line
training environment. Play and export work independently of this bank.

```bash
uv run scripts/collect_walk_starts.py --walking walk.onnx
uv run --with pytest python -m pytest tests/test_skill_handoff.py tests/test_handoff_cuda.py tests/test_run_line.py
uv run scripts/validate_skill_chain.py --walking walk.onnx --standing stand.onnx \
    --running run.onnx --json build/chain.json
```

The default bank is `build/walk_starts.npz`. Set `MICRODUCK_WALK_BANK` to
override it. The collector records root and servo state and three actions from
the walking policy. Use the same joint order, 50 Hz control, and BAM scene for
collection and evaluation. The contact and actuator history is rebuilt on reset.

Use `--skill-profile nominal` with `--new-cmd-obs`, projected gravity and BAM
for unassisted switching. The `latency` profile also delays servo targets by 3–6
physics steps, joint velocities by one control tick and IMU observations by
0–1 control ticks. Both check the ONNX contract and reject head assistance.
Only `assisted` allows the demonstration flag `--level-run-head` in these
profiles. The chain script checks four walk-to-run timings in both unassisted
profiles and returns nonzero if any trial fails, unless given `--report-only`.
Review the separate gaze, speed and drift measurements before selecting a model.

For the Run-Handoff 750 stop experiment, add `--timed-run-stop` to
`scripts/infer_policy.py` with walking, standing and running policies,
`--new-cmd-obs --skill-profile nominal --auto-recover`. The `latency` profile
also works. Releasing a straight 0.50 m/s run sends zero twist immediately.
The runner brakes on that command until a bounded handoff to the standing
policy. A new forward command can cancel braking. Recovery preempts it.
The switch is opt-in and does not enable head correction. Add the same flag
to `scripts/validate_skill_chain.py` to require this transition in all eight
trials. This experiment is limited to the simulator.

For a separate **closed-loop simulator** trial, use the Run-Stop v5
`model_1250.onnx` export and add `--track-run-line --timed-run-stop` to the
same inference or chain command. Only a straight 0.50 m/s request with all
other command slots zero enables tracking. It ramps from rest over one
second, uses simulated trunk position and heading to adjust the actor's
twist, and blends direct and reflected predictions from the same observation.
The router keeps the requested twist. Releasing or steering cancels tracking
immediately. A reset discards the course. Both timing profiles retain the
normal actor and actuator delays. The separate pose feedback has no simulated
localization error or delay. Score this mode separately from the raw policy.
It does not change the exported network, the default viewer or hardware.

When starting at a walk, `--track-forward-line` can replace
`--track-run-line` in either simulator command. This also requires the
verified Velocity-Sym v1 walker. The controller starts a course on the
first straight 0.35 m/s walk or 0.50 m/s run, keeps it when Shift changes
the gait, and clears it on release, turning, sidestepping, reversal or
recovery. The walker uses equal contributions from the two actor views.
The runner still uses heading-dependent weights. Compare stops from
matched states before the first forward command, since walking now
changes the state at the start of the run.

### Simulation-only motion requests

The offline companion experiments use [TaskGate](src/mjlab_microduck/brain_gate.py)
to check a paired task, observations and a proposed velocity before each 20 ms
control tick. Feed measured support and body motion into its `SkillGate`.
The simulator owns the session, clock, region, calibrated speed limits and
clearance decision. A new connection needs a new session identifier.
This module has no hardware connection and does not replace the body policy.
The [search controller](src/mjlab_microduck/perception/explorer.py) accepts only
`find` (with an observation route) or `explore`. Send the paired frame's original
`captured_ms` and `capture_pose` to `step` after updating the map from that frame.
The target tracker requires a real associated distance before storing a position.
A repeated frame cannot count toward the three observations needed to approach.
Missing range or an ambiguous identity must withhold movement. Three stops
caused by lost range in a three-second window close the request as incomplete.
Observation stops reserve the initial heading uncertainty and require three
fresh views while stationary inside the designated zone. Apply `NearField`
and the full-body region check to the final command, including launch pulses.
For static-room exploration, use `NearField(exploration=True)` on both the
candidate and its paired reference. It keeps obstacle returns for 15 seconds
in continuous odometry coordinates across turns. Create it per request.
Find requests keep the 3-second default. Old points can only stop movement.
The separate simulator benchmarks use a body-frame velocity sensor for odometry.
They do not establish hardware performance or authorize automatic following.

Run the corresponding checks in the pinned Colab CPU environment.

```bash
python -m pytest -q tests/test_brain_gate.py tests/test_navigation_map.py tests/test_stage3_perception.py
```

### Backlash variants

Every main task has a **Backlash** twin that trains on a model with ±1° of gear
play (2° total) in series with each of the 14 servo joints: insert `-Backlash`
before `MicroDuck` in the task id, e.g. `Mjlab-Velocity-Flat-Backlash-MicroDuck`.

The backlash is modeled properly for sim2real: each servo gets an unactuated
`passive_<joint>_backlash` hinge, and because the real encoder sits on the
output side of the play, both the firmware PD emulation
(`BacklashEncoderBamActuator`) and the `joint_pos`/`joint_vel` observations
read *through* the backlash (`qpos[servo] + qpos[backlash]`). Observation and
action dims are unchanged, so ONNX export and the runtime need no changes.
See `src/mjlab_microduck/tasks/backlash.py`.

## Actuator model

All tasks use the [BAM](https://github.com/Rhoban/bam) M6 actuator model for
the Dynamixel XL330 (voltage control law, back-EMF, Coulomb/Stribeck/load-dependent
friction), with per-env domain randomization on battery voltage, voltage sag
under load, command delay, and friction magnitude
(`FrictionDRBamActuator` in `src/mjlab_microduck/actuator/`).

At this scale — tiny servos driving a ~800 g biped — actuator fidelity is most
of the sim2real gap, which is why the actuator is modeled down to its voltage
control law instead of an ideal PD.

## Robot models

MJCF models live in `src/mjlab_microduck/robot/microduck/` and are exported
from Onshape with [onshape-to-robot](https://github.com/Rhoban/onshape-to-robot),
one `config_mjcf_*.json` per model:

| XML | Used by |
|---|---|
| `robot_walk.xml` | Velocity (stripped trunk/head contacts — falling is cheap) |
| `robot_groundcontact.xml` | VelStand, StandUp, SitStand, GroundPick, BallKick, Roulade (curated collision set for the parts that touch the floor — body can physically lie on the ground; formerly `robot_allcollisions.xml`) |
| `robot_groundcontact_rollers.xml` | Roller tasks (passive wheels) |
| `robot_allcollisions.xml` | True full-collision model — every part has a collision geom. No task uses it yet |
| `robot_*_backlash.xml` | Backlash task variants (generated by `add_backlash.py`) |

`scene*.xml` files wrap the robots with a floor + keyframes (STAND/SIT/FOLD)
for quick viewing and for `infer_policy.py`.

<!-- IMAGE — side-by-side render: walk model vs rollers model (or a collision-geom
     visualization). One image here makes the model-variant story instant. -->

## Project structure

```
src/mjlab_microduck/
├── robot/
│   ├── microduck/                    # MJCF exports, export configs, scenes, add_backlash.py
│   └── microduck_constants.py        # robot cfgs, HOME frame, BAM actuator cfg
├── actuator/friction_dr_bam.py       # BAM + friction DR + backlash encoder feedback
├── tasks/
│   ├── __init__.py                   # task registration (base + backlash variants)
│   ├── mdp.py                        # rewards, events, observations, custom classes
│   ├── backlash.py                   # make_backlash_variant() env-cfg wrapper
│   └── microduck_*_env_cfg.py        # one cfg module per task family
├── train_cli.py                      # `train` script (identical to mjlab's)
├── train_hook.py                     # intercepts `train ... --hf-jobs`
└── hf_jobs.py                        # Hugging Face Jobs submission
```

Conventions worth knowing:

- The observation layout is shared across every policy (61-dim actor obs:
  48 proprioception + commands `[twist(3), head_pose(4), body_pose(6)]`), which
  is what makes runtime policy hot-swapping possible. Envs that don't use a
  command slot zero-pad it rather than dropping it.
- Unactuated joints are all named `passive_*` (roller wheels, backlash
  hinges); actuators, joint observations and pose rewards select servo joints
  with `^(?!passive_).*`.
- Domain-randomization toggles are `ENABLE_*` booleans at the top of each
  env cfg file.
- Joint layout (14 servos): 0–4 left leg (hip_yaw, hip_roll, hip_pitch, knee,
  ankle), 5–8 neck/head (neck_pitch, head_pitch, head_yaw, head_roll),
  9–13 right leg.
- The exporter bakes the observation normalizer into the ONNX graph — always
  deploy ONNX produced by `scripts/export.py`, never a hand-converted
  checkpoint, or the policy sees unnormalized observations at runtime.

[AGENTS.md](AGENTS.md) documents the env-building workflow and the reward-design
rules learned across the project (also aimed at AI coding agents working in
this repo).

## Publishing a policy

`uv run publish` puts a policy on the Hugging Face Hub in the shape the robot's
daemon loads: one `policy.onnx` with the observation normalizer baked in, a
`manifest.json` following schema 2 of the
[microduck policy manifest](https://github.com/pollen-robotics/microduck/blob/main/docs/policy-manifest.md),
and a README saying how to run it. Anyone with a microduck can then install it
with one command, no daemon release needed.

```bash
# From a wandb run — exports through the one safe path, then uploads
uv run publish --task Mjlab-PoliteBow-Flat-MicroDuck \
    --wandb-run-path <entity/project/run_id> --checkpoint 3000 \
    --repo <user>/microduck-polite-bow --kind episodic --duration-s 4.0 \
    --description "Bows from a two-foot stand and comes back up."

# From an ONNX you already exported (validated, not re-exported)
uv run publish --onnx output.onnx --repo <user>/microduck-flamingo \
    --kind perpetual --unwind-s 1.5 --twist-help "[flag, side, 0]"

# A new gait for a slot
uv run publish --onnx output.onnx --repo <user>/microduck-my-walk --kind perpetual --slot walk

# Ship a rollout video too: uploaded as replay.mp4, which the Hub's replay widget plays
uv run scripts/render_policy.py output.onnx --seconds 10 --video media/bow.mp4
uv run publish --onnx output.onnx --repo <user>/microduck-bow --kind episodic --duration-s 4.0 \
    --video media/bow.mp4

# A remix (warm-started / fine-tuned from someone's published policy): name the parent so the
# model card sets `base_model` and the Hub links the two
uv run publish --onnx output.onnx --repo <user>/microduck-deep-bow --kind episodic --duration-s 5.0 \
    --base-model <owner>/microduck-polite-bow

# See what would be uploaded without touching the Hub
uv run publish --onnx output.onnx --repo <user>/microduck-bow --kind episodic --duration-s 4.0 --dry-run
```

Then on a robot:

```bash
sudo robotctl policy add polite-bow <user>/microduck-polite-bow   # episodic: length comes from the manifest
sudo robotctl policy add flamingo <user>/microduck-flamingo --hold 5   # held pose: you pick how long
sudo robotctl policy load walk <user>/microduck-my-walk                # gait: into the walk slot
robotctl robot do polite-bow
```

What `--kind` means, and what each needs:

- **episodic** — runs for `--duration-s` and returns itself to a standing pose
  (kicks, roulade, a bow). Add `--chain` if holding the button should repeat it.
- **perpetual** — runs until told otherwise. Two shapes:
  - a **gait** (a new walk or stand): add `--slot walk` (or `stand`) and
    nothing else; the owner installs it with `robotctl policy load walk <repo>`.
  - a **held pose** (the flamingo): give `--unwind-s`, how long the daemon
    drives the idle twist (`--idle`, zeros by default) before handing back to
    the gait, so the robot is not let go of on one foot. The owner runs it as a
    one-shot with `policy add ... --hold <seconds>`.

Before anything is uploaded, `publish` checks the graph is `[1,61] -> [1,14]`
(a 51-D legacy policy is refused with a message), runs it on plausible inputs
and refuses NaNs or a constant output, fills the `training` block from git and
wandb (task, commit, branch, dirty flag, run, checkpoint), and refuses to
overwrite an existing `.onnx` in the repo without `--force`. Repos are created
private; `--no-private` for public, `--tag v1` to tag the revision.

Only constant-command policies are publishable this way. Phase-driven moves
(the ground pick) and the posture-flag sit↔stand are driven by the daemon
itself and live in the official set, `pollen-robotics/microduck-policies`.

## Tests

```bash
uv run --with pytest pytest tests/
```

CPU-only config-invariant and reward-function regression tests — they lock in
joint-index mappings, reward sign conventions, and NaN guards.

## Related projects

- [microduck](https://github.com/pollen-robotics/microduck) — the Microduck project home, including the onboard runtime that runs the exported policies
- [mjlab](https://github.com/mujocolab/mjlab) — the training framework (MuJoCo Warp + rsl_rl)
- [BAM](https://github.com/Rhoban/bam) — better actuator models, by Rhoban

## License

The code in this repository is licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.

The 3D model files (the `.stl` meshes in `src/mjlab_microduck/robot/microduck/assets/`
and `src/mjlab_microduck/robot/xl330_test_bench/assets/`) are licensed under
[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/).
See [LICENSE-MODELS.md](LICENSE-MODELS.md) for the exact scope and attribution.
