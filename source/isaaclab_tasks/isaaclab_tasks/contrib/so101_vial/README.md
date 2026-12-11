# SO-101 vial placement

Ported from [IsaacLabTutorial](https://github.com/isaac-sim/IsaacLabTutorial),
commit `9b1202e0da238cf482cc4f44523cb6b684c336bf` (main).
The upstream BSD license is preserved in `LICENSE`.

| Gym ID | Runtime | Policy input |
| --- | --- | --- |
| `IsaacTutorial-Place-Vial-SO101` | Manager-based | State teacher |
| `IsaacTutorial-Place-Vial-SO101-Camera` | Manager-based | Wrist camera student |
| `IsaacTutorial-Place-Vial-SO101-MDP2` | MDP2 | State teacher |

The MDP2 port reuses the scene, dataset reset implementation, task geometry,
state-policy observation layout (60 actor / 63 critic values), relative joint
actions, and reward settings. It exposes `grasp`, `lift`, `insert`, and `place`
milestones. Placement requires ten consecutive seated, upright, released,
low-velocity control steps, as in the manager task. The earlier milestones are
tracked observations rather than additional success requirements.

Dataset sampling and startup physics randomization are host hooks marked
`capturable=False`; this first port does not claim a single fully captured CUDA
graph. The MDP2 task currently covers the nominal state task, not the camera
student or the `sim2real` randomization preset. Manager-based camera registration
is retained from upstream but requires separate rendering verification.

## Reset dataset

Keep the reset dataset outside the checkout. The default location is
`~/.cache/isaaclab/so101_vial/reset_poses.pt`; override it with
`ISAACLAB_VIAL_RESET_DATASET`. Obtain it from the upstream commit's
`src/isaaclab_tutorial/assets/reset_poses.pt` (Git LFS). Do not commit reset
datasets or trained policy checkpoints in this repository.

## Training and playback

Use the native environment matching this Lab checkout. From the Arena root,
replace `<python>` with that environment's Python interpreter:

```bash
# First validate the manager-based task, then train its state teacher.
<python> submodules/IsaacLab/scripts/reinforcement_learning/train.py \
  --rl_library rsl_rl --task IsaacTutorial-Place-Vial-SO101 \
  --num_envs 1024 --max_iterations 800 --visualizer none

<python> submodules/IsaacLab/scripts/reinforcement_learning/play.py \
  --rl_library rsl_rl --task IsaacTutorial-Place-Vial-SO101 \
  --num_envs 32 --checkpoint /absolute/path/model.pt \
  --visualizer none --evaluate

# Use the MDP2 task ID for the same training/playback entrypoints.
<python> submodules/IsaacLab/scripts/reinforcement_learning/train.py \
  --rl_library rsl_rl --task IsaacTutorial-Place-Vial-SO101-MDP2 \
  --num_envs 1024 --max_iterations 800 --visualizer none

<python> submodules/IsaacLab/scripts/reinforcement_learning/play.py \
  --rl_library rsl_rl --task IsaacTutorial-Place-Vial-SO101-MDP2 \
  --num_envs 32 --checkpoint /absolute/path/model.pt \
  --visualizer none --evaluate
```

Playback uses home-phase reset rows and nominal mass/material settings; training
samples the upstream phase-balanced curriculum. A checkpoint comparison must
use matching scene, joint order, preprocessing, observation dimensions, and
action semantics. Do not enable Warp-wide deterministic physics: upstream
reports a collision-buffer failure with that setting in this scene.

## Arena episode recording

The companion Arena `scripts/evaluate_lab_mdp2.py` loads the registered Lab config
and optional RSL-RL checkpoint directly. It does not build an Arena environment
or require an evaluation profile:

```bash
<python> isaaclab_arena/scripts/evaluate_lab_mdp2.py \
  --task IsaacTutorial-Place-Vial-SO101-MDP2 \
  --checkpoint /absolute/path/model.pt --num_envs 4 --episodes 8 \
  --output_dir artifacts/so101_vial/mdp2_eval
```

It sets the global episode budget before construction and exports native
completion steps and outcomes into `episode_results.jsonl`, `summary.json`, and
an Arena HTML report (`index.html`). For a diagnostic evaluation with the
training curriculum and randomization, add `--train_env_cfg` to either playback
entrypoint. Such results measure partial-stage starts, not full episodes from home.
This is a focused native-Lab evaluation entrypoint, not yet an environment type
wired into Arena's existing Experiment Runner.

## Verification status

Validated on an RTX 3090 using Lab commit
`56d104355c91b8fecafde5f060761e7f30a0121b` and its pinned native dependencies
(Newton/MuJoCo Warp). The isolated Arena runtime was synchronized with
`UV_PROJECT_ENVIRONMENT=.venv-vial uv sync --extra dev`.

* Both task configurations import, construct, and step with the pinned runtime.
* MDP2 trains from scratch (32 environments, two iterations), loads the original
  task's checkpoint 200, and continues training (256 environments, 20 iterations).
* Both Lab's standard `play.py --evaluate` and the companion Arena evaluator
  load the original checkpoint into the native MDP2 task without weight conversion.
* Matched-state checks over 17 snapshots (zero and nonzero actions) give identical
  joint positions, targets, and vial poses. Actor observations differ by at most
  `7.45e-9`; critic observations match exactly. This is a short interface test,
  not a claim of trajectory equivalence for every reset and policy.
* A controlled physical-state fixture records grasp, insertion, placement, and
  success for one world while retaining an incomplete placement and independent
  failure in another world. This validates native timestamps and record isolation;
  a second fixture verifies that automatic reset clears placement success in the
  restarted world's next episode. Injected states are not counted as policy successes.
* An exact-budget smoke run records three episodes across two worlds. Two CPU
  exporter contract tests pass, including record deduplication and Arena report loading.

The original task completed 800 PPO iterations with 1,024 environments in
1,781.56 seconds (29m 42s). The final checkpoint, `model_799.pt`, was evaluated
with seed 42 and 32 parallel worlds in each environment:

| Reset configuration | Original manager task | MDP2, same original checkpoint |
| --- | --- | --- |
| Playback: full task from home | 29/32 (90.6%) | 31/32 (96.9%) |
| Diagnostic: training curriculum | 31/32 (96.9%) | 31/32 (96.9%) |

The small home-start difference does not establish an MDP2 performance gain:
these are single 32-episode batches, not a multi-seed equivalence benchmark.
The MDP2 home-start records contain 32 grasps and 31 completed lifts,
insertions, and placements. Successful native progress exports and the Arena
HTML report were verified. MDP2 training was validated with the scratch and
continuation runs above; the evaluated final policy was trained in the original
manager task, not independently retrained to convergence in MDP2.

Earlier checkpoint 200 scored 0/16 from home in both versions; checkpoint 400
scored 0/32. At checkpoint 300, diagnostic curriculum resets scored 19/32 in the
original task and 20/32 in MDP2. These intermediate curriculum results must not
be confused with full-task performance.

Local logs, report pages, short interface/physics validation scripts, and
`validation_summary.json` are saved under
`artifacts/vial_mdp2_validation_20261209/` in the Arena checkout. The policy
checkpoint is under
`logs/rsl_rl/so101_vial_state/2026-12-09_02-04-51/model_799.pt`.
These local artifacts are not source files to commit.

Slack search found the original solved state/vision-policy announcement:
[Isaac Lab internal thread](https://nvidia.enterprise.slack.com/archives/C0AV4B102HG/p1787601445963169),
and [the subsequent convergence report](https://nvidia.enterprise.slack.com/archives/C0AV4B102HG/p1788812228234479).
Neither thread exposed a downloadable state-teacher checkpoint. GR00T workshop
checkpoints found by broader searches are different models and are not substituted
for this task's RSL-RL policy.
