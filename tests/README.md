# Test suites

Run `scripts/test_core.sh` for routine changes. It covers the full training
pipeline, both model-evaluation paths, scoring/statistics, and the demo-facing
replay, heatmap, UI, and frame-stepped physics paths. It includes slow tests in
those core files.

Run `scripts/test_all.sh` when changing peripheral features, before a broad
release, or when you want every test, including tests marked `slow`.

## Core suite

| Test file | Why it is in the routine suite |
| --- | --- |
| `test_bot.py` | Grid/random throw construction, robust selection, and value-policy scoring. |
| `test_curling_nn.py` | Value-network input features and checkpoint compatibility. |
| `test_data_generation.py` | Training-state generation and score targets. |
| `test_dataset.py` | Training-data and shard persistence used by runs and resume. |
| `test_demo_replay.py` | Demo workers, board interaction, and replay controls. |
| `test_evaluation.py` | Evaluation-state persistence and policy comparison. |
| `test_nn.py` | Batched gradients, regularization, and backpropagation. |
| `test_perturb_throws.py` | Release-noise outcomes used in training and robust search. |
| `test_physics.py` | Collision, stop, boundary, and removal behavior. |
| `test_physics_grid.py` | Collision-aware grid search parity and candidate coverage. |
| `test_physics_time_step.py` | Demo frame-stepped simulation agrees with unlimited stepping. |
| `test_policy.py` | Model-policy feature flags and team-perspective scoring. |
| `test_possible_throws.py` | Throw heatmap, trajectory projection, input handling, and rendering. |
| `test_scoring.py` | Actual curling score and net-score labels. |
| `test_self_play_evaluation.py` | Paired game evaluation and saved evaluation replays. |
| `test_self_play_policy.py` | Greedy and safe-greedy selection used in rollouts. |
| `test_self_play_training.py` | Rollouts, targets, replay, checkpoints, resume, and training config. |
| `test_sequential_training.py` | Sequential data generation, training, evaluation hooks, and checkpoints. |
| `test_stats.py` | Calibration and score-prediction statistics used in evaluation. |
| `test_user_interface.py` | Pygame controls, rendering state, and user interactions. |

## Extended and peripheral suite

This file contains exploratory geometry summaries rather than training,
evaluation, or demo behavior. It remains in the full suite and should be run
when that analysis changes.

| Test file | Coverage |
| --- | --- |
| `test_throw_geometry_statistics.py` | Exploratory throw-geometry summary calculations. |

## Deactivated legacy backend tests

These files remain available as historical checks but are skipped by pytest:

| Test file | Why it is inactive |
| --- | --- |
| `test_physics_compaction.py` | Tests active-row compaction in the deprecated non-fused backend. |
| `test_physics_numba_fused.py` | Compares the fused backend bit-for-bit against the deprecated backend. |

## Deactivated plotting test

| Test | Why it is inactive |
| --- | --- |
| `test_stats_plot_should_include_calibration_and_loss_panels` | Plot rendering smoke test; deactivated to avoid spending routine test time on plotting. |
| `test_stats_plot_should_include_diagnostic_snapshots` | Diagnostic plot rendering test; deactivated to avoid its plotting cost. |
