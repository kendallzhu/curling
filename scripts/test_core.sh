#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

exec venv/bin/python -m pytest -o addopts= -q \
  tests/test_bot.py \
  tests/test_curling_nn.py \
  tests/test_data_generation.py \
  tests/test_dataset.py \
  tests/test_demo_replay.py \
  tests/test_evaluation.py \
  tests/test_nn.py \
  tests/test_perturb_throws.py \
  tests/test_physics.py \
  tests/test_physics_grid.py \
  tests/test_physics_time_step.py \
  tests/test_policy.py \
  tests/test_possible_throws.py \
  tests/test_scoring.py \
  tests/test_self_play_evaluation.py \
  tests/test_self_play_policy.py \
  tests/test_self_play_training.py \
  tests/test_sequential_training.py \
  tests/test_stats.py \
  tests/test_user_interface.py
