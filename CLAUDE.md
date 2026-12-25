# Curling Simulator

Vectorized curling simulation with Numba physics, actual scoring, grid-search and value-network throw selection, a small neural-network training stack, and a Pygame demo.

## Project guidance

- Preserve unrelated user changes.
- Keep the vectorized batch layout: `SheetStates` arrays are shaped `(num_sims, num_stones)`.
- Run `scripts/test_core.sh` after code changes. Use `scripts/test_all.sh` for the complete suite.
- Scratch experiments and old reference notebooks belong under `scratch/`.

## Architecture and files

### State, physics, and scoring

- `state.py` – Vectorized data structures: `SheetStates`, `SheetState`, `StoneState`, `Throws`, `Throw`, and `Velocities`. Core operations include `empty_board`, `tile_sheet_states`, `take_sheet_states`, `add_new_stone(s)`, `add_stones_from_throws`, and `concat`.
- `constants.py` – Sheet geometry, physical constants, throw bounds, turn options, and default paths under `weights/` and `datasets/`.
- `physics.py` – Backend facade. Stopping and ordinary next-event calls use `physics_numba_fused` (float64). Collision-event capture still uses `deprecated.physics_numba` because the trajectory views need event indices. The pure-NumPy reference backend is `scratch.physics_numpy` and is exposed as `run_until_stopping_np` and `run_to_next_collision_or_stop_np`.
- `physics_numba_fused.py` – Production fused Numba collision and motion simulation.
- `physics_grid.py` – Collision-aware fixed-sheet throw-grid evaluation used by production training and evaluation searches.
- `deprecated/physics_numba.py` and `deprecated/physics_numba_optimized.py` – Retired non-fused backends. The first remains imported only for collision-event capture; use the fused facade for standard physics.
- `scratch/physics_numpy.py` – Slower readable reference implementation; not part of the main runtime path.
- `scoring.py` – Actual curling scoring: `get_score` and `get_net_score_for_team`.

### Bot and throw search

- `bot.py` – Throw generation and policies.
  - `ThrowsGridSearcher` generates candidate throws in candidate-major/state-minor order.
  - Exact grid candidates use `physics_grid`; random and perturbed releases use the ordinary simulator.
  - `RandomThrows` generates random candidates.
  - `score_throws_by_net_score` runs physics and scores candidates.
  - `get_throw_grid_search` chooses a throw by weighted release-perturbation robustness.
  - `ArgmaxThrowPolicy` supports actual-score and value-network scoring.
  - `get_throw_v_argmax` loads saved weights when a network is not supplied.
- `data_generation.py` – Dataset and batched throw-selection helpers.
  - `random_sheet_states` creates random boards.
  - `sample_throws_by_score_for_sheets` samples throws by score.
  - `best_throws_for_sheets` selects robust throws using the weighted release perturbations. It returns only `Throws`, in the same order as the input states.
  - `score_throws_by_actual_score` applies throws, runs physics, and returns actual net scores.
  - `combine_throw_datasets` concatenates `(Throws, SheetStates)` datasets.

### Neural network and data

- `nn.py` – Small batched neural-network implementation (`NN`, `LinearBatched`, `Max0`, loss functions, and `softmax`).
- `curling_nn.py` – Value-network model and feature construction.
  - `ValueInputFeatures` encodes variable-length boards in the fixed-width self-play format.
  - `ValueNetwork` predicts a categorical net-score distribution and provides `expected_score`.
  - `load_v_weights` and `write_v_weights` handle model weights plus the feature normalizer.
- `dataset.py` – `Normalizer`, `TrainingData`, batching, partitioning, the spiral example dataset, and shard IO (`write_training_data_shard` / `load_training_data_dir`).
- `training.ipynb` – Legacy notebook; its Q workflow and pre-self-play value features are no longer supported.
- `sequential_training.py` – Reusable sequential score-model training, evaluation, and checkpoint IO.
- `self_play_training.py` – Reusable self-play rollout and training code, driven with the initial sequential stage by `self_play_training.ipynb`.
- `self_play_evaluation.ipynb` – Plots committed self-play training metrics and runs a paired comparison of selected checkpoints against greedy play; summaries go under each run's `stats/` directory and replay data goes to `stats/self_play_evaluation_games.npz`.
- `self_play_evaluation_viewer.py` – Replays games from the paired self-play evaluation archive.
- `game_search.py` – Plays configurable model-vs-s-greedy/checkpoint games, uses actual-score greedy for the hammer's final throw as in training, ranks games by summed score-distribution NLL at model turns, and saves a full-forecast CSV plus a top-N replay archive. Open an archive in the full demo with `python demo.py --replay stats/game_search_replays.npz`.
- `weights/` – Saved model checkpoints. New sequential-training and self-play checkpoints live in `weights/<category>/<run>/checkpoints/`, with run records in `stats/`; each category has a `schema.json` describing every NPZ array. Archived legacy weights are kept under `weights/old/`.
- `datasets/` – Checked-in value-network shards. Loading concatenates `raw_inputs` and refits the normalizer.
- `scratch/nn_scratch_old.ipynb` – Older neural-network scratch notebook.

### Demo and UI

- `demo.py` – Preferred Pygame entry point. It runs the UI, physics, actual-score bot, and value-network suggestions for the second-to-last throw. Its value model is set in `demo.py`; `constants.value_network_weights_path` is a legacy default used by bot helpers when no model is supplied.
- `user_interface.py` – Rendering, sliders, throw input, presets, and suggested-throw controls.
- `presets.py` – Fixed demo boards: `demo_collisions_sheet_states` and `guard_sheet_states`.
- `curling.py` – Older interactive entry point; use `demo.py` for the current demo.

### Tests and benchmarking

- `scripts/test_core.sh` – Routine training, evaluation, physics, statistics, and demo regression suite, including slow tests in those areas.
- `scripts/test_all.sh` – Complete pytest suite, including exploratory throw-geometry analysis.
- `tests/README.md` – Rationale and full list of core, extended, and deactivated legacy test files.
- `benchmark.py` – Compares `scratch.physics_numpy` with the deprecated non-fused backend on large batches; it is a script, not a unit test.

## Important conventions

### Batch and throw ordering

Searchers return throws and tiled states in candidate-major/state-minor order. For `n_candidates` and `num_sims`, reshape scores as `(n_candidates, num_sims)`. The selected throw index for simulation `i` is `candidate_index * num_sims + i`.

### Robustness

Robustness ranks the top 5% of exact-score candidates using the release-outcome distribution in `bot.DEFAULT_THROW_PERTURBATIONS`, the single switch for throw noise: parallel `angle_offsets_deg`, `speed_offsets` and `probabilities` tuples (currently exact 30%, angle ±0.2 degrees 15% each, angle ±0.4 degrees 5% each, speed ±0.02 10% each, speed ±0.04 5% each). Exactly one outcome must be the unperturbed (0, 0) release. Speeds are not clamped to the release range.

### Generated JSON files

When writing JSON artifacts, append a final newline (for example, `json.dumps(payload, indent=2) + "\n"`). The `end-of-file-fixer` pre-commit hook requires it; notebook and script writers should follow this convention so generated files such as `stats/greedy_comparison.json` do not need a manual cleanup before commit.

## Common commands

```bash
# Activate the project environment if needed
source venv/bin/activate

# Routine core tests
scripts/test_core.sh

# Complete suite, including tests marked slow
scripts/test_all.sh

# Run the current demo
python demo.py

# Compare physics implementations
python benchmark.py
```

Legacy Q-network APIs and the pre-self-play value feature format are unsupported.
