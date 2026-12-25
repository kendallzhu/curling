"""Rerun the 2.81m-simulation benchmark with production fused physics at 96k."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

os.environ.setdefault("MPLCONFIGDIR", "/tmp/curling-matplotlib")

import matplotlib.pyplot as plt
import numpy as np

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

import physics
import physics_grid
import physics_numba_fused
import self_play_training
import state


DEFAULT_OUTPUT = (
    repo_root
    / "reports/worklogs/assets/physics_fused_2p81m_prod_96k_rerun_2026-12-24.json"
)
PREVIOUS_RUN = (
    repo_root / "reports/worklogs/assets/physics_fused_2p81m_rerun_2026-12-24.json"
)
INITIAL_MODEL = (
    repo_root
    / "weights/self_play/2026-12-22_selfplay_final_throw_distribution_v3/checkpoints/m_20.npz"
)
MAX_BATCH_ROWS = 96_000
PARITY_BATCH_ROWS = 32_768


def _assert_state_batch_close(actual, expected, *, tolerance=1e-5):
    if not np.array_equal(actual.first_team, expected.first_team):
        raise AssertionError("physics parity changed first-team state")
    if not np.array_equal(
        actual.rotation_directions, expected.rotation_directions
    ):
        raise AssertionError("physics parity changed stone rotation directions")
    actual_active = actual.x != physics_grid.NOT_IN_PLAY_X
    expected_active = expected.x != physics_grid.NOT_IN_PLAY_X
    if not np.array_equal(actual_active, expected_active):
        raise AssertionError("physics parity changed off-sheet status")
    max_position_error = 0.0
    max_heading_error = 0.0
    max_speed_error = 0.0
    if np.any(expected_active):
        max_position_error = max(
            float(np.max(np.abs(actual.x[expected_active] - expected.x[expected_active]))),
            float(np.max(np.abs(actual.y[expected_active] - expected.y[expected_active]))),
        )
        max_heading_error = float(
            np.max(
                np.abs(
                    actual.velocities.theta[expected_active]
                    - expected.velocities.theta[expected_active]
                )
            )
        )
        max_speed_error = float(
            np.max(
                np.abs(
                    actual.velocities.v[expected_active]
                    - expected.velocities.v[expected_active]
                )
            )
        )
    if max_position_error > tolerance:
        raise AssertionError(
            f"physics parity position error {max_position_error:.6g} m "
            f"exceeds {tolerance:g} m"
        )
    if max_heading_error > tolerance or max_speed_error > tolerance:
        raise AssertionError(
            "physics parity heading/speed error exceeds "
            f"{tolerance:g}: {max_heading_error:.6g} rad, "
            f"{max_speed_error:.6g} m/s"
        )
    return max_position_error, max_heading_error, max_speed_error


def _config():
    return self_play_training.SelfPlayConfig(
        start_turn=0,
        max_stones=10,
        num_stones_per_side=5,
        num_states=1000,
        num_iterations=1,
        grid_size=(10, 10),
        halflife=5.0,
        hidden_layer_size=20,
        batch_size=100,
        training_iterations=10,
        learning_rate=0.5,
        robust_top_fraction=0.05,
        exploration_temperature=0.1,
        model_vs_greedy_game_fraction=0.3,
        model_vs_plain_greedy_game_fraction=0.1,
    )


def _full_grid_96k(sheet_states, grid_throws, *, return_cache=False, **_kwargs):
    num_states = sheet_states.x.shape[0]
    repeated_throws = physics_grid.repeat_grid_throws(grid_throws, num_states)
    tiled_states = state.tile_sheet_states(
        sheet_states, grid_throws.angle_deg.size
    )
    thrown_states = state.add_stones_from_throws(tiled_states, repeated_throws)
    results = []
    for start in range(0, thrown_states.x.shape[0], MAX_BATCH_ROWS):
        indices = np.arange(
            start, min(start + MAX_BATCH_ROWS, thrown_states.x.shape[0])
        )
        results.append(
            physics.run_until_stopping(
                sheet_states=state.take_sheet_states(thrown_states, indices)
            )
        )
    result = state.concat(results)
    return (result, None) if return_cache else result


def run(
    output: Path = DEFAULT_OUTPUT,
    *,
    collision_aware: bool = True,
    speed_reuse: bool = True,
    validate_all: bool = False,
):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite benchmark output: {output}")
    if not INITIAL_MODEL.is_file():
        raise FileNotFoundError(INITIAL_MODEL)

    config = _config()
    original_backend = physics.run_until_stopping
    original_grid_backend = physics_grid.run_grid_until_stopping
    original_perturbed_grid_backend = (
        physics_grid.run_perturbed_grid_until_stopping
    )
    original_stats_backend = (
        physics_numba_fused.run_until_stopping_with_collision_stats
    )
    original_collision_mask = physics_grid._collision_mask
    original_perturbed_bounds_kernel = (
        physics_grid._perturbed_collision_mask_kernel
    )
    original_perturbed_scaling_kernel = (
        physics_grid._apply_cached_perturbation_scaling_kernel
    )
    original_requires_normalization = physics_grid._requires_normalization
    original_requests = self_play_training._run_physics_requests
    original_prepare_robust = self_play_training.prepare_robust_throw_selection
    original_final_outcome_request = self_play_training._final_outcome_request
    original_perturb_throws = self_play_training.perturb_throws
    original_random_mask = self_play_training._random_mask
    original_batch_cap = self_play_training._SELF_PLAY_PHYSICS_BATCH_ROWS
    calls = 0
    simulations = 0
    stats_calls = 0
    max_speed_rows = 0
    analytic_rows = 0
    one_collision_analytic_rows = 0
    zero_collision_analytic_rows = 0
    grid_candidate_rows = 0
    grid_normalization_fallback_rows = 0
    collision_bound_miss_rows = 0
    max_batch_rows = 0
    grid_cache_bytes_peak = 0
    physics_seconds = 0.0
    grid_physics_seconds = 0.0
    non_grid_physics_seconds = 0.0
    grid_evaluation_seconds = 0.0
    perturbed_grid_evaluation_seconds = 0.0
    perturbed_grid_physics_seconds = 0.0
    benchmark_diagnostic_seconds = 0.0
    parity_validation_seconds = 0.0
    perturbed_grid_rows = 0
    sampled_rollout_perturbation_rows = 0
    final_score_outcome_rows = 0
    random_throw_rows = 0
    perturbed_grid_bound_miss_rows = 0
    perturbed_grid_cache_handled_rows = 0
    perturbed_grid_normal_simulation_rows = 0
    perturbed_grid_empty_endpoint_rows = 0
    perturbed_zero_collision_rows = 0
    perturbed_one_collision_analytic_rows = 0
    perturbed_bounds_kernel_seconds = 0.0
    perturbed_scaling_kernel_seconds = 0.0
    inside_grid_physics = False
    inside_perturbed_grid_physics = False
    current_grid_throw_count = 0
    parity_checked_rows = 0
    parity_max_position_error_m = 0.0
    parity_max_heading_error_rad = 0.0
    parity_max_speed_error_mps = 0.0
    perturbed_full_parity_checked_rows = 0
    grid_parity_checked_rows = 0
    grid_parity_max_position_error_m = 0.0
    grid_parity_max_heading_error_rad = 0.0
    grid_parity_max_speed_error_mps = 0.0

    def capped_requests(requests, *, max_batch_rows=MAX_BATCH_ROWS):
        return original_requests(requests, max_batch_rows=MAX_BATCH_ROWS)

    def counted_prepare_robust(*args, **kwargs):
        nonlocal perturbed_grid_rows
        prepared = original_prepare_robust(*args, **kwargs)
        perturbed_grid_rows += prepared.noisy_throws.angle_deg.size
        return prepared

    def counted_final_outcome_request(*args, **kwargs):
        nonlocal final_score_outcome_rows
        request = original_final_outcome_request(*args, **kwargs)
        final_score_outcome_rows += request[1].angle_deg.size
        return request

    def counted_perturb_throws(*args, **kwargs):
        nonlocal sampled_rollout_perturbation_rows
        throws = original_perturb_throws(*args, **kwargs)
        sampled_rollout_perturbation_rows += throws.angle_deg.size
        return throws

    def counted_random_mask(*args, **kwargs):
        nonlocal random_throw_rows
        mask = original_random_mask(*args, **kwargs)
        random_throw_rows += int(np.count_nonzero(mask))
        return mask

    def timed_backend(*, sheet_states, max_frame_time=float("inf")):
        nonlocal calls, simulations, max_batch_rows, physics_seconds
        nonlocal grid_physics_seconds, non_grid_physics_seconds
        nonlocal perturbed_grid_physics_seconds
        started = perf_counter()
        result = physics_numba_fused.run_until_stopping(
            sheet_states=sheet_states, max_frame_time=max_frame_time
        )
        elapsed = perf_counter() - started
        physics_seconds += elapsed
        if inside_grid_physics:
            grid_physics_seconds += elapsed
        elif inside_perturbed_grid_physics:
            perturbed_grid_physics_seconds += elapsed
        else:
            non_grid_physics_seconds += elapsed
        calls += 1
        simulations += sheet_states.x.shape[0]
        max_batch_rows = max(max_batch_rows, sheet_states.x.shape[0])
        return result

    def timed_stats_backend(*, sheet_states, max_frame_time=float("inf")):
        nonlocal calls, simulations, stats_calls, max_speed_rows
        nonlocal max_batch_rows, physics_seconds, grid_physics_seconds
        started = perf_counter()
        result, stats = original_stats_backend(
            sheet_states=sheet_states, max_frame_time=max_frame_time
        )
        elapsed = perf_counter() - started
        physics_seconds += elapsed
        grid_physics_seconds += elapsed
        calls += 1
        simulations += sheet_states.x.shape[0]
        stats_calls += 1
        max_speed_rows += sheet_states.x.shape[0]
        max_batch_rows = max(max_batch_rows, sheet_states.x.shape[0])
        return result, stats

    original_analytic_kernel = (
        physics_grid._apply_one_collision_speed_scaling_kernel
    )

    def counted_analytic_kernel(*args):
        nonlocal analytic_rows, one_collision_analytic_rows
        nonlocal zero_collision_analytic_rows
        original_analytic_kernel(*args)
        handled = args[-1]
        analytic_rows += int(np.count_nonzero(handled))
        throw_indices, state_indices = np.nonzero(handled)
        if not throw_indices.size:
            return
        groups = args[3][throw_indices]
        collision_counts = args[6][groups, state_indices, 0]
        slower_than_max = args[2][throw_indices] < args[4][groups]
        one_collision_analytic_rows += int(
            np.count_nonzero(slower_than_max & (collision_counts == 1.0))
        )
        zero_collision_analytic_rows += int(
            np.count_nonzero(slower_than_max & (collision_counts == 0.0))
        )

    def counted_collision_mask(sheet_states, grid_throws, **kwargs):
        nonlocal collision_bound_miss_rows
        mask = original_collision_mask(sheet_states, grid_throws, **kwargs)
        collision_bound_miss_rows += int(mask.size - np.count_nonzero(mask))
        return mask

    def counted_requires_normalization(sheet_states):
        nonlocal grid_normalization_fallback_rows
        needs_normalization = original_requires_normalization(sheet_states)
        if needs_normalization:
            grid_normalization_fallback_rows += (
                sheet_states.x.shape[0] * current_grid_throw_count
            )
        return needs_normalization

    def counted_grid_backend(sheet_states, grid_throws, **kwargs):
        nonlocal grid_candidate_rows, inside_grid_physics
        nonlocal current_grid_throw_count, grid_evaluation_seconds
        nonlocal grid_cache_bytes_peak
        nonlocal parity_validation_seconds
        nonlocal grid_parity_checked_rows, grid_parity_max_position_error_m
        nonlocal grid_parity_max_heading_error_rad, grid_parity_max_speed_error_mps
        rows = sheet_states.x.shape[0] * grid_throws.angle_deg.size
        grid_candidate_rows += rows
        was_inside_grid = inside_grid_physics
        previous_throw_count = current_grid_throw_count
        inside_grid_physics = True
        current_grid_throw_count = grid_throws.angle_deg.size
        started = perf_counter()
        validation_elapsed = 0.0
        try:
            result = original_grid_backend(sheet_states, grid_throws, **kwargs)
            if isinstance(result, tuple) and result[1] is not None:
                grid_cache_bytes_peak = max(
                    grid_cache_bytes_peak, result[1].nbytes
                )
            if validate_all:
                validation_started = perf_counter()
                optimized = result[0] if isinstance(result, tuple) else result
                num_states = sheet_states.x.shape[0]
                num_rows = num_states * grid_throws.angle_deg.size
                for start in range(0, num_rows, PARITY_BATCH_ROWS):
                    rows = np.arange(
                        start, min(start + PARITY_BATCH_ROWS, num_rows),
                        dtype=np.int64,
                    )
                    throw_indices = rows // num_states
                    state_indices = rows % num_states
                    batch_throws = state.Throws(
                        angle_deg=grid_throws.angle_deg[throw_indices],
                        speed=grid_throws.speed[throw_indices],
                        turn=grid_throws.turn[throw_indices],
                        team=grid_throws.team[throw_indices],
                    )
                    reference = original_backend(
                        sheet_states=state.add_stones_from_throws(
                            state.take_sheet_states(sheet_states, state_indices),
                            batch_throws,
                        )
                    )
                    position_error, heading_error, speed_error = (
                        _assert_state_batch_close(
                            state.take_sheet_states(optimized, rows), reference
                        )
                    )
                    grid_parity_max_position_error_m = max(
                        grid_parity_max_position_error_m, position_error
                    )
                    grid_parity_max_heading_error_rad = max(
                        grid_parity_max_heading_error_rad, heading_error
                    )
                    grid_parity_max_speed_error_mps = max(
                        grid_parity_max_speed_error_mps, speed_error
                    )
                    grid_parity_checked_rows += rows.size
                validation_elapsed = perf_counter() - validation_started
                parity_validation_seconds += validation_elapsed
            return result
        finally:
            grid_evaluation_seconds += perf_counter() - started - validation_elapsed
            inside_grid_physics = was_inside_grid
            current_grid_throw_count = previous_throw_count

    def counted_perturbed_grid_backend(*args, **kwargs):
        nonlocal inside_perturbed_grid_physics
        nonlocal perturbed_grid_evaluation_seconds
        nonlocal benchmark_diagnostic_seconds, parity_validation_seconds
        nonlocal parity_checked_rows, parity_max_position_error_m
        nonlocal parity_max_heading_error_rad
        nonlocal perturbed_grid_bound_miss_rows
        nonlocal perturbed_grid_cache_handled_rows
        nonlocal perturbed_grid_normal_simulation_rows
        nonlocal perturbed_grid_empty_endpoint_rows
        nonlocal perturbed_zero_collision_rows
        nonlocal perturbed_one_collision_analytic_rows
        nonlocal parity_max_speed_error_mps
        nonlocal perturbed_full_parity_checked_rows
        was_inside = inside_perturbed_grid_physics
        inside_perturbed_grid_physics = True
        started = perf_counter()
        try:
            result, stats = original_perturbed_grid_backend(
                *args, return_stats=True, **kwargs
            )
        finally:
            elapsed = perf_counter() - started
            inside_perturbed_grid_physics = was_inside
        perturbed_grid_evaluation_seconds += elapsed - stats.diagnostic_seconds
        benchmark_diagnostic_seconds += stats.diagnostic_seconds
        perturbed_grid_bound_miss_rows += stats.bound_miss_rows
        perturbed_grid_cache_handled_rows += stats.cache_handled_rows
        perturbed_grid_normal_simulation_rows += stats.normal_physics_rows
        perturbed_grid_empty_endpoint_rows += stats.unique_empty_endpoint_rows
        perturbed_zero_collision_rows += stats.zero_collision_cached_rows
        perturbed_one_collision_analytic_rows += stats.one_collision_analytic_rows
        if not parity_checked_rows:
            parity_started = perf_counter()
            sheet_states, _, perturbed_throws, candidate_indices, per_candidate, _ = args
            num_states = sheet_states.x.shape[0]
            num_rows = perturbed_throws.angle_deg.size
            sample_count = min(512, num_rows)
            sample = np.linspace(0, num_rows - 1, sample_count, dtype=np.int64)
            source_candidates = np.repeat(candidate_indices, per_candidate)[sample]
            source_states = source_candidates % num_states
            sample_states = state.take_sheet_states(sheet_states, source_states)
            sample_throws = state.Throws(
                angle_deg=perturbed_throws.angle_deg[sample],
                speed=perturbed_throws.speed[sample],
                turn=perturbed_throws.turn[sample],
                team=perturbed_throws.team[sample],
            )
            reference = physics_numba_fused.run_until_stopping(
                sheet_states=state.add_stones_from_throws(
                    sample_states, sample_throws
                )
            )
            optimized = state.take_sheet_states(result, sample)
            if not np.array_equal(
                optimized.x == physics_grid.NOT_IN_PLAY_X,
                reference.x == physics_grid.NOT_IN_PLAY_X,
            ):
                raise AssertionError("perturbed grid cache changed off-sheet status")
            active = reference.x != physics_grid.NOT_IN_PLAY_X
            position_error = 0.0
            if np.any(active):
                position_error = max(
                    float(np.max(np.abs(optimized.x[active] - reference.x[active]))),
                    float(np.max(np.abs(optimized.y[active] - reference.y[active]))),
                )
                parity_max_position_error_m = max(
                    parity_max_position_error_m, position_error
                )
            heading_error = float(
                np.max(np.abs(optimized.velocities.theta - reference.velocities.theta))
            )
            parity_max_heading_error_rad = max(
                parity_max_heading_error_rad, heading_error
            )
            if position_error > 1e-5 or heading_error > 1e-5:
                raise AssertionError(
                    "perturbed cache sample exceeded parity tolerance: "
                    f"{position_error:.3g} m, {heading_error:.3g} rad"
                )
            parity_checked_rows = sample_count
            parity_validation_seconds += perf_counter() - parity_started
        if validate_all:
            parity_started = perf_counter()
            sheet_states, _, perturbed_throws, candidate_indices, per_candidate, _ = args
            num_states = sheet_states.x.shape[0]
            num_rows = perturbed_throws.angle_deg.size
            for start in range(0, num_rows, PARITY_BATCH_ROWS):
                stop = min(start + PARITY_BATCH_ROWS, num_rows)
                rows = np.arange(start, stop, dtype=np.int64)
                source_candidates = candidate_indices[rows // per_candidate]
                source_states = source_candidates % num_states
                batch_throws = state.Throws(
                    angle_deg=perturbed_throws.angle_deg[rows],
                    speed=perturbed_throws.speed[rows],
                    turn=perturbed_throws.turn[rows],
                    team=perturbed_throws.team[rows],
                )
                reference = original_backend(
                    sheet_states=state.add_stones_from_throws(
                        state.take_sheet_states(sheet_states, source_states),
                        batch_throws,
                    )
                )
                position_error, heading_error, speed_error = (
                    _assert_state_batch_close(
                        state.take_sheet_states(result, rows), reference
                    )
                )
                parity_max_position_error_m = max(
                    parity_max_position_error_m, position_error
                )
                parity_max_heading_error_rad = max(
                    parity_max_heading_error_rad, heading_error
                )
                parity_max_speed_error_mps = max(
                    parity_max_speed_error_mps, speed_error
                )
                perturbed_full_parity_checked_rows += rows.size
            parity_validation_seconds += perf_counter() - parity_started
        return result

    def timed_perturbed_bounds_kernel(*args):
        nonlocal perturbed_bounds_kernel_seconds
        started = perf_counter()
        result = original_perturbed_bounds_kernel(*args)
        perturbed_bounds_kernel_seconds += perf_counter() - started
        return result

    def timed_perturbed_scaling_kernel(*args):
        nonlocal perturbed_scaling_kernel_seconds
        started = perf_counter()
        result = original_perturbed_scaling_kernel(*args)
        perturbed_scaling_kernel_seconds += perf_counter() - started
        return result

    warm_board = state.add_new_stone(
        state.empty_board(1),
        state.Throw(angle_deg=0.0, speed=2.0, turn=1, team=0),
    )
    physics_numba_fused.run_until_stopping(sheet_states=warm_board)

    with tempfile.TemporaryDirectory(prefix="curling-prod-fused-96k-") as temporary:
        root = Path(temporary)
        started = perf_counter()
        physics.run_until_stopping = timed_backend
        self_play_training._run_physics_requests = capped_requests
        self_play_training._SELF_PLAY_PHYSICS_BATCH_ROWS = MAX_BATCH_ROWS
        if not collision_aware:
            physics_grid.run_grid_until_stopping = _full_grid_96k
        elif speed_reuse:
            self_play_training.prepare_robust_throw_selection = counted_prepare_robust
            self_play_training._final_outcome_request = counted_final_outcome_request
            self_play_training.perturb_throws = counted_perturb_throws
            self_play_training._random_mask = counted_random_mask
            physics_grid.run_grid_until_stopping = counted_grid_backend
            physics_grid.run_perturbed_grid_until_stopping = (
                counted_perturbed_grid_backend
            )
            physics_grid._perturbed_collision_mask_kernel = (
                timed_perturbed_bounds_kernel
            )
            physics_grid._apply_cached_perturbation_scaling_kernel = (
                timed_perturbed_scaling_kernel
            )
            physics_grid._collision_mask = counted_collision_mask
            physics_grid._requires_normalization = counted_requires_normalization
            physics_grid._apply_one_collision_speed_scaling_kernel = (
                counted_analytic_kernel
            )
            physics_numba_fused.run_until_stopping_with_collision_stats = (
                timed_stats_backend
            )
        try:
            iterations = self_play_training.run_self_play(
                config=config,
                artifact_dir=root / "data",
                initial_model_path=INITIAL_MODEL,
                initial_dataset_path=None,
                seed=42,
                weights_dir=root / "weights",
            )
        finally:
            physics.run_until_stopping = original_backend
            physics_grid.run_grid_until_stopping = original_grid_backend
            physics_grid.run_perturbed_grid_until_stopping = (
                original_perturbed_grid_backend
            )
            physics_grid._perturbed_collision_mask_kernel = (
                original_perturbed_bounds_kernel
            )
            physics_grid._apply_cached_perturbation_scaling_kernel = (
                original_perturbed_scaling_kernel
            )
            physics_grid._collision_mask = original_collision_mask
            physics_grid._requires_normalization = original_requires_normalization
            physics_numba_fused.run_until_stopping_with_collision_stats = (
                original_stats_backend
            )
            physics_grid._apply_one_collision_speed_scaling_kernel = (
                original_analytic_kernel
            )
            self_play_training._run_physics_requests = original_requests
            self_play_training.prepare_robust_throw_selection = original_prepare_robust
            self_play_training._final_outcome_request = original_final_outcome_request
            self_play_training.perturb_throws = original_perturb_throws
            self_play_training._random_mask = original_random_mask
            self_play_training._SELF_PLAY_PHYSICS_BATCH_ROWS = original_batch_cap
        wall_seconds = (
            perf_counter()
            - started
            - benchmark_diagnostic_seconds
            - parity_validation_seconds
        )

    if not speed_reuse and (calls != 50 or simulations != 2_818_000):
        raise AssertionError(
            f"unexpected work: {calls} calls, {simulations:,} simulations"
        )
    if max_batch_rows > MAX_BATCH_ROWS:
        raise AssertionError(f"batch cap exceeded: {max_batch_rows:,}")

    iteration_metrics = {
        str(index): {
            "new_rows": result["new_rows"],
            "training_rows": result["training_rows"],
            "final_training_cross_entropy": result["loss"][-1],
        }
        for index, result in iterations.items()
    }
    non_grid_candidate_rows = 2_818_000 - grid_candidate_rows
    classified_non_grid_rows = (
        perturbed_grid_rows
        + sampled_rollout_perturbation_rows
        + final_score_outcome_rows
        + random_throw_rows
    )
    if speed_reuse and classified_non_grid_rows != non_grid_candidate_rows:
        raise AssertionError(
            "non-grid request classification mismatch: "
            f"{classified_non_grid_rows:,} classified vs "
            f"{non_grid_candidate_rows:,} non-grid rows"
        )
    result = {
        "run_name": (
            "physics_fused_2p81m_speed_reuse_96k_2026-12-25"
            if speed_reuse
            else "physics_fused_2p81m_prod_96k_rerun_2026-12-24"
        ),
        "config": {
            "seed": 42,
            "states": 1000,
            "checkpoints": 1,
            "grid_size": [10, 10],
            "training_epochs": 10,
            "physics_backend": "physics_numba_fused.run_until_stopping",
            "physics_batch_cap_rows": MAX_BATCH_ROWS,
            "collision_aware_grid_physics": collision_aware,
            "max_speed_one_collision_reuse": speed_reuse,
            "initial_model_path": str(INITIAL_MODEL.relative_to(repo_root)),
            "numba_warmup_simulations": 1,
            "warmup_included_in_timing": False,
        },
        "physics_calls": calls,
        "physics_simulations": simulations,
        "max_speed_stats_calls": stats_calls,
        "max_speed_physics_rows": max_speed_rows,
        "analytically_reused_rows": analytic_rows,
        "grid_candidate_rows": grid_candidate_rows,
        "non_grid_candidate_rows": non_grid_candidate_rows,
        "non_grid_perturbed_grid_candidate_rows": perturbed_grid_rows,
        "non_grid_sampled_rollout_perturbation_rows": sampled_rollout_perturbation_rows,
        "non_grid_final_score_outcome_rows": final_score_outcome_rows,
        "non_grid_random_throw_rows": random_throw_rows,
        "non_grid_classification_rows": classified_non_grid_rows,
        "perturbed_grid_bound_miss_rows": perturbed_grid_bound_miss_rows,
        "perturbed_grid_cache_handled_rows": perturbed_grid_cache_handled_rows,
        "perturbed_grid_zero_collision_cached_rows": perturbed_zero_collision_rows,
        "perturbed_grid_one_collision_analytic_rows": perturbed_one_collision_analytic_rows,
        "perturbed_grid_normal_simulation_rows": perturbed_grid_normal_simulation_rows,
        "perturbed_grid_unique_empty_endpoint_rows": perturbed_grid_empty_endpoint_rows,
        "perturbed_grid_parity_checked_rows": parity_checked_rows,
        "perturbed_grid_parity_max_position_error_m": parity_max_position_error_m,
        "perturbed_grid_parity_max_heading_error_rad": parity_max_heading_error_rad,
        "perturbed_grid_parity_max_speed_error_mps": parity_max_speed_error_mps,
        "perturbed_grid_full_parity_checked_rows": perturbed_full_parity_checked_rows,
        "grid_parity_checked_rows": grid_parity_checked_rows,
        "grid_parity_max_position_error_m": grid_parity_max_position_error_m,
        "grid_parity_max_heading_error_rad": grid_parity_max_heading_error_rad,
        "grid_parity_max_speed_error_mps": grid_parity_max_speed_error_mps,
        "benchmark_diagnostic_seconds_excluded": benchmark_diagnostic_seconds,
        "parity_validation_seconds_excluded": parity_validation_seconds,
        "collision_bound_miss_endpoint_rows": collision_bound_miss_rows,
        "zero_collision_lower_speed_endpoint_rows": zero_collision_analytic_rows,
        "no_collision_precomputed_endpoint_rows": (
            collision_bound_miss_rows + zero_collision_analytic_rows
        ),
        "one_collision_lower_speed_analytic_rows": one_collision_analytic_rows,
        "grid_normalization_fallback_rows": grid_normalization_fallback_rows,
        "baseline_candidate_simulation_rows": 2_818_000,
        "maximum_batch_rows": max_batch_rows,
        "grid_cache_bytes_peak_per_sheet_batch": grid_cache_bytes_peak,
        "physics_seconds": physics_seconds,
        "grid_physics_seconds": grid_physics_seconds,
        "non_grid_physics_seconds": non_grid_physics_seconds,
        "non_grid_physics_fraction": non_grid_physics_seconds / physics_seconds,
        "grid_evaluation_wall_seconds": grid_evaluation_seconds,
        "grid_non_simulator_seconds": grid_evaluation_seconds - grid_physics_seconds,
        "perturbed_grid_evaluation_wall_seconds": perturbed_grid_evaluation_seconds,
        "perturbed_grid_non_simulator_seconds": (
            perturbed_grid_evaluation_seconds - perturbed_grid_physics_seconds
        ),
        "perturbed_grid_physics_seconds": perturbed_grid_physics_seconds,
        "perturbed_grid_bounds_kernel_seconds": perturbed_bounds_kernel_seconds,
        "perturbed_grid_scaling_kernel_seconds": perturbed_scaling_kernel_seconds,
        "combined_grid_and_non_grid_budget_seconds": (
            grid_evaluation_seconds
            + perturbed_grid_evaluation_seconds
            + non_grid_physics_seconds
        ),
        "non_grid_fraction_of_combined_budget": (
            non_grid_physics_seconds
            / (
                grid_evaluation_seconds
                + perturbed_grid_evaluation_seconds
                + non_grid_physics_seconds
            )
        ),
        "physics_simulations_per_second": simulations / physics_seconds,
        "equivalent_candidate_rows_per_second": 2_818_000 / physics_seconds,
        "training_wall_seconds": wall_seconds,
        "iterations": iteration_metrics,
        "comparison_reference": (
            "physics_fused_2p81m_prod_96k_rerun_2026-12-24.json"
            if speed_reuse
            else PREVIOUS_RUN.name
        ),
        "measurement_context": (
            "Single current run; machine load was not independently measured."
        ),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    if speed_reuse:
        previous = json.loads(
            (output.parent / "physics_fused_2p81m_prod_96k_rerun_2026-12-24.json").read_text()
        )
        previous_rate = 2_818_000 / previous["physics_seconds"]
        previous_physics_seconds = previous["physics_seconds"]
        previous_wall_seconds = previous["training_wall_seconds"]
        previous_simulations = previous["physics_simulations"]
        previous_label = "Prior tiled training physics"
        current_label = "Max-speed one-collision reuse"
    else:
        previous = json.loads(PREVIOUS_RUN.read_text())
        previous_run = previous["fused_kernel_by_batch_cap"]["96k"]
        previous_rate = previous_run["sims_per_second"]
        previous_physics_seconds = previous_run["physics_seconds"]
        previous_wall_seconds = previous_run["checkpoint_seconds"]
        previous_simulations = previous_run["simulations"]
        previous_label = "Previous fused/96k run"
        current_label = "Current fused/96k run"
    current_rate = 2_818_000 / physics_seconds
    rows = [
        {
            "run": previous_label,
            "physics_simulations": previous_simulations,
            "physics_seconds": previous_physics_seconds,
            "training_wall_seconds": previous_wall_seconds,
            "equivalent_candidate_rows_per_second": previous_rate,
        },
        {
            "run": current_label,
            "physics_simulations": simulations,
            "physics_seconds": physics_seconds,
            "training_wall_seconds": wall_seconds,
            "equivalent_candidate_rows_per_second": current_rate,
        },
    ]
    csv_path = output.with_suffix(".csv")
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    figure, axis = plt.subplots(figsize=(7.4, 4.2), constrained_layout=True)
    bars = axis.bar(
        [row["run"] for row in rows],
        [row["equivalent_candidate_rows_per_second"] for row in rows],
        color=("#9aa8b5", "#187a78"),
    )
    axis.set_ylabel("Equivalent candidate throughput (rows/s)")
    axis.set_title("2.818m self-play candidate rows, fused/96k")
    axis.grid(axis="y", alpha=0.25)
    axis.bar_label(
        bars,
        labels=[
            f"{row['equivalent_candidate_rows_per_second'] / 1000:.1f}k rows/s"
            for row in rows
        ],
        padding=3,
    )
    figure.savefig(output.with_suffix(".png"), dpi=160)
    plt.close(figure)

    if speed_reuse:
        budget_total = (
            grid_evaluation_seconds
            + perturbed_grid_evaluation_seconds
            + non_grid_physics_seconds
        )
        budget_figure, budget_axis = plt.subplots(
            figsize=(8.4, 2.8), constrained_layout=True
        )
        budget_axis.barh(
            ["Measured budget"],
            [grid_evaluation_seconds],
            label=f"Exact grid evaluator ({grid_evaluation_seconds:.2f} s)",
            color="#187a78",
        )
        budget_axis.barh(
            ["Measured budget"],
            [perturbed_grid_evaluation_seconds],
            left=[grid_evaluation_seconds],
            label=(
                "Robust perturbation evaluator "
                f"({perturbed_grid_evaluation_seconds:.2f} s)"
            ),
            color="#9aa8b5",
        )
        budget_axis.barh(
            ["Measured budget"],
            [non_grid_physics_seconds],
            left=[grid_evaluation_seconds + perturbed_grid_evaluation_seconds],
            label=f"Other non-grid simulator calls ({non_grid_physics_seconds:.2f} s)",
            color="#e2a25c",
        )
        budget_axis.set_xlabel("Time (seconds)")
        budget_axis.set_title(
            f"Complete physics/search budget ({budget_total:.2f} s)"
        )
        budget_axis.legend(loc="lower center", bbox_to_anchor=(0.5, -0.55), ncol=2)
        budget_figure.savefig(
            output.with_name(f"{output.stem}_budget.png"), dpi=160
        )
        plt.close(budget_figure)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--validate-all", action="store_true",
        help="compare every grid and robust perturbation output with normal physics",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--full-grid-reference", action="store_true",
        help="run with full-batch grid physics",
    )
    modes.add_argument(
        "--speed-reuse", action="store_true",
        help="reuse maximum-speed one-collision grid outcomes",
    )
    parser.set_defaults(speed_reuse=True)
    arguments = parser.parse_args()
    if arguments.full_grid_reference:
        arguments.speed_reuse = False
    output = arguments.output
    if output is None:
        output = DEFAULT_OUTPUT
        if arguments.full_grid_reference:
            output = DEFAULT_OUTPUT.with_name(
                "physics_fused_2p81m_full_grid_96k_rerun_2026-12-24.json"
            )
        elif arguments.speed_reuse:
            output = DEFAULT_OUTPUT.with_name(
                "physics_fused_2p81m_speed_reuse_96k_2026-12-25.json"
            )
    run(
        output,
        collision_aware=not arguments.full_grid_reference,
        speed_reuse=arguments.speed_reuse,
        validate_all=arguments.validate_all,
    )
