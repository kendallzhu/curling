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


def _full_grid_96k(sheet_states, grid_throws):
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
    return state.concat(results)


def run(output: Path = DEFAULT_OUTPUT, *, collision_aware: bool = True):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite benchmark output: {output}")
    if not INITIAL_MODEL.is_file():
        raise FileNotFoundError(INITIAL_MODEL)

    config = _config()
    original_backend = physics.run_until_stopping
    original_grid_backend = physics_grid.run_grid_until_stopping
    original_requests = self_play_training._run_physics_requests
    calls = 0
    simulations = 0
    max_batch_rows = 0
    physics_seconds = 0.0

    def capped_requests(requests, *, max_batch_rows=MAX_BATCH_ROWS):
        return original_requests(requests, max_batch_rows=MAX_BATCH_ROWS)

    def timed_backend(*, sheet_states, max_frame_time=float("inf")):
        nonlocal calls, simulations, max_batch_rows, physics_seconds
        started = perf_counter()
        result = physics_numba_fused.run_until_stopping(
            sheet_states=sheet_states, max_frame_time=max_frame_time
        )
        physics_seconds += perf_counter() - started
        calls += 1
        simulations += sheet_states.x.shape[0]
        max_batch_rows = max(max_batch_rows, sheet_states.x.shape[0])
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
        if not collision_aware:
            physics_grid.run_grid_until_stopping = _full_grid_96k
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
            self_play_training._run_physics_requests = original_requests
        wall_seconds = perf_counter() - started

    if calls != 50 or simulations != 2_818_000:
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
    result = {
        "run_name": "physics_fused_2p81m_prod_96k_rerun_2026-12-24",
        "config": {
            "seed": 42,
            "states": 1000,
            "checkpoints": 1,
            "grid_size": [10, 10],
            "training_epochs": 10,
            "physics_backend": "physics_numba_fused.run_until_stopping",
            "physics_batch_cap_rows": MAX_BATCH_ROWS,
            "collision_aware_grid_physics": collision_aware,
            "initial_model_path": str(INITIAL_MODEL.relative_to(repo_root)),
            "numba_warmup_simulations": 1,
            "warmup_included_in_timing": False,
        },
        "physics_calls": calls,
        "physics_simulations": simulations,
        "maximum_batch_rows": max_batch_rows,
        "physics_seconds": physics_seconds,
        "physics_simulations_per_second": simulations / physics_seconds,
        "training_wall_seconds": wall_seconds,
        "iterations": iteration_metrics,
        "comparison_reference": PREVIOUS_RUN.name,
        "measurement_context": (
            "Single current run; machine load was not independently measured."
        ),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    previous = json.loads(PREVIOUS_RUN.read_text())
    previous_rate = previous["fused_kernel_by_batch_cap"]["96k"]["sims_per_second"]
    current_rate = result["physics_simulations_per_second"]
    rows = [
        {
            "run": "previous 2026-12-24 fused/96k",
            "physics_simulations": previous["fused_kernel_by_batch_cap"]["96k"]["simulations"],
            "physics_seconds": previous["fused_kernel_by_batch_cap"]["96k"]["physics_seconds"],
            "simulations_per_second": previous_rate,
        },
        {
            "run": "current fused/96k rerun",
            "physics_simulations": simulations,
            "physics_seconds": physics_seconds,
            "simulations_per_second": current_rate,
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
        [row["simulations_per_second"] for row in rows],
        color=("#9aa8b5", "#187a78"),
    )
    axis.set_ylabel("Physics backend throughput (simulations/s)")
    axis.set_title("2.81m simulations, production fused backend, 96k cap")
    axis.grid(axis="y", alpha=0.25)
    axis.bar_label(
        bars,
        labels=[f"{row['simulations_per_second'] / 1000:.1f}k sims/s" for row in rows],
        padding=3,
    )
    figure.savefig(output.with_suffix(".png"), dpi=160)
    plt.close(figure)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--full-grid-reference",
        action="store_true",
        help="run the same fused/96k training workload with full-batch grid physics",
    )
    arguments = parser.parse_args()
    output = arguments.output
    if output is None:
        output = DEFAULT_OUTPUT
        if arguments.full_grid_reference:
            output = DEFAULT_OUTPUT.with_name(
                "physics_fused_2p81m_full_grid_96k_rerun_2026-12-24.json"
            )
    run(output, collision_aware=not arguments.full_grid_reference)
