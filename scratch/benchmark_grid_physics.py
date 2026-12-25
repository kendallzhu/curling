"""Benchmark and compare collision-aware fixed-sheet grid simulation.

Run from the repository root with::

    venv/bin/python scratch/benchmark_grid_physics.py --repeats 3 \
        --output-prefix reports/worklogs/assets/grid_physics_2026-12-24
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

repo_root = Path.cwd().resolve()
while not (repo_root / "data_generation.py").exists():
    if repo_root.parent == repo_root:
        raise RuntimeError("Could not find repository root (data_generation.py)")
    repo_root = repo_root.parent
sys.path.insert(0, str(repo_root))

import physics
import physics_grid
import scoring
import state
from bot import ThrowsGridSearcher
from constants import NOT_IN_PLAY_X


def _make_fixed_sheets(num_states, num_stones, seed):
    rng = np.random.default_rng(seed)
    x = np.full((num_states, num_stones), NOT_IN_PLAY_X, dtype=np.float64)
    y = np.full_like(x, NOT_IN_PLAY_X)
    for state_index in range(num_states):
        active_count = int(rng.integers(max(1, num_stones // 3), num_stones + 1))
        positions = []
        while len(positions) < active_count:
            point = np.array(
                [rng.uniform(17.0, 43.0), rng.uniform(0.35, 4.65)],
                dtype=np.float64,
            )
            if all(np.linalg.norm(point - prior) >= 0.38 for prior in positions):
                positions.append(point)
        x[state_index, :active_count] = [point[0] for point in positions]
        y[state_index, :active_count] = [point[1] for point in positions]
    return state.SheetStates(
        first_team=rng.integers(0, 2, size=num_states),
        x=x,
        y=y,
        rotation_directions=np.zeros_like(x, dtype=np.int8),
        velocities=state.Velocities(
            v=np.zeros_like(x), theta=np.zeros_like(x)
        ),
    )


def _run_reference(sheet_states, grid_throws):
    repeated_throws = physics_grid.repeat_grid_throws(
        grid_throws, sheet_states.x.shape[0]
    )
    tiled = state.tile_sheet_states(sheet_states, grid_throws.angle_deg.size)
    return physics.run_until_stopping(
        sheet_states=state.add_stones_from_throws(tiled, repeated_throws)
    )


def _states_equal(left, right):
    return (
        np.array_equal(left.first_team, right.first_team)
        and np.array_equal(left.rotation_directions, right.rotation_directions)
        and np.allclose(left.x, right.x, rtol=0, atol=1e-12)
        and np.allclose(left.y, right.y, rtol=0, atol=1e-12)
        and np.allclose(left.velocities.v, right.velocities.v, rtol=0, atol=1e-12)
        and np.allclose(
            left.velocities.theta,
            right.velocities.theta,
            rtol=0,
            atol=1e-12,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-states", type=int, default=32)
    parser.add_argument("--num-stones", type=int, default=10)
    parser.add_argument("--num-angles", type=int, default=10)
    parser.add_argument("--num-speeds", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--output-prefix", type=Path)
    args = parser.parse_args()
    if min(args.num_states, args.num_stones, args.num_angles, args.num_speeds, args.repeats) < 1:
        parser.error("sizes and repeats must be positive")

    sheets = _make_fixed_sheets(args.num_states, args.num_stones, args.seed)
    grid_throws = ThrowsGridSearcher(
        args.num_angles, args.num_speeds, rng=np.random.default_rng(args.seed + 1)
    ).get_throws(team=0)
    # Compile both paths before recording wall-clock measurements.
    optimized = physics_grid.run_grid_until_stopping(sheets, grid_throws)
    reference = _run_reference(sheets, grid_throws)
    if not _states_equal(optimized, reference):
        raise AssertionError("optimized and reference sheet states differ")
    score_mismatches = int(
        np.count_nonzero(
            scoring.get_net_score_for_team(optimized, 0)
            != scoring.get_net_score_for_team(reference, 0)
        )
    )
    if score_mismatches:
        raise AssertionError(f"grid physics produced {score_mismatches} score mismatches")

    collision_mask = physics_grid._collision_mask(sheets, grid_throws)
    repeated_x = np.tile(sheets.x, (grid_throws.angle_deg.size, 1))
    repeated_y = np.tile(sheets.y, (grid_throws.angle_deg.size, 1))
    moved_existing = np.any(
        (repeated_x != reference.x[:, : args.num_stones])
        | (repeated_y != reference.y[:, : args.num_stones]),
        axis=1,
    ).reshape(grid_throws.angle_deg.size, args.num_states)
    missed_collisions = int(np.count_nonzero(moved_existing & ~collision_mask))
    if missed_collisions:
        raise AssertionError(f"collision bounds missed {missed_collisions} actual hits")

    measurements = []
    for repeat_index in range(args.repeats):
        calls = (
            (("optimized", physics_grid.run_grid_until_stopping), ("reference", _run_reference))
            if repeat_index % 2 == 0
            else (("reference", _run_reference), ("optimized", physics_grid.run_grid_until_stopping))
        )
        elapsed = {}
        for label, function in calls:
            started = time.perf_counter()
            function(sheets, grid_throws)
            elapsed[label] = time.perf_counter() - started
        measurements.append(
            {
                "repeat": repeat_index + 1,
                "reference_seconds": elapsed["reference"],
                "optimized_seconds": elapsed["optimized"],
                "speedup": elapsed["reference"] / elapsed["optimized"],
            }
        )

    grid_rows = grid_throws.angle_deg.size * args.num_states
    collision_rows = int(np.count_nonzero(collision_mask))
    max_position_delta = float(
        max(np.max(np.abs(optimized.x - reference.x)), np.max(np.abs(optimized.y - reference.y)))
    )
    summary = {
        "seed": args.seed,
        "num_states": args.num_states,
        "num_stones_per_state_max": args.num_stones,
        "num_grid_throws": int(grid_throws.angle_deg.size),
        "sim_rows": int(grid_rows),
        "collision_rows_simulated": collision_rows,
        "no_collision_rows_skipped": int(grid_rows - collision_rows),
        "collision_row_fraction": collision_rows / grid_rows,
        "missed_actual_collisions": missed_collisions,
        "sheet_state_match_atol": 1e-12,
        "max_position_delta_m": max_position_delta,
        "score_mismatches": score_mismatches,
        "sheet_states_match": True,
        "median_reference_seconds": float(
            np.median([row["reference_seconds"] for row in measurements])
        ),
        "median_optimized_seconds": float(
            np.median([row["optimized_seconds"] for row in measurements])
        ),
        "median_speedup": float(np.median([row["speedup"] for row in measurements])),
        "repeats": measurements,
    }
    print(json.dumps(summary, indent=2))

    if args.output_prefix is not None:
        args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
        with args.output_prefix.with_suffix(".json").open("w") as file:
            json.dump(summary, file, indent=2)
            file.write("\n")
        with args.output_prefix.with_suffix(".csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=measurements[0].keys())
            writer.writeheader()
            writer.writerows(measurements)
        import matplotlib.pyplot as plt

        labels = ["Original full batch", "Collision-aware grid"]
        values = [
            summary["median_reference_seconds"],
            summary["median_optimized_seconds"],
        ]
        figure, axis = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
        bars = axis.bar(labels, values, color=("#777f8b", "#277da1"))
        axis.set_ylabel("Median wall-clock time (seconds)")
        axis.set_title(
            f"{grid_rows:,} grid-throw × sheet-state evaluations; seed {args.seed}"
        )
        axis.bar_label(bars, fmt="%.3f s", padding=4)
        figure.savefig(args.output_prefix.with_suffix(".png"), dpi=160)
        plt.close(figure)


if __name__ == "__main__":
    main()
