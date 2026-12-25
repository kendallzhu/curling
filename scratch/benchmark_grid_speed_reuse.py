"""Compare collision-only and max-speed reuse on a fixed-sheet throw grid.

Run from the repository root with::

    venv/bin/python scratch/benchmark_grid_speed_reuse.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

from bot import ThrowsGridSearcher
from scratch.benchmark_grid_physics import _make_fixed_sheets
import physics_grid
import scoring


def _assert_equal(left, right):
    for field, left_values, right_values in (
        ("x", left.x, right.x),
        ("y", left.y, right.y),
        ("speed", left.velocities.v, right.velocities.v),
        ("heading", left.velocities.theta, right.velocities.theta),
    ):
        delta = np.abs(left_values - right_values)
        if np.any(delta > 1e-5):
            raise AssertionError(
                f"{field} differs by {float(delta.max()):.3g}"
            )
    if not np.array_equal(left.first_team, right.first_team):
        raise AssertionError("first_team differs")
    if not np.array_equal(left.rotation_directions, right.rotation_directions):
        raise AssertionError("rotation directions differ")
    if not np.array_equal(
        scoring.get_net_score_for_team(left, 0),
        scoring.get_net_score_for_team(right, 0),
    ):
        raise AssertionError("scores differ")


def run(output: Path, repeats: int = 3):
    sheets = _make_fixed_sheets(32, 10, 20261224)
    throws = ThrowsGridSearcher(
        20, 20, rng=np.random.default_rng(20261225)
    ).get_throws(team=0)
    baseline = physics_grid._run_grid_until_stopping_collision_only
    optimized = physics_grid.run_grid_until_stopping
    baseline_result = baseline(sheets, throws)
    optimized_result = optimized(sheets, throws)
    _assert_equal(baseline_result, optimized_result)

    original_kernel = physics_grid._apply_one_collision_speed_scaling_kernel
    analytical_rows = []

    def count_analytical_rows(*args):
        original_kernel(*args)
        analytical_rows.append(int(np.count_nonzero(args[-1])))

    physics_grid._apply_one_collision_speed_scaling_kernel = count_analytical_rows
    try:
        optimized(sheets, throws)
    finally:
        physics_grid._apply_one_collision_speed_scaling_kernel = original_kernel

    measurements = []
    for repeat in range(repeats):
        methods = (
            (("collision_only", baseline), ("max_speed_reuse", optimized))
            if repeat % 2 == 0
            else (("max_speed_reuse", optimized), ("collision_only", baseline))
        )
        row = {"repeat": repeat + 1}
        for label, function in methods:
            started = time.perf_counter()
            function(sheets, throws)
            row[f"{label}_seconds"] = time.perf_counter() - started
        row["speedup"] = row["collision_only_seconds"] / row["max_speed_reuse_seconds"]
        measurements.append(row)

    output.parent.mkdir(parents=True, exist_ok=True)
    collision_rows = int(physics_grid._collision_mask(sheets, throws).sum())
    summary = {
        "run_name": "grid_physics_max_speed_reuse_2026-12-25",
        "seed": 20261224,
        "states": 32,
        "maximum_stones_per_state": 10,
        "grid_throws": int(throws.angle_deg.size),
        "candidate_rows": int(throws.angle_deg.size * sheets.x.shape[0]),
        "collision_rows": collision_rows,
        "no_collision_rows_skipped": int(
            throws.angle_deg.size * sheets.x.shape[0] - collision_rows
        ),
        "analytically_reused_rows": analytical_rows[0],
        "max_position_delta_m": float(
            max(
                np.max(np.abs(baseline_result.x - optimized_result.x)),
                np.max(np.abs(baseline_result.y - optimized_result.y)),
            )
        ),
        "max_speed_delta_m_per_s": float(
            np.max(
                np.abs(
                    baseline_result.velocities.v
                    - optimized_result.velocities.v
                )
            )
        ),
        "max_heading_delta_rad": float(
            np.max(
                np.abs(
                    baseline_result.velocities.theta
                    - optimized_result.velocities.theta
                )
            )
        ),
        "score_mismatches": 0,
        "measurements": measurements,
        "median_collision_only_seconds": float(
            np.median([row["collision_only_seconds"] for row in measurements])
        ),
        "median_max_speed_reuse_seconds": float(
            np.median([row["max_speed_reuse_seconds"] for row in measurements])
        ),
        "median_speedup": float(np.median([row["speedup"] for row in measurements])),
    }
    output.write_text(json.dumps(summary, indent=2) + "\n")
    with output.with_suffix(".csv").open("w", newline="") as stream:
        fields = ("repeat", "collision_only_seconds", "max_speed_reuse_seconds", "speedup")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(measurements)
    methods = ("Collision-only", "Max-speed reuse")
    medians = (
        summary["median_collision_only_seconds"],
        summary["median_max_speed_reuse_seconds"],
    )
    figure, axis = plt.subplots(figsize=(7.4, 4.2), constrained_layout=True)
    bars = axis.bar(methods, medians, color=("#9aa8b5", "#187a78"))
    axis.set_ylabel("Median evaluation time (seconds)")
    axis.set_title("20×20 throw grid on fixed resting sheets")
    axis.grid(axis="y", alpha=0.25)
    axis.bar_label(bars, labels=[f"{value:.3f} s" for value in medians], padding=3)
    figure.savefig(output.with_suffix(".png"), dpi=160)
    plt.close(figure)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/worklogs/assets/grid_physics_max_speed_reuse_2026-12-25.json"),
    )
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    run(args.output, args.repeats)
