"""Compare collision-count distributions with the historical toy profile."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("MPLCONFIGDIR", "/tmp/curling-matplotlib")

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import physics
import self_play_training
from scratch.physics_simulation_profile import PhysicsProfile


RUN_NAME = "physics_collision_distribution_1000states_2026-12-24"
ASSETS = REPO / "reports/worklogs/assets"
INITIAL_MODEL = REPO / "weights/self_play/2026-12-22_selfplay_final_throw_distribution_v3/checkpoints/m_20.npz"
HISTORICAL_DISTRIBUTION = ASSETS / "physics_simulation_profile_2026-12-20_distributions.csv"


def _read_historical_training_counts() -> dict[int, int]:
    counts = {}
    with HISTORICAL_DISTRIBUTION.open(newline="") as file:
        for row in csv.DictReader(file):
            if row["phase"] == "training" and row["metric"] == "collisions":
                counts[int(row["value"])] = int(row["count"])
    return counts


def main() -> None:
    config = self_play_training.SelfPlayConfig(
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
    profile = PhysicsProfile()
    original_backend = physics.run_until_stopping
    physics.run_until_stopping = profile.run_until_stopping
    try:
        with tempfile.TemporaryDirectory(prefix="curling-collision-distribution-") as temp:
            root = Path(temp)
            run = self_play_training.run_self_play(
                config=config,
                artifact_dir=root / "data",
                initial_model_path=INITIAL_MODEL,
                initial_dataset_path=None,
                seed=42,
                weights_dir=root / "weights",
            )
    finally:
        physics.run_until_stopping = original_backend

    historical = _read_historical_training_counts()
    current = profile.phase_distributions["training"]["collisions"]
    values = sorted(set(historical) | set(current))
    historical_total = sum(historical.values())
    current_total = sum(current.values())
    rows = []
    for metric, counts, total in (
        ("historical_training", historical, historical_total),
        ("current_training", current, current_total),
    ):
        cumulative = 0
        for value in values:
            count = counts.get(value, 0)
            cumulative += count
            rows.append({
                "distribution": metric,
                "collision_steps_per_simulation": value,
                "simulations": count,
                "fraction": count / total if total else 0.0,
                "cumulative_fraction": cumulative / total if total else 0.0,
            })

    ASSETS.mkdir(parents=True, exist_ok=True)
    stem = RUN_NAME
    with (ASSETS / f"{stem}_comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    zero_current = current.get(0, 0)
    zero_historical = historical.get(0, 0)
    results = {
        "run_name": RUN_NAME,
        "config": {
            "seed": 42,
            "states": config.num_states,
            "iterations": config.num_iterations,
            "grid_size": list(config.grid_size),
            "training_epochs": config.training_iterations,
            "initial_model_path": str(INITIAL_MODEL.relative_to(REPO)),
            "backend": "physics_numba event-counting profiler",
            "event_capture_timing_overhead": True,
        },
        "historical_training": {
            "source": "physics_simulation_profile_2026-12-20_distributions.csv",
            "simulations": historical_total,
            "zero_collision_simulations": zero_historical,
            "zero_collision_fraction": zero_historical / historical_total,
        },
        "current_training": {
            "simulations": current_total,
            "calls": profile.totals["training_calls"],
            "zero_collision_simulations": zero_current,
            "zero_collision_fraction": zero_current / current_total,
            "collision_counts": {str(key): int(current[key]) for key in sorted(current)},
            "checkpoint_cross_entropy": run[1]["loss"][-1],
        },
    }
    (ASSETS / f"{stem}.json").write_text(json.dumps(results, indent=2) + "\n")

    x = np.arange(len(values))
    width = 0.4
    old_fractions = [historical.get(value, 0) / historical_total for value in values]
    new_fractions = [current.get(value, 0) / current_total for value in values]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.bar(x - width / 2, old_fractions, width, label="Historical training · 200 states × 3", color="#9aa8b5")
    ax.bar(x + width / 2, new_fractions, width, label="Current run · 1,000 states", color="#187a78")
    ax.set_xticks(x, values)
    ax.set_xlabel("Simulation loop steps containing a collision (per simulation)")
    ax.set_ylabel("Fraction of simulations")
    ax.set_title("Collision-count distribution in self-play training")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(ASSETS / f"{stem}_comparison.png", dpi=160)
    plt.close(fig)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
