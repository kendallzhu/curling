"""Run and report a roughly one-minute self-play physics profile."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("MPLCONFIGDIR", "/tmp/curling-matplotlib")

import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import physics
import self_play_training
import state
from scratch.profile_fused_uncapped_20x20_training import run_profile


RUN_NAME = "self_play_physics_direct_800games_1iter_2026-12-24"
DEFAULT_INITIAL_MODEL = REPO / "weights/self_play/2026-12-22_selfplay_final_throw_distribution_v3/checkpoints/m_20.npz"
ASSETS = REPO / "reports/worklogs/assets"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default=RUN_NAME)
    parser.add_argument("--games-per-iteration", type=int, default=800)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--initial-model", type=Path, default=DEFAULT_INITIAL_MODEL)
    parser.add_argument(
        "--measurement-context",
        default=(
            "Machine load was not independently measured; throughput is an "
            "observed rate, not a cache-only comparison."
        ),
    )
    args = parser.parse_args()
    run_name = args.run_name
    initial_model = args.initial_model.resolve()
    config = self_play_training.SelfPlayConfig(
        start_turn=0,
        max_stones=10,
        num_stones_per_side=5,
        num_states=args.games_per_iteration,
        num_iterations=args.iterations,
        grid_size=(20, 20),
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

    # Warm the Numba kernel outside the measured training interval.
    warm_board = state.add_new_stone(
        state.empty_board(1), state.Throw(angle_deg=0.0, speed=2.0, turn=1, team=0)
    )
    physics.run_until_stopping(sheet_states=warm_board)

    notebook_parameters = {
        "seed": 0,
        "grid_size": [20, 20],
        "num_states_per_iteration": config.num_states,
        "num_iterations": config.num_iterations,
        "physics_batch_cap_rows": None,
        "initial_model_path": str(initial_model.relative_to(REPO)),
        "initial_dataset_path": None,
    }
    with tempfile.TemporaryDirectory(prefix="curling-one-minute-profile-") as temp:
        root = Path(temp)
        result, call_records = run_profile(
            config=config,
            artifact_dir=root / "data",
            weights_dir=root / "weights",
            seed=0,
            notebook_parameters=notebook_parameters,
            initial_model_path=initial_model,
        )

    result["run_name"] = run_name
    result["warmup"] = {
        "physics_simulations": 1,
        "included_in_training_timing": False,
    }
    result["initial_model_path"] = str(initial_model.relative_to(REPO))
    result["measurement_context"] = args.measurement_context
    stem = run_name
    ASSETS.mkdir(parents=True, exist_ok=True)
    (ASSETS / f"{stem}.json").write_text(json.dumps(result, indent=2) + "\n")

    stage_rows = []
    for name, data in result["physics_calls_by_stage"].items():
        stage_rows.append({
            "stage": name,
            "simulations": data["rows"],
            "physics_seconds": data["seconds"],
            "simulations_per_second": data["sims_per_second"],
            "calls": data["calls"],
        })
    stage_rows.append({
        "stage": "overall",
        "simulations": result["physics_simulations"],
        "physics_seconds": result["timing_categories"]["physics_backend_simulations"]["seconds"],
        "simulations_per_second": result["physics_sims_per_second"],
        "calls": result["physics_calls"],
    })
    with (ASSETS / f"{stem}_throughput.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=stage_rows[0].keys())
        writer.writeheader()
        writer.writerows(stage_rows)
    with (ASSETS / f"{stem}_physics_calls.csv").open("w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=["iteration", "turn", "stage", "rows", "seconds"]
        )
        writer.writeheader()
        writer.writerows(call_records)

    labels = [row["stage"].replace("_", "\n") for row in stage_rows]
    rates = [row["simulations_per_second"] for row in stage_rows]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bars = ax.bar(labels, rates, color=["#4f8e9b"] * (len(rates) - 1) + ["#187a78"])
    ax.set_ylabel("Physics throughput (simulations per second)")
    ax.set_title(
        f"Self-play physics throughput · {result['wall_seconds']:.1f}s training run"
    )
    ax.grid(axis="y", alpha=0.25)
    ax.bar_label(bars, labels=[f"{value / 1000:.1f}k" for value in rates], padding=3)
    fig.tight_layout()
    fig.savefig(ASSETS / f"{stem}_throughput.png", dpi=160)
    plt.close(fig)

    summary = {
        "run_name": run_name,
        "wall_seconds": result["wall_seconds"],
        "physics_simulations": result["physics_simulations"],
        "physics_seconds": result["timing_categories"]["physics_backend_simulations"]["seconds"],
        "physics_calls": result["physics_calls"],
        "physics_sims_per_second": result["physics_sims_per_second"],
        "physics_calls_by_stage": result["physics_calls_by_stage"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
