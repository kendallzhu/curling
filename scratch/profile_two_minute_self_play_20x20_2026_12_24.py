"""Rerun the two-iteration, 1,000-state 20x20 self-play profile."""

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
import state
from scratch.profile_fused_uncapped_20x20_training import run_profile


RUN_NAME = "self_play_fused_uncapped_20x20_1000games_2iters_2026-12-24_rerun"
ASSETS = REPO / "reports/worklogs/assets"
INITIAL_MODEL = (
    REPO
    / "weights/self_play/2026-12-22_selfplay_final_throw_distribution_v3/checkpoints/m_20.npz"
)
HISTORICAL_RESULT = (
    ASSETS / "self_play_fused_uncapped_20x20_1000games_2iters_2026-12-20.json"
)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default=RUN_NAME)
    parser.add_argument("--comparison-json", type=Path, default=HISTORICAL_RESULT)
    args = parser.parse_args()
    run_name = args.run_name
    comparison_path = args.comparison_json.resolve()

    config = self_play_training.SelfPlayConfig(
        start_turn=0,
        max_stones=10,
        num_stones_per_side=5,
        num_states=1000,
        num_iterations=2,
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

    # Compile and warm the same fused backend outside the measured training run.
    warm_board = state.add_new_stone(
        state.empty_board(1),
        state.Throw(angle_deg=0.0, speed=2.0, turn=1, team=0),
    )
    physics.run_until_stopping(sheet_states=warm_board)

    notebook_parameters = {
        "seed": 0,
        "grid_size": [20, 20],
        "num_states_per_iteration": config.num_states,
        "num_iterations": config.num_iterations,
        "physics_batch_cap_rows": None,
        "initial_model_path": str(INITIAL_MODEL.relative_to(REPO)),
        "initial_dataset_path": None,
    }
    with tempfile.TemporaryDirectory(prefix="curling-two-minute-profile-") as temp:
        root = Path(temp)
        result, call_records = run_profile(
            config=config,
            artifact_dir=root / "data",
            weights_dir=root / "weights",
            seed=0,
            notebook_parameters=notebook_parameters,
            initial_model_path=INITIAL_MODEL,
        )

    result["run_name"] = run_name
    result["initial_model_path"] = str(INITIAL_MODEL.relative_to(REPO))
    result["warmup"] = {
        "physics_simulations": 1,
        "included_in_training_timing": False,
    }
    result["measurement_context"] = (
        "Machine load was not independently measured; throughput is an observed rate."
    )
    historical = json.loads(comparison_path.read_text())
    result["historical_comparison"] = {
        "source": comparison_path.name,
        "wall_seconds": historical["wall_seconds"],
        "physics_simulations": historical["physics_simulations"],
        "physics_sims_per_second": historical["physics_sims_per_second"],
        "initial_model_note": (
            "Both runs use the compatible feature-v2 starter."
            if "2026-12-24" in comparison_path.name
            else "Historical feature-v1 starter is incompatible with current "
            "code; rerun uses the compatible feature-v2 starter."
        ),
    }

    ASSETS.mkdir(parents=True, exist_ok=True)
    stem = run_name
    (ASSETS / f"{stem}.json").write_text(json.dumps(result, indent=2) + "\n")

    with (ASSETS / f"{stem}_timings.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["category", "seconds", "share_of_wall"])
        for name, data in result["timing_categories"].items():
            writer.writerow([name, data["seconds"], data["share_of_wall"]])

    with (ASSETS / f"{stem}_physics_calls.csv").open("w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=["iteration", "turn", "stage", "rows", "seconds"]
        )
        writer.writeheader()
        writer.writerows(call_records)

    throughput_rows = []
    for run_label, payload in (("prior", historical), ("current", result)):
        for stage, data in payload["physics_calls_by_stage"].items():
            candidate_rows = payload.get("candidate_rows_by_stage", {}).get(
                stage, data["rows"]
            )
            throughput_rows.append({
                "run": run_label,
                "stage": stage,
                "candidate_rows": candidate_rows,
                "physics_seconds": data["seconds"],
                "candidate_rows_per_physics_second": (
                    candidate_rows / data["seconds"] if data["seconds"] else 0.0
                ),
            })
        total_candidate_rows = payload.get(
            "candidate_rows", payload["physics_simulations"]
        )
        total_physics_seconds = payload["timing_categories"][
            "physics_backend_simulations"
        ]["seconds"]
        throughput_rows.append({
            "run": run_label,
            "stage": "overall",
            "candidate_rows": total_candidate_rows,
            "physics_seconds": total_physics_seconds,
            "candidate_rows_per_physics_second": (
                total_candidate_rows / total_physics_seconds
                if total_physics_seconds else 0.0
            ),
        })
    with (ASSETS / f"{stem}_throughput_comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=throughput_rows[0].keys())
        writer.writeheader()
        writer.writerows(throughput_rows)

    timing_names = [
        "physics_backend_simulations",
        "self_play_neural_network_inference",
        "neural_network_weight_updates",
        "rollout_candidate_and_feature_preparation",
        "training_cross_entropy_evaluation",
        "training_metric_inference",
        "training_data_preparation_and_metric_bookkeeping",
        "dataset_checkpoint_and_metadata_writes",
        "previous_data_retention_and_assembly",
        "initial_model_loading",
        "remaining_run_orchestration",
    ]
    display_labels = [name.replace("_", "\n") for name in timing_names]
    x = np.arange(len(timing_names))
    width = 0.38
    fig, (ax_time, ax_rate) = plt.subplots(2, 1, figsize=(11, 8.5))
    historical_times = [
        historical["timing_categories"].get(name, {}).get("seconds", 0.0)
        for name in timing_names
    ]
    current_times = [
        result["timing_categories"].get(name, {}).get("seconds", 0.0)
        for name in timing_names
    ]
    comparison_label = (
        "Prior · Dec 24" if "2026-12-24" in comparison_path.name
        else "Historical · Dec 20"
    )
    ax_time.bar(x - width / 2, historical_times, width, label=comparison_label, color="#9aa8b5")
    ax_time.bar(x + width / 2, current_times, width, label="Current rerun", color="#187a78")
    ax_time.set_xticks(x, display_labels, fontsize=7)
    ax_time.set_ylabel("Elapsed time (seconds)")
    ax_time.set_title("Self-play pipeline timing by category")
    ax_time.grid(axis="y", alpha=0.25)
    ax_time.legend(frameon=False)

    stages = ["exact_candidates", "robustness", "selected_rollout", "overall"]
    rates = {"prior": {}, "current": {}}
    for row in throughput_rows:
        rates[row["run"]][row["stage"]] = row["candidate_rows_per_physics_second"]
    sx = np.arange(len(stages))
    ax_rate.bar(
        sx - width / 2, [rates["prior"][s] for s in stages], width,
        label=comparison_label, color="#9aa8b5",
    )
    ax_rate.bar(
        sx + width / 2, [rates["current"][s] for s in stages], width,
        label="Current rerun", color="#187a78",
    )
    ax_rate.set_xticks(sx, [stage.replace("_", "\n") for stage in stages])
    ax_rate.set_ylabel("Candidate rows per physics-backend second")
    ax_rate.set_title("Candidate-row coverage per physics second")
    ax_rate.grid(axis="y", alpha=0.25)
    ax_rate.legend(frameon=False)
    fig.suptitle("Uncapped fused Numba · 20×20 throw grid · 1,000 games × 2 iterations")
    fig.tight_layout()
    fig.savefig(ASSETS / f"{stem}_comparison.png", dpi=160)
    plt.close(fig)

    print(json.dumps({
        "run_name": result["run_name"],
        "wall_seconds": result["wall_seconds"],
        "physics_simulations": result["physics_simulations"],
        "physics_calls": result["physics_calls"],
        "physics_seconds": result["timing_categories"][
            "physics_backend_simulations"
        ]["seconds"],
        "physics_sims_per_second": result["physics_sims_per_second"],
        "physics_calls_by_stage": result["physics_calls_by_stage"],
        "historical_comparison": result["historical_comparison"],
    }, indent=2))


if __name__ == "__main__":
    main()
