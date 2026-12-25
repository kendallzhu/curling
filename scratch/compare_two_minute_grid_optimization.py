"""Compare the two-minute self-play profile before and after grid physics."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

ASSETS = repo_root / "reports/worklogs/assets"
BEFORE = ASSETS / (
    "self_play_fused_uncapped_20x20_1000games_2iters_2026-12-24_rerun.json"
)
AFTER = ASSETS / (
    "self_play_fused_uncapped_20x20_1000games_2iters_2026-12-24_grid_optimized.json"
)
STEM = "self_play_two_minute_grid_optimization_2026-12-24"


def main():
    before = json.loads(BEFORE.read_text())
    after = json.loads(AFTER.read_text())
    for key in ("physics_simulations", "physics_calls", "config", "iterations"):
        if before[key] != after[key]:
            raise AssertionError(f"pre- and post-optimization {key} differ")

    timing_categories = (
        "wall_seconds",
        "physics_backend_simulations",
        "self_play_neural_network_inference",
        "neural_network_weight_updates",
        "rollout_candidate_and_feature_preparation",
        "training_cross_entropy_evaluation",
        "training_metric_inference",
        "training_data_preparation_and_metric_bookkeeping",
        "dataset_checkpoint_and_metadata_writes",
        "previous_data_retention_and_assembly",
        "remaining_run_orchestration",
    )
    category_rows = []
    for category in timing_categories:
        for run, result in (("before", before), ("grid_optimized", after)):
            seconds = (
                result["wall_seconds"]
                if category == "wall_seconds"
                else result["timing_categories"][category]["seconds"]
            )
            category_rows.append(
                {"run": run, "category": category, "seconds": seconds}
            )

    stage_rows = []
    for run, result in (("before", before), ("grid_optimized", after)):
        for stage, data in result["physics_calls_by_stage"].items():
            stage_rows.append(
                {
                    "run": run,
                    "stage": stage,
                    "simulations": data["rows"],
                    "physics_seconds": data["seconds"],
                    "simulations_per_second": data["sims_per_second"],
                }
            )
        stage_rows.append(
            {
                "run": run,
                "stage": "overall",
                "simulations": result["physics_simulations"],
                "physics_seconds": result["timing_categories"][
                    "physics_backend_simulations"
                ]["seconds"],
                "simulations_per_second": result["physics_sims_per_second"],
            }
        )

    with (ASSETS / f"{STEM}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=category_rows[0].keys())
        writer.writeheader()
        writer.writerows(category_rows)
    with (ASSETS / f"{STEM}_physics_stages.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=stage_rows[0].keys())
        writer.writeheader()
        writer.writerows(stage_rows)

    import matplotlib.pyplot as plt

    labels = ["Pre-optimization", "Collision-aware grid"]
    colors = ("#9aa8b5", "#187a78")
    figure, (time_axis, rate_axis) = plt.subplots(
        1, 2, figsize=(10, 4.3), constrained_layout=True
    )
    category_pairs = (
        ("Run wall time", "wall_seconds"),
        ("Physics backend time", "physics_backend_simulations"),
    )
    x = np.arange(len(category_pairs))
    width = 0.34
    for run_index, (run, result) in enumerate((("before", before), ("grid_optimized", after))):
        values = [
            result["wall_seconds"]
            if category == "wall_seconds"
            else result["timing_categories"][category]["seconds"]
            for _, category in category_pairs
        ]
        bars = time_axis.bar(
            x + (run_index - 0.5) * width,
            values,
            width,
            label=labels[run_index],
            color=colors[run_index],
        )
        time_axis.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    time_axis.set_xticks(x, [name for name, _ in category_pairs])
    time_axis.set_ylabel("Elapsed time (seconds)")
    time_axis.set_title("Total and physics time")
    time_axis.legend(frameon=False, fontsize=8)

    stages = ("exact_candidates", "robustness", "selected_rollout", "overall")
    x = np.arange(len(stages))
    for run_index, run in enumerate(("before", "grid_optimized")):
        stage_data = {row["stage"]: row for row in stage_rows if row["run"] == run}
        values = [stage_data[stage]["simulations_per_second"] / 1000 for stage in stages]
        bars = rate_axis.bar(
            x + (run_index - 0.5) * width,
            values,
            width,
            label=labels[run_index],
            color=colors[run_index],
        )
        rate_axis.bar_label(bars, fmt="%.0f", fontsize=8, padding=2)
    rate_axis.set_xticks(x, [stage.replace("_", "\n") for stage in stages])
    rate_axis.set_ylabel("Physics throughput (thousand simulations/second)")
    rate_axis.set_title("Physics throughput by stage")
    rate_axis.legend(frameon=False, fontsize=8)
    figure.suptitle(
        "1,000 games × 2 iterations · 20×20 grid · 22.436m physics rows"
    )
    figure.savefig(ASSETS / f"{STEM}.png", dpi=160)
    plt.close(figure)

    iteration_results_match = before["iterations"] == after["iterations"]
    if not iteration_results_match:
        raise AssertionError("training row counts or cross-entropy changed")
    print(
        json.dumps(
            {
                "before_wall_seconds": before["wall_seconds"],
                "optimized_wall_seconds": after["wall_seconds"],
                "wall_time_reduction_fraction": 1
                - after["wall_seconds"] / before["wall_seconds"],
                "before_physics_seconds": before["timing_categories"][
                    "physics_backend_simulations"
                ]["seconds"],
                "optimized_physics_seconds": after["timing_categories"][
                    "physics_backend_simulations"
                ]["seconds"],
                "before_physics_sims_per_second": before["physics_sims_per_second"],
                "optimized_physics_sims_per_second": after[
                    "physics_sims_per_second"
                ],
                "physics_simulations": after["physics_simulations"],
                "physics_calls": after["physics_calls"],
                "iterations_match": iteration_results_match,
                "iteration_metrics": after["iterations"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
