"""Paired full-checkpoint baseline versus active-row compaction benchmark."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import physics
import physics_numba_compact
import self_play_training


def make_config(num_states: int) -> self_play_training.SelfPlayConfig:
    return self_play_training.SelfPlayConfig(
        start_turn=0, max_stones=10, num_stones_per_side=5,
        num_states=num_states, num_iterations=1, grid_size=(10, 10),
        halflife=5.0, hidden_layer_size=20, batch_size=100,
        training_iterations=10, learning_rate=0.5,
        robust_top_fraction=0.05, exploration_temperature=0.1,
        model_vs_greedy_game_fraction=0.3,
        model_vs_plain_greedy_game_fraction=0.1,
    )


def compare_npz(left: Path, right: Path) -> bool:
    with np.load(left) as a, np.load(right) as b:
        return a.files == b.files and all(np.array_equal(a[key], b[key]) for key in a.files)


def run_variant(label: str, backend, root: Path, config, initial_model: Path):
    measured = {"calls": 0, "simulations": 0, "seconds": 0.0,
                "compactions": 0, "compacted_sims": 0}

    def timed_backend(*, sheet_states, max_frame_time=float("inf")):
        started = perf_counter()
        if label == "compaction_k5_m2000":
            result, stats = physics_numba_compact.run_until_stopping_compact(
                sheet_states=sheet_states, k=5, m=2000,
                max_frame_time=max_frame_time, return_stats=True,
            )
            measured["compactions"] += stats.compactions
            measured["compacted_sims"] += stats.compacted_sims
        else:
            result = backend(sheet_states=sheet_states, max_frame_time=max_frame_time)
        measured["seconds"] += perf_counter() - started
        measured["calls"] += 1
        measured["simulations"] += sheet_states.x.shape[0]
        return result

    artifact_dir = root / label / "data"
    weights_dir = root / label / "weights"
    start = perf_counter()
    physics.run_until_stopping = timed_backend
    try:
        self_play_training.run_self_play(
            config=config, artifact_dir=artifact_dir,
            initial_model_path=initial_model, initial_dataset_path=None,
            seed=42, weights_dir=weights_dir,
        )
    finally:
        physics.run_until_stopping = backend
    measured["checkpoint_seconds"] = perf_counter() - start
    measured["sims_per_second"] = measured["simulations"] / measured["seconds"]
    measured["artifact_dir"] = str(artifact_dir)
    measured["weights_dir"] = str(weights_dir)
    return measured


def main() -> None:
    num_states = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    if num_states <= 0:
        raise ValueError("num_states must be positive")
    config = make_config(num_states)
    original_backend = physics.run_until_stopping
    initial_model = REPO / "weights/self_play/back_to_beginning_sgreedy_v5_temp0p1/checkpoints/m_20.npz"
    with tempfile.TemporaryDirectory(prefix="curling-paired-compact-") as tmp:
        root = Path(tmp)
        baseline = run_variant("standard_backend", original_backend, root, config, initial_model)
        compact = run_variant("compaction_k5_m2000", original_backend, root, config, initial_model)
        exact_artifacts = all(
            compare_npz(root / "standard_backend/data" / filename,
                        root / "compaction_k5_m2000/data" / filename)
            for filename in ("D_1.npz", "X_1.npz")
        ) and compare_npz(
            root / "standard_backend/weights/checkpoints/m_1.npz",
            root / "compaction_k5_m2000/weights/checkpoints/m_1.npz",
        )
        expected_rows = 2810 * num_states
        expected_calls = 10 * (
            int(np.ceil(200 * num_states / 48000))
            + int(np.ceil(80 * num_states / 48000))
            + int(np.ceil(num_states / 48000))
        )
        if baseline["simulations"] != expected_rows or compact["simulations"] != expected_rows:
            raise AssertionError(f"paired runs did not simulate the expected {expected_rows:,} rows")
        if baseline["calls"] != expected_calls or compact["calls"] != expected_calls:
            raise AssertionError(f"paired runs did not make the expected {expected_calls} physics calls")
        if not exact_artifacts:
            raise AssertionError("paired generated datasets or checkpoint weights differ")

        prior_rows = list(csv.DictReader((
            REPO / "reports/worklogs/assets/self_play_batched_physics_2026-12-13.csv"
        ).open(newline="")))
        historical_seq = next(r for r in prior_rows if r["test"] == "previous_sequential_training_checkpoint")
        historical_batch = next(r for r in prior_rows if r["test"] == "batched_training_checkpoint")
        result = {
            "config": {"seed": 42, "states": num_states, "checkpoints": 1,
                       "grid_size": [10, 10], "training_epochs": 10},
            "paired_standard_backend_now": baseline,
            "paired_compaction_k5_m2000_now": compact,
            "paired_physics_speedup": compact["sims_per_second"] / baseline["sims_per_second"],
            "paired_physics_time_reduction_fraction": 1 - compact["seconds"] / baseline["seconds"],
            "generated_data_and_checkpoint_exactly_equal": exact_artifacts,
        }
        if num_states == 200:
            result["historical_dec13_sequential"] = {
                "physics_simulations": int(historical_seq["physics_rows"]),
                "physics_calls": int(historical_seq["physics_calls"]),
                "physics_seconds": float(historical_seq["physics_seconds"]),
                "sims_per_second": float(historical_seq["physics_sims_per_second"]),
                "checkpoint_seconds": float(historical_seq["checkpoint_seconds"]),
            }
            result["historical_dec13_batched"] = {
                "physics_simulations": int(historical_batch["physics_rows"]),
                "physics_calls": int(historical_batch["physics_calls"]),
                "physics_seconds": float(historical_batch["physics_seconds"]),
                "sims_per_second": float(historical_batch["physics_sims_per_second"]),
                "checkpoint_seconds": float(historical_batch["checkpoint_seconds"]),
            }
        baseline.pop("artifact_dir")
        baseline.pop("weights_dir")
        compact.pop("artifact_dir")
        compact.pop("weights_dir")

    out = REPO / f"reports/worklogs/assets/physics_compaction_paired_checkpoint_{num_states}states_2026-12-20.json"
    out.write_text(json.dumps(result, indent=2) + "\n")

    methods = []
    if num_states == 200:
        methods.extend([
            ("historical_dec13_sequential", "Sequential\nDec 13"),
            ("historical_dec13_batched", "Batched\nDec 13"),
        ])
    methods.extend([
        ("paired_standard_backend_now", "Standard\npaired"),
        ("paired_compaction_k5_m2000_now", "Compact\nk=5, m=2000"),
    ])
    rows = []
    for key, label in methods:
        values = result[key]
        rows.append({"method": label, **values})
    csv_out = out.with_suffix(".csv")
    with csv_out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    throughput = [float(result[key]["sims_per_second"]) for key, _ in methods]
    colors = (
        ["#9aa8b5", "#688a9a", "#557b86", "#187a78"]
        if num_states == 200 else ["#557b86", "#187a78"]
    )
    bars = ax.bar([label for _, label in methods], throughput, color=colors)
    ax.set_ylabel("Physics backend throughput (simulations/s)")
    ax.set_title(f"{num_states:,}-state paired full-checkpoint throughput")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.25)
    ax.bar_label(bars, labels=[f"{value / 1000:.1f}k" for value in throughput], padding=3)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=160)
    plt.close(fig)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
