"""Compare a full training checkpoint with the experimental compact runner."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import physics
import physics_numba_compact
import self_play_training


def main() -> None:
    prior_path = REPO / "reports/worklogs/assets/self_play_batched_physics_2026-12-13.csv"
    with prior_path.open(newline="") as f:
        prior = next(
            row for row in csv.DictReader(f)
            if row["test"] == "batched_training_checkpoint"
        )

    original_backend = physics.run_until_stopping
    measured = {"calls": 0, "simulations": 0, "seconds": 0.0,
                "compactions": 0, "compacted_sims": 0}

    def compact_backend(*, sheet_states, max_frame_time=float("inf")):
        started = perf_counter()
        result, stats = physics_numba_compact.run_until_stopping_compact(
            sheet_states=sheet_states, k=5, m=2000,
            max_frame_time=max_frame_time, return_stats=True,
        )
        measured["seconds"] += perf_counter() - started
        measured["calls"] += 1
        measured["simulations"] += sheet_states.x.shape[0]
        measured["compactions"] += stats.compactions
        measured["compacted_sims"] += stats.compacted_sims
        return result

    config = self_play_training.SelfPlayConfig(
        start_turn=0, max_stones=10, num_stones_per_side=5,
        num_states=200, num_iterations=1, grid_size=(10, 10),
        halflife=5.0, hidden_layer_size=20, batch_size=100,
        training_iterations=10, learning_rate=0.5,
        robust_top_fraction=0.05, exploration_temperature=0.1,
        model_vs_greedy_game_fraction=0.3,
        model_vs_plain_greedy_game_fraction=0.1,
    )
    initial_model = REPO / "weights/self_play/back_to_beginning_sgreedy_v5_temp0p1/checkpoints/m_20.npz"
    started = perf_counter()
    physics.run_until_stopping = compact_backend
    try:
        with tempfile.TemporaryDirectory(prefix="curling-compact-throughput-") as tmp:
            tmp_path = Path(tmp)
            self_play_training.run_self_play(
                config=config, artifact_dir=tmp_path / "data",
                initial_model_path=initial_model, initial_dataset_path=None,
                seed=42, weights_dir=tmp_path / "weights",
            )
    finally:
        physics.run_until_stopping = original_backend
    checkpoint_seconds = perf_counter() - started

    expected_rows = int(prior["physics_rows"])
    if measured["simulations"] != expected_rows:
        raise AssertionError(
            f"Expected {expected_rows} physics rows, got {measured['simulations']}"
        )
    if measured["calls"] != 30:
        raise AssertionError(f"Expected 30 physics calls, got {measured['calls']}")

    before = {
        "method": "batched backend (2026-12-13)",
        "physics_simulations": int(prior["physics_rows"]),
        "physics_calls": int(prior["physics_calls"]),
        "physics_seconds": float(prior["physics_seconds"]),
        "sims_per_second": float(prior["physics_sims_per_second"]),
        "checkpoint_seconds": float(prior["checkpoint_seconds"]),
    }
    after = {
        "method": "compaction (k=5, m=2000)",
        "physics_simulations": measured["simulations"],
        "physics_calls": measured["calls"],
        "physics_seconds": measured["seconds"],
        "sims_per_second": measured["simulations"] / measured["seconds"],
        "checkpoint_seconds": checkpoint_seconds,
        "compaction_events": measured["compactions"],
        "compacted_sims": measured["compacted_sims"],
    }
    summary = {
        "training_config": {
            "seed": 42, "states": 200, "checkpoints": 1,
            "grid_size": [10, 10], "training_epochs": 10,
            "safe_greedy_fraction": 0.3, "plain_greedy_fraction": 0.1,
        },
        "before": before,
        "after": after,
        "throughput_speedup": after["sims_per_second"] / before["sims_per_second"],
        "physics_time_reduction_fraction": 1 - after["physics_seconds"] / before["physics_seconds"],
        "note": "Prior timing is the recorded 2026-12-13 seed-42 batched checkpoint; after timing reruns a same-size checkpoint with the compact backend.",
    }

    output = REPO / "reports/worklogs/assets"
    json_path = output / "physics_compaction_full_checkpoint_2026-12-20.json"
    csv_path = output / "physics_compaction_full_checkpoint_2026-12-20.csv"
    json_path.write_text(json.dumps(summary, indent=2) + "\n")
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(before))
        writer.writeheader()
        writer.writerow(before)
        writer.writerow({key: after.get(key, "") for key in before})

    history = list(csv.DictReader(prior_path.open(newline="")))
    sequential = next(
        row for row in history
        if row["test"] == "previous_sequential_training_checkpoint"
    )
    labels = ["Sequential\n(Dec 13)", "Batched\n(Dec 13)", "Compaction\n(k=5, m=2000)"]
    throughputs = [
        float(sequential["physics_sims_per_second"]),
        before["sims_per_second"], after["sims_per_second"],
    ]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.bar(labels, throughputs, color=["#9aa8b5", "#688a9a", "#187a78"])
    ax.set_ylabel("Physics backend throughput (simulations/s)")
    ax.set_title("Throughput in the 200-state, one-checkpoint training example")
    ax.grid(axis="y", alpha=0.25)
    ax.bar_label(bars, labels=[f"{value / 1000:.1f}k" for value in throughputs], padding=3)
    fig.tight_layout()
    fig.savefig(output / "physics_compaction_full_checkpoint_2026-12-20.png", dpi=160)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
