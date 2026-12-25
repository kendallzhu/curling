"""Paired 96k-cap performance and exact-output check for production compaction."""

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
from deprecated import physics_numba
import self_play_training


def original_run_until_stopping(*, sheet_states, max_frame_time=float("inf")):
    physics_numba.separate_overlapping_stones(sheet_states)
    while np.max(sheet_states.velocities.v) > 0:
        _, sheet_states = physics_numba.run_to_next_collision_or_stop(
            sheet_states=sheet_states, max_frame_time=max_frame_time
        )
    return sheet_states


def npz_equal(left: Path, right: Path) -> bool:
    with np.load(left) as a, np.load(right) as b:
        return a.files == b.files and all(np.array_equal(a[key], b[key]) for key in a.files)


def run_variant(label, backend, root, config, initial_model):
    totals = {"calls": 0, "simulations": 0, "physics_seconds": 0.0}

    def timed_backend(*, sheet_states, max_frame_time=float("inf")):
        started = perf_counter()
        result = backend(sheet_states=sheet_states, max_frame_time=max_frame_time)
        totals["physics_seconds"] += perf_counter() - started
        totals["calls"] += 1
        totals["simulations"] += sheet_states.x.shape[0]
        return result

    artifact_dir = root / label / "data"
    weights_dir = root / label / "weights"
    started = perf_counter()
    physics.run_until_stopping = timed_backend
    try:
        self_play_training.run_self_play(
            config=config, artifact_dir=artifact_dir,
            initial_model_path=initial_model, initial_dataset_path=None,
            seed=42, weights_dir=weights_dir,
        )
    finally:
        physics.run_until_stopping = physics_numba.run_until_stopping
    totals["checkpoint_seconds"] = perf_counter() - started
    totals["sims_per_second"] = totals["simulations"] / totals["physics_seconds"]
    return totals


def main():
    config = self_play_training.SelfPlayConfig(
        start_turn=0, max_stones=10, num_stones_per_side=5,
        num_states=1000, num_iterations=1, grid_size=(10, 10),
        halflife=5.0, hidden_layer_size=20, batch_size=100,
        training_iterations=10, learning_rate=0.5,
        robust_top_fraction=0.05, exploration_temperature=0.1,
        model_vs_greedy_game_fraction=0.3,
        model_vs_plain_greedy_game_fraction=0.1,
    )
    if self_play_training._SELF_PLAY_PHYSICS_BATCH_ROWS != 96_000:
        raise AssertionError("this verification is configured for the 96k production cap")
    initial_model = REPO / "weights/self_play/back_to_beginning_sgreedy_v5_temp0p1/checkpoints/m_20.npz"
    production_backend = physics_numba.run_until_stopping
    with tempfile.TemporaryDirectory(prefix="curling-production-compact-") as tmp:
        root = Path(tmp)
        baseline = run_variant(
            "original_loop", original_run_until_stopping, root, config, initial_model
        )
        compact = run_variant(
            "production_compaction", production_backend, root, config, initial_model
        )
        artifact_equal = all(
            npz_equal(root / "original_loop/data" / name,
                      root / "production_compaction/data" / name)
            for name in ("D_1.npz", "X_1.npz")
        ) and npz_equal(
            root / "original_loop/weights/checkpoints/m_1.npz",
            root / "production_compaction/weights/checkpoints/m_1.npz",
        )
        expected_sims = 2_810_000
        for label, result in (("original", baseline), ("production", compact)):
            if result["simulations"] != expected_sims:
                raise AssertionError(f"{label} run had unexpected sims/calls: {result}")
        if baseline["calls"] != compact["calls"]:
            raise AssertionError(
                f"baseline and production runs had different call counts: "
                f"{baseline['calls']} vs {compact['calls']}"
            )
        if not artifact_equal:
            raise AssertionError("training datasets or checkpoint weights differ")
        result = {
            "config": {"seed": 42, "states": 1000, "checkpoints": 1,
                       "grid_size": [10, 10], "training_epochs": 10,
                       "physics_batch_cap_rows": self_play_training._SELF_PLAY_PHYSICS_BATCH_ROWS},
            "original_loop": baseline,
            "production_compaction_k5_m2000": compact,
            "physics_speedup": compact["sims_per_second"] / baseline["sims_per_second"],
            "physics_time_reduction_fraction": 1 - compact["physics_seconds"] / baseline["physics_seconds"],
            "training_data_and_checkpoint_exactly_equal": artifact_equal,
        }
    output = REPO / "reports/worklogs/assets/production_compaction_verification_1000states_96k_2026-12-20.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    with output.with_suffix(".csv").open("w", newline="") as f:
        fields = ["method", "physics_simulations", "physics_calls", "physics_seconds",
                  "sims_per_second", "checkpoint_seconds"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for label, values in (("original loop", baseline), ("production compaction", compact)):
            writer.writerow({
                "method": label, "physics_simulations": values["simulations"],
                "physics_calls": values["calls"], "physics_seconds": values["physics_seconds"],
                "sims_per_second": values["sims_per_second"],
                "checkpoint_seconds": values["checkpoint_seconds"],
            })
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    labels = ["Original loop", "Production compaction\n(k=5, m=2000), 96k cap"]
    throughput = [baseline["sims_per_second"], compact["sims_per_second"]]
    bars = ax.bar(labels, throughput, color=["#688a9a", "#187a78"])
    ax.set_ylabel("Physics backend throughput (simulations/s)")
    ax.set_title("Paired 1,000-state checkpoint, seed 42, 96k cap")
    ax.grid(axis="y", alpha=0.25)
    ax.bar_label(bars, labels=[f"{value / 1000:.1f}k sims/s" for value in throughput], padding=3)
    fig.tight_layout()
    fig.savefig(output.with_suffix(".png"), dpi=160)
    plt.close(fig)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
