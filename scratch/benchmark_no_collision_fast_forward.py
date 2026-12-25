"""Uninstrumented paired checkpoint benchmark for no-collision fast-forward."""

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
import scratch.physics_numba_fast_forward as physics_numba_fast_forward
import self_play_training


def _npz_equal(left: Path, right: Path) -> bool:
    with np.load(left) as a, np.load(right) as b:
        return a.files == b.files and all(np.array_equal(a[key], b[key]) for key in a.files)


def _run_variant(label: str, fast_forward: bool, root: Path, config, initial_model):
    totals = {"calls": 0, "simulations": 0, "physics_seconds": 0.0}

    def timed_backend(*, sheet_states, max_frame_time=float("inf")):
        started = perf_counter()
        if fast_forward:
            result = physics_numba_fast_forward.run_until_stopping(
                sheet_states=sheet_states,
                max_frame_time=max_frame_time,
                _fast_forward_no_collision=True,
            )
        else:
            result = physics_numba.run_until_stopping(
                sheet_states=sheet_states, max_frame_time=max_frame_time
            )
        totals["physics_seconds"] += perf_counter() - started
        totals["calls"] += 1
        totals["simulations"] += sheet_states.x.shape[0]
        return result

    started = perf_counter()
    physics.run_until_stopping = timed_backend
    try:
        self_play_training.run_self_play(
            config=config,
            artifact_dir=root / label / "data",
            initial_model_path=initial_model,
            initial_dataset_path=None,
            seed=42,
            weights_dir=root / label / "weights",
        )
    finally:
        physics.run_until_stopping = physics_numba.run_until_stopping
    totals["checkpoint_seconds"] = perf_counter() - started
    totals["sims_per_second"] = totals["simulations"] / totals["physics_seconds"]
    return totals


def main():
    if self_play_training._SELF_PLAY_PHYSICS_BATCH_ROWS != 96_000:
        raise AssertionError("benchmark expects the production 96k physics cap")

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
    initial_model = (
        REPO / "weights/self_play/back_to_beginning_sgreedy_v5_temp0p1/checkpoints/m_20.npz"
    )
    proof_warmup = np.zeros((1, 2), dtype=np.float64)
    physics_numba_fast_forward._can_prove_no_collision_before_stopping(
        proof_warmup, proof_warmup, proof_warmup
    )
    with tempfile.TemporaryDirectory(prefix="curling-fast-forward-no-capture-") as tmp:
        root = Path(tmp)
        compact = _run_variant("compaction_only", False, root, config, initial_model)
        fast_forward = _run_variant("compaction_fast_forward", True, root, config, initial_model)
        equal = {
            "training_data": _npz_equal(
                root / "compaction_only/data/D_1.npz",
                root / "compaction_fast_forward/data/D_1.npz",
            ),
            "training_inputs": _npz_equal(
                root / "compaction_only/data/X_1.npz",
                root / "compaction_fast_forward/data/X_1.npz",
            ),
            "checkpoint_weights": _npz_equal(
                root / "compaction_only/weights/checkpoints/m_1.npz",
                root / "compaction_fast_forward/weights/checkpoints/m_1.npz",
            ),
        }
        equal["all_training_artifacts"] = all(equal.values())

    if compact["simulations"] != 2_810_000 or fast_forward["simulations"] != 2_810_000:
        raise AssertionError(f"unexpected simulation counts: {compact}, {fast_forward}")
    if compact["calls"] != 50 or fast_forward["calls"] != 50:
        raise AssertionError(f"unexpected physics call counts: {compact}, {fast_forward}")

    result = {
        "config": {
            "seed": 42,
            "states": 1000,
            "checkpoints": 1,
            "grid_size": [10, 10],
            "training_epochs": 10,
            "physics_batch_cap_rows": 96_000,
            "state_capture": False,
        },
        "compaction_only": compact,
        "compaction_plus_fast_forward": fast_forward,
        "physics_speedup": fast_forward["sims_per_second"] / compact["sims_per_second"],
        "physics_time_reduction_fraction": 1 - fast_forward["physics_seconds"] / compact["physics_seconds"],
        "training_artifacts_exactly_equal": equal,
    }

    output = REPO / "reports/worklogs/assets/physics_no_collision_fast_forward_uncaptured_1000states_96k_2026-12-20.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    with output.with_suffix(".csv").open("w", newline="") as f:
        fields = [
            "method",
            "physics_simulations",
            "physics_calls",
            "physics_seconds",
            "sims_per_second",
            "checkpoint_seconds",
            "training_artifacts_exactly_equal",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for label, values in (
            ("compaction only", compact),
            ("compaction plus no-collision fast-forward", fast_forward),
        ):
            writer.writerow({
                "method": label,
                "physics_simulations": values["simulations"],
                "physics_calls": values["calls"],
                "physics_seconds": values["physics_seconds"],
                "sims_per_second": values["sims_per_second"],
                "checkpoint_seconds": values["checkpoint_seconds"],
                "training_artifacts_exactly_equal": equal["all_training_artifacts"],
            })

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    labels = ["Compaction only", "Compaction +\nfast-forward"]
    throughput = [compact["sims_per_second"], fast_forward["sims_per_second"]]
    bars = ax.bar(labels, throughput, color=["#4f8e9b", "#187a78"])
    ax.set_ylabel("Physics backend throughput (simulations/s)")
    ax.set_title("Uninstrumented paired checkpoint, seed 42, 96k cap")
    ax.grid(axis="y", alpha=0.25)
    ax.bar_label(bars, labels=[f"{value / 1000:.1f}k sims/s" for value in throughput], padding=3)
    fig.tight_layout()
    fig.savefig(output.with_suffix(".png"), dpi=160)
    plt.close(fig)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
