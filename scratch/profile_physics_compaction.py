"""Collect real training batches and compare physics active-row compaction."""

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
import state


def copy_states(sheets: state.SheetStates) -> state.SheetStates:
    return state.take_sheet_states(sheets, np.arange(sheets.x.shape[0]))


def states_equal(left: state.SheetStates, right: state.SheetStates) -> bool:
    return all(np.array_equal(a, b) for a, b in (
        (left.first_team, right.first_team), (left.x, right.x), (left.y, right.y),
        (left.rotation_directions, right.rotation_directions),
        (left.velocities.v, right.velocities.v),
        (left.velocities.theta, right.velocities.theta),
    ))


def main() -> None:
    output = REPO / "reports/worklogs/assets"
    captured: dict[int, state.SheetStates] = {}
    original_backend = physics.run_until_stopping
    call_number = 0

    def capture_backend(*, sheet_states, max_frame_time=np.inf):
        nonlocal call_number
        if call_number in (27, 28, 29):
            captured[call_number] = copy_states(sheet_states)
        call_number += 1
        return original_backend(sheet_states=sheet_states, max_frame_time=max_frame_time)

    training_started = perf_counter()
    physics.run_until_stopping = capture_backend
    try:
        with tempfile.TemporaryDirectory(prefix="curling-compact-profile-") as tmp:
            tmp_path = Path(tmp)
            config = self_play_training.SelfPlayConfig(
                start_turn=0, max_stones=10, num_stones_per_side=5,
                num_states=200, num_iterations=1, grid_size=(10, 10),
                halflife=5.0, hidden_layer_size=20, batch_size=100,
                training_iterations=10, learning_rate=0.5,
                robust_top_fraction=0.05, exploration_temperature=0.1,
                model_vs_greedy_game_fraction=0.3,
                model_vs_plain_greedy_game_fraction=0.1,
            )
            self_play_training.run_self_play(
                config=config,
                artifact_dir=tmp_path / "data",
                initial_model_path=REPO / "weights/self_play/back_to_beginning_sgreedy_v5_temp0p1/checkpoints/m_20.npz",
                initial_dataset_path=None,
                seed=7,
                weights_dir=tmp_path / "weights",
            )
    finally:
        physics.run_until_stopping = original_backend
    training_seconds = perf_counter() - training_started

    if set(captured) != {27, 28, 29}:
        raise RuntimeError(f"Expected final-turn physics batches at calls 27–29; captured {sorted(captured)} of {call_number} calls")
    workloads = {
        "exact_search": captured[27],
        "robustness": captured[28],
        "rollout": captured[29],
    }
    settings = [(1, 500), (2, 500), (5, 500), (10, 500),
                (5, 2000), (10, 2000), (5, 5000), (10, 5000)]
    timing_repeats = 3
    records: list[dict[str, object]] = []
    aggregates: dict[str, float] = {}

    baselines = {}
    for workload, source in workloads.items():
        samples = []
        result = None
        for _ in range(timing_repeats):
            trial = copy_states(source)
            started = perf_counter()
            result = original_backend(sheet_states=trial)
            samples.append(perf_counter() - started)
        baselines[workload] = result
        aggregates[workload] = float(np.median(samples))
        records.append({
            "workload": workload, "batch_sims": source.x.shape[0],
            "k": "baseline", "m": "baseline",
            "median_seconds": aggregates[workload], "speedup": 1.0,
            "compaction_events": 0, "compacted_sims": 0,
            "batch_rows_advanced": "baseline",
        })

    for k, m in settings:
        setting_total = 0.0
        baseline_total = 0.0
        for workload, source in workloads.items():
            samples = []
            sample_stats = None
            for _ in range(timing_repeats):
                trial = copy_states(source)
                started = perf_counter()
                result, stats = physics_numba_compact.run_until_stopping_compact(
                    sheet_states=trial, k=k, m=m, return_stats=True
                )
                samples.append(perf_counter() - started)
                sample_stats = stats
                if not states_equal(result, baselines[workload]):
                    raise AssertionError(
                        f"Physics state mismatch for (k,m)=({k},{m}) on {workload}"
                    )
            median_seconds = float(np.median(samples))
            base_seconds = aggregates[workload]
            setting_total += median_seconds
            baseline_total += base_seconds
            records.append({
                "workload": workload, "batch_sims": source.x.shape[0],
                "k": k, "m": m, "median_seconds": median_seconds,
                "speedup": base_seconds / median_seconds,
                "compaction_events": sample_stats.compactions,
                "compacted_sims": sample_stats.compacted_sims,
                "batch_rows_advanced": sample_stats.batch_rows_advanced,
            })
        records.append({
            "workload": "combined_three_batches",
            "batch_sims": sum(s.x.shape[0] for s in workloads.values()),
            "k": k, "m": m,
            "median_seconds": setting_total,
            "speedup": baseline_total / setting_total,
            "compaction_events": "",
            "compacted_sims": "",
            "batch_rows_advanced": "",
        })

    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "physics_compaction_profile_2026-12-20.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    combined = [r for r in records if r["workload"] == "combined_three_batches"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = [f"k={r['k']}, m={r['m']}" for r in combined]
    speedups = [float(r["speedup"]) for r in combined]
    colors = ["#187a78" if value == max(speedups) else "#6b8e9b" for value in speedups]
    ax.bar(labels, speedups, color=colors)
    ax.axhline(1.0, color="#444", linewidth=1, linestyle="--", label="existing backend")
    ax.set_ylabel("Speedup over existing backend (×)")
    ax.set_xlabel("Compaction check interval k and minimum batch size m")
    ax.set_title("Compaction settings on representative training physics batches")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "physics_compaction_profile_2026-12-20.png", dpi=160)
    plt.close(fig)

    summary = {
        "training_config": {
            "seed": 7, "states": config.num_states,
            "checkpoint_count": 1, "grid_size": list(config.grid_size),
            "training_epochs": config.training_iterations,
        },
        "batch_capture": "calls 27–29: final-turn exact-search, robustness, and rollout batches",
        "training_seconds_including_capture": round(training_seconds, 3),
        "timing_repeats": timing_repeats,
        "workloads": {name: int(sheets.x.shape[0]) for name, sheets in workloads.items()},
        "settings": [{"k": k, "m": m} for k, m in settings],
        "all_candidate_outputs_exactly_match_existing_backend": True,
        "combined_results": combined,
    }
    (output / "physics_compaction_profile_2026-12-20.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
