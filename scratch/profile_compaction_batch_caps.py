"""Replay 1k-game-sized batches with different backend row caps."""

from __future__ import annotations

import csv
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


def capture_final_turn_batches() -> dict[str, state.SheetStates]:
    captured: dict[int, state.SheetStates] = {}
    original = physics.run_until_stopping
    call_number = 0

    def capture(*, sheet_states, max_frame_time=float("inf")):
        nonlocal call_number
        if call_number in (27, 28, 29):
            captured[call_number] = copy_states(sheet_states)
        call_number += 1
        return original(sheet_states=sheet_states, max_frame_time=max_frame_time)

    physics.run_until_stopping = capture
    try:
        with tempfile.TemporaryDirectory(prefix="curling-cap-sample-") as tmp:
            temp = Path(tmp)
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
                config=config, artifact_dir=temp / "data",
                initial_model_path=REPO / "weights/self_play/back_to_beginning_sgreedy_v5_temp0p1/checkpoints/m_20.npz",
                initial_dataset_path=None, seed=42, weights_dir=temp / "weights",
            )
    finally:
        physics.run_until_stopping = original
    if set(captured) != {27, 28, 29}:
        raise RuntimeError(f"expected calls 27–29, saw {sorted(captured)} of {call_number}")
    return {
        "exact_search": state.tile_sheet_states(captured[27], 5),
        "robustness": state.tile_sheet_states(captured[28], 5),
        "rollout": state.tile_sheet_states(captured[29], 5),
    }


def run_split(source, cap: int | None, compact: bool, repeats: int = 2):
    limit = source.x.shape[0] if cap is None else cap
    times = []
    compact_times = []
    calls = 0
    compacted = 0
    baseline_output = None
    for _ in range(repeats):
        pieces = []
        calls = 0
        compact_time = 0.0
        started = perf_counter()
        for start in range(0, source.x.shape[0], limit):
            stop = min(start + limit, source.x.shape[0])
            trial = state.take_sheet_states(source, np.arange(start, stop))
            if compact:
                result, stats = physics_numba_compact.run_until_stopping_compact(
                    sheet_states=trial, k=5, m=2000, return_stats=True
                )
                compact_time += stats.compaction_seconds
                compacted += stats.compacted_sims
            else:
                result = physics.run_until_stopping(sheet_states=trial)
            pieces.append(result)
            calls += 1
        elapsed = perf_counter() - started
        output = state.concat(pieces)
        if baseline_output is None:
            baseline_output = output
        elif not states_equal(output, baseline_output):
            raise AssertionError("repeated cap run produced a different state")
        times.append(elapsed)
        compact_times.append(compact_time)
    return {
        "median_seconds": float(np.median(times)),
        "compaction_seconds": float(np.median(compact_times)),
        "compaction_fraction": float(np.median(compact_times) / np.median(times)) if compact else 0.0,
        "calls_per_replay": calls,
        "compacted_sims_per_replay": compacted // repeats,
        "output": baseline_output,
    }


def main() -> None:
    workloads = capture_final_turn_batches()
    caps: list[int | None] = [48_000, 64_000, 96_000, 128_000, None]
    records = []
    for cap in caps:
        for workload, source in workloads.items():
            baseline = run_split(source, cap, compact=False)
            compact = run_split(source, cap, compact=True)
            if not states_equal(baseline["output"], compact["output"]):
                raise AssertionError(f"standard/compact mismatch: {workload}, cap={cap}")
            records.append({
                "workload": workload,
                "batch_sims": source.x.shape[0],
                "cap_rows": "none" if cap is None else cap,
                "standard_calls": baseline["calls_per_replay"],
                "compact_calls": compact["calls_per_replay"],
                "standard_seconds": baseline["median_seconds"],
                "compact_seconds": compact["median_seconds"],
                "speedup": baseline["median_seconds"] / compact["median_seconds"],
                "compaction_seconds": compact["compaction_seconds"],
                "compaction_fraction": compact["compaction_fraction"],
                "compacted_sims": compact["compacted_sims_per_replay"],
            })
    out = REPO / "reports/worklogs/assets/physics_compaction_caps_1000_games_2026-12-20.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    caps_order = ["48000", "64000", "96000", "128000", "none"]
    standard = []
    compact = []
    compaction_fraction = []
    call_counts = []
    for cap_label in caps_order:
        rows = [r for r in records if str(r["cap_rows"]) == cap_label]
        standard.append(sum(float(r["standard_seconds"]) for r in rows))
        compact.append(sum(float(r["compact_seconds"]) for r in rows))
        compaction_fraction.append(
            100 * sum(float(r["compaction_seconds"]) for r in rows)
            / sum(float(r["compact_seconds"]) for r in rows)
        )
        call_counts.append(sum(int(r["compact_calls"]) for r in rows))
    labels = ["48k", "64k", "96k", "128k", "No cap"]
    x = np.arange(len(labels))
    width = 0.36
    fig, (ax_time, ax_overhead) = plt.subplots(1, 2, figsize=(12, 4.6))
    ax_time.bar(x - width / 2, standard, width, label="Standard", color="#688a9a")
    bars = ax_time.bar(x + width / 2, compact, width, label="Compact k=5, m=2000", color="#187a78")
    ax_time.set_xticks(x, labels)
    ax_time.set_ylabel("Seconds for exact + robust + rollout batches (s)")
    ax_time.set_xlabel("Maximum physics batch rows per call")
    ax_time.set_title("Paired replay time by cap")
    ax_time.bar_label(bars, labels=[f"{count} calls" for count in call_counts], padding=3, fontsize=8)
    ax_time.legend(fontsize=8)
    ax_time.grid(axis="y", alpha=0.2)
    ax_overhead.bar(labels, compaction_fraction, color="#187a78")
    ax_overhead.set_ylabel("Measured compaction work (% of compact time)")
    ax_overhead.set_xlabel("Maximum physics batch rows per call")
    ax_overhead.set_title("Compaction bookkeeping share")
    ax_overhead.grid(axis="y", alpha=0.2)
    fig.suptitle("1,000-game-sized replay of final-turn training batches")
    fig.tight_layout()
    fig.savefig(REPO / "reports/worklogs/assets/physics_compaction_caps_1000_games_2026-12-20.png", dpi=160)
    plt.close(fig)
    print(f"wrote {len(records)} workload/cap rows to {out}")
    for record in records:
        print(record)


if __name__ == "__main__":
    main()
