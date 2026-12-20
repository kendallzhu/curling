"""Measure an extra step-1 compaction before the regular k=5 cadence."""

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


def clone(sheets):
    return state.take_sheet_states(sheets, np.arange(sheets.x.shape[0]))


def equal(a, b):
    return all(np.array_equal(x, y) for x, y in (
        (a.first_team, b.first_team), (a.x, b.x), (a.y, b.y),
        (a.rotation_directions, b.rotation_directions),
        (a.velocities.v, b.velocities.v), (a.velocities.theta, b.velocities.theta),
    ))


def capture_batches():
    rows = {}
    original = physics.run_until_stopping
    call = 0

    def capture(*, sheet_states, max_frame_time=float("inf")):
        nonlocal call
        if call in (27, 28, 29):
            rows[call] = clone(sheet_states)
        call += 1
        return original(sheet_states=sheet_states, max_frame_time=max_frame_time)

    physics.run_until_stopping = capture
    try:
        with tempfile.TemporaryDirectory(prefix="curling-first-compact-") as tmp:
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
    if set(rows) != {27, 28, 29}:
        raise RuntimeError(f"expected calls 27–29, captured {sorted(rows)}")

    output = {}
    first_step_finished = {}
    for name, index in (("exact_search", 27), ("robustness", 28), ("rollout", 29)):
        source = rows[index]
        probe = clone(source)
        _, probe = physics.run_to_next_collision_or_stop(
            sheet_states=probe, max_frame_time=float("inf")
        )
        done = np.max(probe.velocities.v, axis=1) == 0
        first_step_finished[name] = float(np.mean(done))
        output[name] = state.tile_sheet_states(source, 5)
    return output, first_step_finished


def replay(source, mode, repeats=3):
    cap = 48_000
    elapsed_samples = []
    compaction_samples = []
    calls = 0
    compactions = 0
    compacted = 0
    reference = None
    for _ in range(repeats):
        pieces = []
        elapsed = 0.0
        compact_time = 0.0
        calls = 0
        for start in range(0, source.x.shape[0], cap):
            stop = min(start + cap, source.x.shape[0])
            part = state.take_sheet_states(source, np.arange(start, stop))
            started = perf_counter()
            if mode == "standard":
                result = physics.run_until_stopping(sheet_states=part)
            else:
                result, stats = physics_numba_compact.run_until_stopping_compact(
                    sheet_states=part, k=5, m=2000,
                    compact_after_first_step=(mode == "first_step_then_k5"),
                    return_stats=True,
                )
                compact_time += stats.compaction_seconds
                compactions += stats.compactions
                compacted += stats.compacted_sims
            elapsed += perf_counter() - started
            pieces.append(result)
            calls += 1
        output = state.concat(pieces)
        if reference is None:
            reference = output
        elif not equal(output, reference):
            raise AssertionError(f"non-deterministic output for {mode}")
        elapsed_samples.append(elapsed)
        compaction_samples.append(compact_time)
    return {
        "median_seconds": float(np.median(elapsed_samples)),
        "compaction_seconds": float(np.median(compaction_samples)),
        "calls": calls,
        "compactions_per_replay": compactions // repeats,
        "compacted_sims_per_replay": compacted // repeats,
        "output": reference,
    }


def main():
    workloads, first_step_finished = capture_batches()
    records = []
    totals = {mode: {"seconds": 0.0, "compaction_seconds": 0.0, "calls": 0}
              for mode in ("standard", "k5", "first_step_then_k5")}
    for name, source in workloads.items():
        standard = replay(source, "standard")
        k5 = replay(source, "k5")
        first = replay(source, "first_step_then_k5")
        if not equal(standard["output"], k5["output"]) or not equal(standard["output"], first["output"]):
            raise AssertionError(f"physics output differs on {name}")
        for mode, result in (("standard", standard), ("k5", k5), ("first_step_then_k5", first)):
            totals[mode]["seconds"] += result["median_seconds"]
            totals[mode]["compaction_seconds"] += result["compaction_seconds"]
            totals[mode]["calls"] += result["calls"]
            records.append({
                "workload": name, "sims": source.x.shape[0],
                "step1_finished_fraction": first_step_finished[name],
                "mode": mode, "median_seconds": result["median_seconds"],
                "compaction_seconds": result["compaction_seconds"],
                "calls": result["calls"],
                "compactions_per_replay": result.get("compactions_per_replay", 0),
                "compacted_sims_per_replay": result.get("compacted_sims_per_replay", 0),
            })
    for mode, summary in totals.items():
        summary["speedup_vs_standard"] = totals["standard"]["seconds"] / summary["seconds"]
        summary["compaction_fraction"] = (
            summary["compaction_seconds"] / summary["seconds"] if summary["seconds"] else 0
        )
    for record in records:
        record["speedup_vs_standard"] = ""
        record["compaction_fraction"] = ""
    for mode, summary in totals.items():
        records.append({
            "workload": "combined_three_batches", "sims": 281000,
            "step1_finished_fraction": "varies by batch",
            "mode": mode, "median_seconds": summary["seconds"],
            "compaction_seconds": summary["compaction_seconds"],
            "calls": summary["calls"],
            "compactions_per_replay": "", "compacted_sims_per_replay": "",
            "speedup_vs_standard": summary["speedup_vs_standard"],
            "compaction_fraction": summary["compaction_fraction"],
        })
    out = REPO / "reports/worklogs/assets/physics_first_step_compaction_1000_games_2026-12-20.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = {
        "batch_cap_rows": 48000,
        "k": 5,
        "m": 2000,
        "workload_sims": {name: sheets.x.shape[0] for name, sheets in workloads.items()},
        "first_step_finished_fraction": first_step_finished,
        "combined": totals,
        "all_outputs_exactly_match": True,
    }
    (out.with_suffix(".json")).write_text(json.dumps(summary, indent=2) + "\n")
    modes = ["standard", "k5", "first_step_then_k5"]
    fig, (ax_time, ax_compact) = plt.subplots(1, 2, figsize=(10, 4.5))
    labels = ["Standard", "Every 5 steps", "Step 1, then every 5"]
    times = [totals[mode]["seconds"] for mode in modes]
    bars = ax_time.bar(labels, times, color=["#688a9a", "#187a78", "#69a9a0"])
    ax_time.set_ylabel("Combined replay time (s)")
    ax_time.set_title("Same 1,000-game-sized batches")
    ax_time.bar_label(bars, labels=[f"{value:.2f}s" for value in times], padding=3)
    ax_time.tick_params(axis="x", rotation=12)
    ax_time.grid(axis="y", alpha=0.2)
    overhead = [totals[mode]["compaction_seconds"] for mode in modes]
    bars2 = ax_compact.bar(labels, overhead, color=["#688a9a", "#187a78", "#69a9a0"])
    ax_compact.set_ylabel("Measured compaction work (s)")
    ax_compact.set_title("Compaction bookkeeping cost")
    ax_compact.bar_label(bars2, labels=[f"{value:.3f}s" for value in overhead], padding=3)
    ax_compact.tick_params(axis="x", rotation=12)
    ax_compact.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=160)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
