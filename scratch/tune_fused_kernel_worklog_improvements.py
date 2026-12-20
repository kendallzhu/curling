"""Compare the fused Numba backend with production on a full checkpoint.

The first pair of runs measures throughput without state capture. A separate
production run captures each physics call's input and output; the fused backend
then replays those exact inputs for an all-state correctness comparison.
"""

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
import physics_numba
import physics_numba_fused
import self_play_training
from state import SheetStates, Velocities


def _state_arrays(sheet_states):
    return {
        "first_team": sheet_states.first_team,
        "x": sheet_states.x,
        "y": sheet_states.y,
        "rotation_directions": sheet_states.rotation_directions,
        "velocity_v": sheet_states.velocities.v,
        "velocity_theta": sheet_states.velocities.theta,
    }


def _npz_equal(left: Path, right: Path) -> bool:
    with np.load(left) as a, np.load(right) as b:
        return a.files == b.files and all(np.array_equal(a[key], b[key]) for key in a.files)


def _config():
    return self_play_training.SelfPlayConfig(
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


def _run_training(label, backend, root, config, initial_model, max_batch_rows):
    totals = {
        "calls": 0,
        "simulations": 0,
        "max_batch_rows": 0,
        "physics_seconds": 0.0,
    }
    original_requests = self_play_training._run_physics_requests

    def capped_requests(requests, *, max_batch_rows=max_batch_rows):
        return original_requests(requests, max_batch_rows=max_batch_rows)

    def timed_backend(*, sheet_states, max_frame_time=float("inf")):
        started = perf_counter()
        result = backend(sheet_states=sheet_states, max_frame_time=max_frame_time)
        totals["physics_seconds"] += perf_counter() - started
        totals["calls"] += 1
        totals["simulations"] += sheet_states.x.shape[0]
        totals["max_batch_rows"] = max(
            totals["max_batch_rows"], sheet_states.x.shape[0]
        )
        return result

    started = perf_counter()
    physics.run_until_stopping = timed_backend
    self_play_training._run_physics_requests = capped_requests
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
        self_play_training._run_physics_requests = original_requests
    totals["checkpoint_seconds"] = perf_counter() - started
    totals["sims_per_second"] = totals["simulations"] / totals["physics_seconds"]
    return totals


def _capture_production_training(root, config, initial_model, capture_dir):
    calls = 0

    def capture_backend(*, sheet_states, max_frame_time=float("inf")):
        nonlocal calls
        inputs = {name: values.copy() for name, values in _state_arrays(sheet_states).items()}
        result = physics_numba.run_until_stopping(
            sheet_states=sheet_states, max_frame_time=max_frame_time
        )
        payload = {
            **{f"input_{name}": values for name, values in inputs.items()},
            **{f"output_{name}": values for name, values in _state_arrays(result).items()},
        }
        np.savez(capture_dir / f"call_{calls:03d}.npz", **payload)
        calls += 1
        return result

    physics.run_until_stopping = capture_backend
    try:
        self_play_training.run_self_play(
            config=config,
            artifact_dir=root / "capture_reference" / "data",
            initial_model_path=initial_model,
            initial_dataset_path=None,
            seed=42,
            weights_dir=root / "capture_reference" / "weights",
        )
    finally:
        physics.run_until_stopping = physics_numba.run_until_stopping
    return calls


def _replay_and_compare(capture_dir):
    metrics = {
        "calls_compared": 0,
        "simulations_compared": 0,
        "stone_centers_compared": 0,
        "max_abs_center_coordinate_error_m": 0.0,
        "max_center_distance_error_m": 0.0,
        "center_coordinates_exceeding_1e_6_m": 0,
        "velocities_exact": True,
        "theta_exact": True,
        "first_team_exact": True,
        "rotation_directions_exact": True,
    }

    for path in sorted(capture_dir.glob("call_*.npz")):
        with np.load(path) as reference:
            inputs = {
                name: reference[f"input_{name}"].copy()
                for name in (
                    "first_team", "x", "y", "rotation_directions",
                    "velocity_v", "velocity_theta",
                )
            }
            expected = {
                name: reference[f"output_{name}"].copy()
                for name in (
                    "first_team", "x", "y", "rotation_directions",
                    "velocity_v", "velocity_theta",
                )
            }

        sheet_states = SheetStates(
            first_team=inputs["first_team"],
            x=inputs["x"],
            y=inputs["y"],
            rotation_directions=inputs["rotation_directions"],
            velocities=Velocities(v=inputs["velocity_v"], theta=inputs["velocity_theta"]),
        )
        actual = _state_arrays(physics_numba_fused.run_until_stopping(sheet_states=sheet_states))

        dx = actual["x"] - expected["x"]
        dy = actual["y"] - expected["y"]
        coordinate_error = np.maximum(np.abs(dx), np.abs(dy))
        distance_error = np.hypot(dx, dy)
        metrics["max_abs_center_coordinate_error_m"] = max(
            metrics["max_abs_center_coordinate_error_m"],
            float(np.max(coordinate_error, initial=0.0)),
        )
        metrics["max_center_distance_error_m"] = max(
            metrics["max_center_distance_error_m"],
            float(np.max(distance_error, initial=0.0)),
        )
        metrics["center_coordinates_exceeding_1e_6_m"] += int(
            np.count_nonzero(coordinate_error > 1e-6)
        )
        metrics["stone_centers_compared"] += actual["x"].size
        metrics["simulations_compared"] += actual["x"].shape[0]
        metrics["velocities_exact"] &= np.array_equal(actual["velocity_v"], expected["velocity_v"])
        metrics["theta_exact"] &= np.array_equal(actual["velocity_theta"], expected["velocity_theta"])
        for name in ("first_team", "rotation_directions"):
            metrics[f"{name}_exact"] &= np.array_equal(actual[name], expected[name])
        metrics["calls_compared"] += 1

    return metrics


def main():
    if self_play_training._SELF_PLAY_PHYSICS_BATCH_ROWS != 96_000:
        raise AssertionError("this benchmark expects the production 96k physics cap")

    config = _config()
    initial_model = (
        REPO / "weights/self_play/back_to_beginning_sgreedy_v5_temp0p1/checkpoints/m_20.npz"
    )
    output = REPO / "reports/worklogs/assets/physics_fused_worklog_improvements_1000states_2026-12-20.json"

    with tempfile.TemporaryDirectory(prefix="curling-fused-kernel-") as temp:
        root = Path(temp)

        baseline = _run_training(
            "production_compaction", physics_numba.run_until_stopping,
            root, config, initial_model, max_batch_rows=96_000,
        )
        cap_settings = {"96k": 96_000, "128k": 128_000, "uncapped": 1_000_000}
        fused_runs = {}
        artifact_equality = {}
        for label, cap in cap_settings.items():
            run_name = f"fused_{label}"
            fused_runs[label] = _run_training(
                run_name,
                physics_numba_fused.run_until_stopping,
                root,
                config,
                initial_model,
                max_batch_rows=cap,
            )
            fused_root = root / run_name
            artifact_equality[label] = all(
                _npz_equal(
                    root / "production_compaction/data" / name,
                    fused_root / "data" / name,
                )
                for name in ("D_1.npz", "X_1.npz")
            ) and _npz_equal(
                root / "production_compaction/weights/checkpoints/m_1.npz",
                fused_root / "weights/checkpoints/m_1.npz",
            )

        capture_dir = root / "production_state_capture"
        capture_dir.mkdir()
        captured_calls = _capture_production_training(
            root, config, initial_model, capture_dir
        )
        state_comparison = _replay_and_compare(capture_dir)

        expected_sims = 2_810_000
        if baseline["simulations"] != expected_sims or any(
            values["simulations"] != expected_sims for values in fused_runs.values()
        ):
            raise AssertionError(f"unexpected simulations in paired runs: {baseline}, {fused_runs}")
        if baseline["calls"] != 50 or captured_calls != 50:
            raise AssertionError(
                f"unexpected reference physics call counts: baseline={baseline['calls']}, "
                f"capture={captured_calls}"
            )
        if state_comparison["simulations_compared"] != expected_sims:
            raise AssertionError(f"did not compare every simulation: {state_comparison}")
        if state_comparison["center_coordinates_exceeding_1e_6_m"]:
            raise AssertionError(f"fused centers exceeded 1e-6 m: {state_comparison}")
        if not all(
            state_comparison[key]
            for key in (
                "velocities_exact", "theta_exact", "first_team_exact",
                "rotation_directions_exact",
            )
        ):
            raise AssertionError(f"fused state arrays differ: {state_comparison}")
        if not all(artifact_equality.values()):
            raise AssertionError(f"training artifacts differ by cap: {artifact_equality}")

        result = {
            "config": {
                "seed": 42,
                "states": 1000,
                "checkpoints": 1,
                "grid_size": [10, 10],
                "training_epochs": 10,
                "production_physics_batch_cap_rows": 96_000,
                "fused_batch_cap_rows": cap_settings,
                "state_capture_for_timing": False,
            },
            "production_compaction": baseline,
            "fused_kernel_by_batch_cap": fused_runs,
            "fused_speedup_vs_production": {
                label: values["sims_per_second"] / baseline["sims_per_second"]
                for label, values in fused_runs.items()
            },
            "fused_physics_time_reduction_vs_production": {
                label: 1 - values["physics_seconds"] / baseline["physics_seconds"]
                for label, values in fused_runs.items()
            },
            "training_artifacts_exactly_equal_vs_production": artifact_equality,
            "full_state_replay": state_comparison,
        }

    output.write_text(json.dumps(result, indent=2) + "\n")
    with output.with_suffix(".csv").open("w", newline="") as f:
        fields = [
            "method", "physics_simulations", "physics_calls", "physics_seconds",
            "max_batch_rows", "sims_per_second", "checkpoint_seconds",
            "training_artifacts_exactly_equal",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        rows = [("production compaction, 96k cap", baseline, True)]
        rows.extend(
            (f"fused Numba kernel, {label} cap", values, artifact_equality[label])
            for label, values in fused_runs.items()
        )
        for label, values, equal in rows:
            writer.writerow({
                "method": label,
                "physics_simulations": values["simulations"],
                "physics_calls": values["calls"],
                "physics_seconds": values["physics_seconds"],
                "max_batch_rows": values["max_batch_rows"],
                "sims_per_second": values["sims_per_second"],
                "checkpoint_seconds": values["checkpoint_seconds"],
                "training_artifacts_exactly_equal": equal,
            })

    labels = ["Production\n96k", "Fused\n96k", "Fused\n128k", "Fused\nuncapped"]
    values = [baseline, fused_runs["96k"], fused_runs["128k"], fused_runs["uncapped"]]
    throughput = [run["sims_per_second"] for run in values]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.bar(labels, throughput, color=["#4f8e9b", "#187a78", "#187a78", "#187a78"])
    ax.set_ylabel("Physics backend throughput (simulations/s)")
    ax.set_title("Fused backend batch-cap sweep, seed 42, 1,000 states")
    ax.grid(axis="y", alpha=0.25)
    ax.bar_label(bars, labels=[f"{value / 1000:.1f}k sims/s" for value in throughput], padding=3)
    fig.tight_layout()
    fig.savefig(output.with_suffix(".png"), dpi=160)
    plt.close(fig)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
