"""Paired 96k-cap benchmark and per-state check for no-collision fast-forward."""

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


def _state_payload(sheet_states):
    return {
        "first_team": sheet_states.first_team,
        "x": sheet_states.x,
        "y": sheet_states.y,
        "rotation_directions": sheet_states.rotation_directions,
        "velocity_v": sheet_states.velocities.v,
        "velocity_theta": sheet_states.velocities.theta,
    }


def _compare_state_archive(path: Path, sheet_states, metrics):
    actual = _state_payload(sheet_states)
    with np.load(path) as reference:
        for name, values in actual.items():
            key = f"output_{name}"
            if key not in reference or reference[key].shape != values.shape:
                raise AssertionError(f"state shape mismatch for {name} at {path.name}")

        x_error = np.abs(actual["x"] - reference["output_x"])
        y_error = np.abs(actual["y"] - reference["output_y"])
        center_error = max(
            float(np.max(x_error, initial=0.0)),
            float(np.max(y_error, initial=0.0)),
        )
        metrics["max_abs_center_error_m"] = max(
            metrics["max_abs_center_error_m"], center_error
        )
        metrics["center_coordinates_exceeding_tolerance"] += int(
            np.count_nonzero(x_error > 1e-6) + np.count_nonzero(y_error > 1e-6)
        )
        metrics["stone_centers_compared"] += actual["x"].size
        metrics["simulations_compared"] += actual["x"].shape[0]
        metrics["max_abs_theta_error_rad"] = max(
            metrics["max_abs_theta_error_rad"],
            float(np.max(np.abs(actual["velocity_theta"] - reference["output_velocity_theta"]), initial=0.0)),
        )
        metrics["velocities_exact"] &= np.array_equal(
            actual["velocity_v"], reference["output_velocity_v"]
        )
        for name in ("first_team", "rotation_directions"):
            metrics[f"{name}_exact"] &= np.array_equal(
                actual[name], reference[f"output_{name}"]
            )
    metrics["calls_compared"] += 1


def run_reference_training(root, config, initial_model, capture_dir):
    def backend(*, sheet_states, max_frame_time=float("inf")):
        return physics_numba.run_until_stopping(
            sheet_states=sheet_states, max_frame_time=max_frame_time
        )
    totals = {"calls": 0, "simulations": 0, "physics_seconds": 0.0}

    def timed_backend(*, sheet_states, max_frame_time=float("inf")):
        input_payload = {
            name: values.copy() for name, values in _state_payload(sheet_states).items()
        }
        started = perf_counter()
        result = backend(sheet_states=sheet_states, max_frame_time=max_frame_time)
        totals["physics_seconds"] += perf_counter() - started
        call_index = totals["calls"]
        totals["calls"] += 1
        totals["simulations"] += sheet_states.x.shape[0]
        capture_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            **{f"input_{name}": values for name, values in input_payload.items()},
            **{f"output_{name}": values for name, values in _state_payload(result).items()},
        }
        np.savez(capture_dir / f"call_{call_index:03d}.npz", **payload)
        return result

    artifact_dir = root / "original_loop" / "data"
    weights_dir = root / "original_loop" / "weights"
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
    totals["reference_training_seconds_including_state_capture"] = totals.pop(
        "checkpoint_seconds"
    )
    return totals


def replay_backend(reference_dir: Path, *, fast_forward: bool):
    from state import SheetStates, Velocities

    files = sorted(reference_dir.glob("call_*.npz"))
    totals = {"calls": 0, "simulations": 0, "physics_seconds": 0.0}
    state_comparison = {
        "calls_compared": 0,
        "simulations_compared": 0,
        "stone_centers_compared": 0,
        "max_abs_center_error_m": 0.0,
        "center_coordinates_exceeding_tolerance": 0,
        "max_abs_theta_error_rad": 0.0,
        "velocities_exact": True,
        "first_team_exact": True,
        "rotation_directions_exact": True,
    }
    fast_forwarded_sims = 0
    proof_seconds = 0.0
    proof_rows = 0
    proof_calls = 0
    proof_function = physics_numba_fast_forward._can_prove_no_collision_before_stopping
    if fast_forward:
        warm = np.zeros((1, 2), dtype=np.float64)
        proof_function(warm, warm, warm)

    def counted_proof(*args):
        nonlocal fast_forwarded_sims, proof_seconds, proof_rows, proof_calls
        started = perf_counter()
        result = proof_function(*args)
        proof_seconds += perf_counter() - started
        proof_rows += args[0].shape[0]
        proof_calls += 1
        fast_forwarded_sims += int(np.count_nonzero(result))
        return result

    if fast_forward:
        physics_numba_fast_forward._can_prove_no_collision_before_stopping = counted_proof
    try:
        for path in files:
            with np.load(path) as reference:
                inputs = {
                    name: reference[f"input_{name}"].copy()
                    for name in ("first_team", "x", "y", "rotation_directions",
                                 "velocity_v", "velocity_theta")
                }
            sheet_states = SheetStates(
                first_team=inputs["first_team"],
                x=inputs["x"],
                y=inputs["y"],
                rotation_directions=inputs["rotation_directions"],
                velocities=Velocities(
                    v=inputs["velocity_v"], theta=inputs["velocity_theta"]
                ),
            )
            started = perf_counter()
            if fast_forward:
                result = physics_numba_fast_forward.run_until_stopping(
                    sheet_states=sheet_states,
                    _fast_forward_no_collision=True,
                )
            else:
                result = physics_numba.run_until_stopping(sheet_states=sheet_states)
            totals["physics_seconds"] += perf_counter() - started
            _compare_state_archive(path, result, state_comparison)
            totals["calls"] += 1
            totals["simulations"] += result.x.shape[0]
    finally:
        if fast_forward:
            physics_numba_fast_forward._can_prove_no_collision_before_stopping = proof_function

    totals["sims_per_second"] = totals["simulations"] / totals["physics_seconds"]
    totals["fast_forwarded_simulations"] = fast_forwarded_sims
    totals["proof_seconds"] = proof_seconds
    totals["proof_fraction_of_physics"] = proof_seconds / totals["physics_seconds"]
    totals["proof_calls"] = proof_calls
    totals["proof_rows_checked"] = proof_rows
    totals["state_comparison"] = state_comparison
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
    with tempfile.TemporaryDirectory(prefix="curling-no-collision-fast-forward-") as tmp:
        root = Path(tmp)
        reference_states = root / "reference_physics_states"
        baseline = run_reference_training(root, config, initial_model, reference_states)
        fast_forward = replay_backend(reference_states, fast_forward=True)
        expected_sims = 2_810_000
        for label, result in (
            ("compaction_only_reference", baseline),
            ("fast_forward", fast_forward),
        ):
            if result["simulations"] != expected_sims:
                raise AssertionError(f"{label} run had unexpected sims/calls: {result}")
        if baseline["calls"] != fast_forward["calls"]:
            raise AssertionError(
                f"reference and fast-forward replay call counts differ: "
                f"{baseline['calls']} vs {fast_forward['calls']}"
            )
        state_comparison = fast_forward["state_comparison"]
        if state_comparison["simulations_compared"] != expected_sims:
            raise AssertionError(f"did not compare every physics simulation: {state_comparison}")
        if state_comparison["center_coordinates_exceeding_tolerance"]:
            raise AssertionError(f"center error exceeded 1e-6 m: {state_comparison}")
        result = {
            "config": {"seed": 42, "states": 1000, "checkpoints": 1,
                       "grid_size": [10, 10], "training_epochs": 10,
                       "physics_batch_cap_rows": self_play_training._SELF_PLAY_PHYSICS_BATCH_ROWS},
            "compaction_only_reference": baseline,
            "no_collision_fast_forward": fast_forward,
            "physics_speedup": fast_forward["sims_per_second"] / baseline["sims_per_second"],
            "physics_time_reduction_fraction": 1 - fast_forward["physics_seconds"] / baseline["physics_seconds"],
            "state_comparison_tolerance_m": 1e-6,
            "fast_forward_replayed_identical_physics_inputs_from_full_training_run": True,
        }
    output = REPO / "reports/worklogs/assets/physics_no_collision_fast_forward_1000states_96k_2026-12-20.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    with output.with_suffix(".csv").open("w", newline="") as f:
        fields = ["method", "physics_simulations", "physics_calls", "physics_seconds",
                  "sims_per_second", "reference_training_wall_s_with_capture",
                  "proof_seconds", "proof_fraction_of_physics", "proof_calls",
                  "proof_rows_checked", "fast_forwarded_simulations",
                  "max_abs_center_error_m",
                  "center_coordinates_exceeding_tolerance"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for label, values in (
            ("compaction only reference", baseline),
            ("compaction + no-collision fast-forward", fast_forward),
        ):
            writer.writerow({
                "method": label, "physics_simulations": values["simulations"],
                "physics_calls": values["calls"], "physics_seconds": values["physics_seconds"],
                "sims_per_second": values["sims_per_second"],
                "reference_training_wall_s_with_capture": values.get(
                    "reference_training_seconds_including_state_capture", ""
                ),
                "proof_seconds": values.get("proof_seconds", ""),
                "proof_fraction_of_physics": values.get("proof_fraction_of_physics", ""),
                "proof_calls": values.get("proof_calls", ""),
                "proof_rows_checked": values.get("proof_rows_checked", ""),
                "fast_forwarded_simulations": values.get("fast_forwarded_simulations", ""),
                "max_abs_center_error_m": values.get("state_comparison", {}).get("max_abs_center_error_m", 0.0),
                "center_coordinates_exceeding_tolerance": values.get("state_comparison", {}).get("center_coordinates_exceeding_tolerance", 0),
            })
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    labels = ["Compaction only", "Compaction +\nfast-forward"]
    throughput = [baseline["sims_per_second"], fast_forward["sims_per_second"]]
    bars = ax.bar(labels, throughput, color=["#4f8e9b", "#187a78"])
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
