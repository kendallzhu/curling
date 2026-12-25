"""Profile two uncapped 20x20, 1,000-game self-play iterations."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import nn
import physics
import physics_grid
import physics_numba_fused
import self_play_training
import sequential_training as seq


RUN_NAME = "2026-12-20_fused_uncapped_20x20_1000games_2iters"
INITIAL_MODEL = (
    REPO / "weights/self_play/back_to_beginning_sgreedy_v5_temp0p1/checkpoints/m_20.npz"
)


def _patch_timer(module, name, category, totals):
    original = getattr(module, name)

    def timed(*args, **kwargs):
        started = perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            totals[category] += perf_counter() - started

    setattr(module, name, timed)
    return original


def run_profile(
    *, config, artifact_dir, weights_dir, seed, notebook_parameters,
    initial_model_path=INITIAL_MODEL,
):
    if physics.run_until_stopping is not physics_numba_fused.run_until_stopping:
        raise AssertionError("production physics facade is not using the fused backend")
    if self_play_training._SELF_PLAY_PHYSICS_BATCH_ROWS is not None:
        raise AssertionError("self-play physics requests are expected to be uncapped")

    totals = defaultdict(float)
    stage_data = defaultdict(lambda: {"rows": 0, "calls": 0, "seconds": 0.0})
    call_records = []
    generation_times = []
    training_times = []
    candidate_rows_by_stage = defaultdict(int)
    state = {
        "phase": "setup",
        "generation_index": 0,
        "physics_request_index": 0,
        "stage": "setup",
        "turn": None,
    }

    original_physics = physics.run_until_stopping
    original_stats_physics = (
        physics_numba_fused.run_until_stopping_with_collision_stats
    )
    original_grid_physics = physics_grid.run_grid_until_stopping
    original_perturbed_grid_physics = (
        physics_grid.run_perturbed_grid_until_stopping
    )
    original_request = self_play_training._run_physics_requests
    original_generate = self_play_training.generate_training_batch
    original_train_from_weights = self_play_training.train_from_weights
    original_retain = self_play_training.retain_and_combine
    original_nn_run = nn.NN.run
    original_train_batched = nn.NN.train_batched
    original_loss_eval = nn.NN.get_average_loss_batched
    originals = []

    def timed_physics(*, sheet_states, max_frame_time=float("inf")):
        stage = state["stage"]
        rows = sheet_states.x.shape[0]
        started = perf_counter()
        result = original_physics(
            sheet_states=sheet_states, max_frame_time=max_frame_time
        )
        elapsed = perf_counter() - started
        totals["physics_backend"] += elapsed
        record = stage_data[stage]
        record["rows"] += rows
        record["calls"] += 1
        record["seconds"] += elapsed
        call_records.append({
            "iteration": state["generation_index"],
            "turn": state["turn"],
            "stage": stage,
            "rows": rows,
            "seconds": elapsed,
        })
        return result

    def record_direct_physics_call(backend, *, sheet_states, max_frame_time):
        stage = state["stage"]
        rows = sheet_states.x.shape[0]
        started = perf_counter()
        result = backend(
            sheet_states=sheet_states, max_frame_time=max_frame_time
        )
        elapsed = perf_counter() - started
        totals["physics_backend"] += elapsed
        record = stage_data[stage]
        record["rows"] += rows
        record["calls"] += 1
        record["seconds"] += elapsed
        call_records.append({
            "iteration": state["generation_index"],
            "turn": state["turn"],
            "stage": stage,
            "rows": rows,
            "seconds": elapsed,
        })
        return result

    def timed_stats_physics(*, sheet_states, max_frame_time=float("inf")):
        return record_direct_physics_call(
            original_stats_physics,
            sheet_states=sheet_states,
            max_frame_time=max_frame_time,
        )

    def timed_grid_physics(sheet_states, grid_throws, **kwargs):
        previous_stage = state["stage"]
        state["stage"] = "exact_candidates"
        candidate_rows_by_stage["exact_candidates"] += (
            sheet_states.x.shape[0] * grid_throws.angle_deg.size
        )
        try:
            return original_grid_physics(sheet_states, grid_throws, **kwargs)
        finally:
            state["stage"] = previous_stage

    def timed_perturbed_grid_physics(*args, **kwargs):
        previous_stage = state["stage"]
        state["stage"] = "robustness"
        candidate_rows_by_stage["robustness"] += args[2].angle_deg.size
        try:
            return original_perturbed_grid_physics(*args, **kwargs)
        finally:
            state["stage"] = previous_stage

    def timed_requests(requests, *, max_batch_rows=None):
        request_index = state["physics_request_index"]
        state["physics_request_index"] += 1
        stage = "selected_rollout"
        state["stage"] = stage
        candidate_rows_by_stage[stage] += sum(
            request_states.x.shape[0]
            for request_states, _request_throws in requests
        )
        state["turn"] = config.start_turn + request_index
        started = perf_counter()
        try:
            return original_request(requests, max_batch_rows=max_batch_rows)
        finally:
            totals["physics_request_orchestration"] += perf_counter() - started
            state["stage"] = "generation"

    def timed_generate(*args, **kwargs):
        state["phase"] = "generation"
        state["generation_index"] = len(generation_times) + 1
        state["physics_request_index"] = 0
        started = perf_counter()
        try:
            return original_generate(*args, **kwargs)
        finally:
            generation_times.append(perf_counter() - started)
            state["phase"] = "between_checkpoints"
            state["stage"] = "between_checkpoints"

    def timed_model_run(self, *args, **kwargs):
        started = perf_counter()
        try:
            return original_nn_run(self, *args, **kwargs)
        finally:
            elapsed = perf_counter() - started
            if state["phase"] == "generation":
                totals["self_play_inference"] += elapsed
            elif state["phase"] == "training_metrics":
                totals["training_metric_inference"] += elapsed

    def timed_train_batched(self, *args, **kwargs):
        previous_phase = state["phase"]
        state["phase"] = "weight_updates"
        started = perf_counter()
        try:
            return original_train_batched(self, *args, **kwargs)
        finally:
            totals["weight_updates"] += perf_counter() - started
            state["phase"] = previous_phase

    def timed_loss_eval(self, *args, **kwargs):
        previous_phase = state["phase"]
        state["phase"] = "cross_entropy_evaluation"
        started = perf_counter()
        try:
            return original_loss_eval(self, *args, **kwargs)
        finally:
            totals["cross_entropy_evaluation"] += perf_counter() - started
            state["phase"] = previous_phase

    def timed_train_from_weights(*args, **kwargs):
        state["phase"] = "training_metrics"
        started = perf_counter()
        try:
            return original_train_from_weights(*args, **kwargs)
        finally:
            training_times.append(perf_counter() - started)
            state["phase"] = "between_checkpoints"

    def timed_retain(*args, **kwargs):
        started = perf_counter()
        try:
            return original_retain(*args, **kwargs)
        finally:
            totals["previous_data_retention"] += perf_counter() - started

    try:
        physics.run_until_stopping = timed_physics
        physics_numba_fused.run_until_stopping_with_collision_stats = (
            timed_stats_physics
        )
        physics_grid.run_grid_until_stopping = timed_grid_physics
        physics_grid.run_perturbed_grid_until_stopping = (
            timed_perturbed_grid_physics
        )
        self_play_training._run_physics_requests = timed_requests
        self_play_training.generate_training_batch = timed_generate
        self_play_training.train_from_weights = timed_train_from_weights
        self_play_training.retain_and_combine = timed_retain
        nn.NN.run = timed_model_run
        nn.NN.train_batched = timed_train_batched
        nn.NN.get_average_loss_batched = timed_loss_eval
        originals.extend([
            (seq, "load_model", _patch_timer(seq, "load_model", "initial_model_loading", totals)),
            (seq, "write_sequential_dataset", _patch_timer(seq, "write_sequential_dataset", "dataset_writes", totals)),
            (seq, "write_model", _patch_timer(seq, "write_model", "checkpoint_writes", totals)),
            (seq, "save_metadata", _patch_timer(seq, "save_metadata", "metadata_writes", totals)),
        ])
        started = perf_counter()
        results = self_play_training.run_self_play(
            config=config,
            artifact_dir=artifact_dir,
            initial_model_path=initial_model_path,
            initial_dataset_path=None,
            seed=seed,
            weights_dir=weights_dir,
            notebook_parameters=notebook_parameters,
        )
        wall_seconds = perf_counter() - started
    finally:
        physics.run_until_stopping = original_physics
        physics_numba_fused.run_until_stopping_with_collision_stats = (
            original_stats_physics
        )
        physics_grid.run_grid_until_stopping = original_grid_physics
        physics_grid.run_perturbed_grid_until_stopping = (
            original_perturbed_grid_physics
        )
        self_play_training._run_physics_requests = original_request
        self_play_training.generate_training_batch = original_generate
        self_play_training.train_from_weights = original_train_from_weights
        self_play_training.retain_and_combine = original_retain
        nn.NN.run = original_nn_run
        nn.NN.train_batched = original_train_batched
        nn.NN.get_average_loss_batched = original_loss_eval
        for module, name, original in originals:
            setattr(module, name, original)

    generation_total = sum(generation_times)
    training_total = sum(training_times)
    generation_prep = max(
        0.0,
        generation_total - totals["physics_backend"] - totals["self_play_inference"],
    )
    training_data_metrics = max(
        0.0,
        training_total - totals["weight_updates"]
        - totals["cross_entropy_evaluation"] - totals["training_metric_inference"],
    )
    file_io = totals["dataset_writes"] + totals["checkpoint_writes"] + totals["metadata_writes"]
    detailed = {
        "physics_backend_simulations": totals["physics_backend"],
        "self_play_neural_network_inference": totals["self_play_inference"],
        "neural_network_weight_updates": totals["weight_updates"],
        "rollout_candidate_and_feature_preparation": generation_prep,
        "training_cross_entropy_evaluation": totals["cross_entropy_evaluation"],
        "training_metric_inference": totals["training_metric_inference"],
        "training_data_preparation_and_metric_bookkeeping": training_data_metrics,
        "dataset_checkpoint_and_metadata_writes": file_io,
        "previous_data_retention_and_assembly": totals["previous_data_retention"],
        "initial_model_loading": totals["initial_model_loading"],
    }
    detailed_sum = sum(detailed.values())
    detailed["remaining_run_orchestration"] = max(0.0, wall_seconds - detailed_sum)
    physics_rows = sum(record["rows"] for record in stage_data.values())
    stage_summary = {
        name: {
            **values,
            "sims_per_second": values["rows"] / values["seconds"] if values["seconds"] else 0.0,
        }
        for name, values in stage_data.items()
    }
    result = {
        "run_name": RUN_NAME,
        "seed": seed,
        "config": {
            "start_turn": config.start_turn,
            "max_stones": config.max_stones,
            "num_stones_per_side": config.num_stones_per_side,
            "games_per_training_iteration": config.num_states,
            "num_iterations": config.num_iterations,
            "grid_size": list(config.grid_size),
            "throw_candidates_per_board": config.grid_size[0] * config.grid_size[1] * 2,
            "training_epochs_per_checkpoint": config.training_iterations,
            "batch_size": config.batch_size,
            "robust_top_fraction": config.robust_top_fraction,
            "safe_greedy_fraction": config.model_vs_greedy_game_fraction,
            "plain_greedy_fraction": config.model_vs_plain_greedy_game_fraction,
            "physics_batch_cap_rows": None,
            "physics_backend": "Numba fused float64",
            "initial_dataset": None,
        },
        "wall_seconds": wall_seconds,
        "physics_simulations": physics_rows,
        "candidate_rows": sum(candidate_rows_by_stage.values()),
        "candidate_rows_by_stage": dict(candidate_rows_by_stage),
        "physics_calls": len(call_records),
        "physics_sims_per_second": physics_rows / totals["physics_backend"],
        "physics_calls_by_stage": stage_summary,
        "physics_batch_sizes_by_stage": {
            name: [record["rows"] for record in call_records if record["stage"] == name]
            for name in stage_data
        },
        "timing_categories": {
            name: {"seconds": seconds, "share_of_wall": seconds / wall_seconds}
            for name, seconds in detailed.items()
        },
        "generation_seconds_by_iteration": generation_times,
        "training_seconds_by_iteration": training_times,
        "iterations": {
            str(index): {
                "new_rows": record["new_rows"],
                "training_rows": record["training_rows"],
                "final_training_cross_entropy": record["loss"][-1] if record["loss"] else None,
            }
            for index, record in results.items()
        },
    }
    return result, call_records


def _write_outputs(result, call_records):
    stem = "self_play_fused_uncapped_20x20_1000games_2iters_2026-12-20"
    assets = REPO / "reports/worklogs/assets"
    json_path = assets / f"{stem}.json"
    json_path.write_text(json.dumps(result, indent=2) + "\n")
    with (assets / f"{stem}_timings.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["category", "seconds", "share_of_wall"])
        for name, data in result["timing_categories"].items():
            writer.writerow([name, data["seconds"], data["share_of_wall"]])
    with (assets / f"{stem}_physics_calls.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["iteration", "turn", "stage", "rows", "seconds"]
        )
        writer.writeheader()
        writer.writerows(call_records)

    main_names = [
        "physics_backend_simulations",
        "self_play_neural_network_inference",
        "neural_network_weight_updates",
    ]
    main_values = [result["timing_categories"][name]["seconds"] for name in main_names]
    pipeline_remainder = max(0.0, result["wall_seconds"] - sum(main_values))
    fig, (ax_main, ax_detail) = plt.subplots(1, 2, figsize=(12, 4.8))
    main_labels = ["Physics backend", "Self-play inference", "Weight updates", "Pipeline remainder"]
    main_bars = ax_main.bar(
        main_labels,
        [*main_values, pipeline_remainder],
        color=["#187a78", "#4f8e9b", "#799a63", "#b7c2cc"],
    )
    ax_main.set_ylabel("Time (seconds)")
    ax_main.set_title(f"Total runtime: {result['wall_seconds']:.1f}s")
    ax_main.tick_params(axis="x", rotation=25)
    ax_main.grid(axis="y", alpha=0.25)
    ax_main.bar_label(main_bars, labels=[f"{bar.get_height():.1f}s" for bar in main_bars], padding=2)

    detail_names = [name for name in result["timing_categories"] if name not in main_names]
    detail_values = [result["timing_categories"][name]["seconds"] for name in detail_names]
    detail_labels = [name.replace("_", "\n") for name in detail_names]
    detail_bars = ax_detail.bar(detail_labels, detail_values, color="#4f8e9b")
    ax_detail.set_ylabel("Time (seconds)")
    ax_detail.set_title("Pipeline remainder detail")
    ax_detail.tick_params(axis="x", labelsize=7)
    ax_detail.grid(axis="y", alpha=0.25)
    ax_detail.bar_label(detail_bars, labels=[f"{bar.get_height():.1f}s" for bar in detail_bars], padding=2, fontsize=7)
    fig.suptitle("Uncapped fused Numba self-play · 20×20 grid · 1,000 games/iteration")
    fig.tight_layout()
    fig.savefig(assets / f"{stem}.png", dpi=160)
    plt.close(fig)


def main():
    import argparse
    import tempfile

    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        config = self_play_training.SelfPlayConfig(
            start_turn=0, max_stones=10, num_stones_per_side=5,
            num_states=2, num_iterations=1, grid_size=(2, 2),
            halflife=5.0, hidden_layer_size=20, batch_size=2,
            training_iterations=1, learning_rate=0.5,
            robust_top_fraction=0.05, exploration_temperature=0.1,
            model_vs_greedy_game_fraction=0.3,
            model_vs_plain_greedy_game_fraction=0.1,
        )
        with tempfile.TemporaryDirectory(prefix="fused-uncapped-smoke-") as temp:
            root = Path(temp)
            result, _ = run_profile(
                config=config,
                artifact_dir=root / "data",
                weights_dir=root / "weights" / "smoke",
                seed=0,
                notebook_parameters={"smoke": True, "physics_batch_cap_rows": None},
            )
        print(json.dumps({"smoke": True, "physics_calls": result["physics_calls"], "physics_simulations": result["physics_simulations"]}, indent=2))
        return

    config = self_play_training.SelfPlayConfig(
        start_turn=0,
        max_stones=10,
        num_stones_per_side=5,
        num_states=1000,
        num_iterations=2,
        grid_size=(20, 20),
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
    notebook_parameters = {
        "seed": 0,
        "grid_size": [20, 20],
        "num_states_per_iteration": 1000,
        "num_iterations": 2,
        "physics_batch_cap_rows": None,
        "initial_model_path": str(INITIAL_MODEL.relative_to(REPO)),
        "initial_dataset_path": None,
    }
    run_name = RUN_NAME
    artifact_dir = REPO / "datasets" / "self_play" / run_name
    weights_dir = REPO / "weights" / "self_play" / run_name
    artifact_dir.mkdir(parents=True, exist_ok=True)
    if weights_dir.exists() and any(weights_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing profile run: {weights_dir}")

    result, call_records = run_profile(
        config=config,
        artifact_dir=artifact_dir,
        weights_dir=weights_dir,
        seed=0,
        notebook_parameters=notebook_parameters,
    )
    _write_outputs(result, call_records)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
