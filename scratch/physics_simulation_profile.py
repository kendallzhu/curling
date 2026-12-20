"""Profile per-simulation loop counts and collisions in a toy self-play run."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import csv
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np

import physics
import physics_numba
import self_play_evaluation
import self_play_training
import sequential_training as seq
from constants import (
    STONE_RADIUS_M, center_line_y, center_of_target_house,
    house_outer_circle_radius,
)


class PhysicsProfile:
    """Collect per-sim loop steps and collision events around the Numba backend."""

    def __init__(self) -> None:
        self.phase = "training"
        self.calls: list[dict[str, object]] = []
        self.distributions: dict[str, Counter[int]] = {
            key: Counter() for key in (
                "steps", "collisions", "batch_iterations", "zero_collision_exit"
            )
        }
        self.phase_distributions = {
            phase: {metric: Counter() for metric in (
                "steps", "collisions", "batch_iterations", "zero_collision_exit"
            )}
            for phase in ("training", "safe_greedy_evaluation")
        }
        self.totals: Counter[str] = Counter()

    def run_until_stopping(self, *, sheet_states, max_frame_time=np.inf):
        num_sims = sheet_states.x.shape[0]
        steps = np.zeros(num_sims, dtype=np.int32)
        collisions = np.zeros(num_sims, dtype=np.int32)
        iterations = 0
        physics_numba.separate_overlapping_stones(sheet_states)
        while np.max(sheet_states.velocities.v) > 0:
            active = np.max(sheet_states.velocities.v, axis=1) > 0
            steps[active] += 1
            _, sheet_states, events = physics_numba.run_to_next_collision_or_stop_with_events(
                sheet_states=sheet_states, max_frame_time=max_frame_time
            )
            collisions += np.all(events >= 0, axis=1)
            iterations += 1

        # New throws are appended as the last column. Compare stone edge to the
        # house's back edge and the house's lateral strip expanded by its radius.
        released_x = sheet_states.x[:, -1]
        released_y = sheet_states.y[:, -1]
        long = released_x - STONE_RADIUS_M > center_of_target_house + house_outer_circle_radius
        y_min = center_line_y - house_outer_circle_radius
        y_max = center_line_y + house_outer_circle_radius
        outside_lateral_strip = (
            released_y + STONE_RADIUS_M < y_min
        ) | (
            released_y - STONE_RADIUS_M > y_max
        )
        qualifying_exit = long | outside_lateral_strip
        zero_collision_exit = (collisions == 0) & qualifying_exit

        call_index = len(self.calls)
        self.calls.append({
            "phase": self.phase,
            "call": call_index,
            "batch_sims": int(num_sims),
            "loop_iterations": int(iterations),
            "zero_collision_sims": int(np.count_nonzero(collisions == 0)),
            "qualifying_zero_collision_exits": int(np.count_nonzero(zero_collision_exit)),
        })
        self.distributions["steps"].update(map(int, steps))
        self.distributions["collisions"].update(map(int, collisions))
        self.distributions["batch_iterations"][int(iterations)] += 1
        self.distributions["zero_collision_exit"].update(
            map(int, zero_collision_exit[collisions == 0])
        )
        phase_distributions = self.phase_distributions[self.phase]
        phase_distributions["steps"].update(map(int, steps))
        phase_distributions["collisions"].update(map(int, collisions))
        phase_distributions["batch_iterations"][int(iterations)] += 1
        phase_distributions["zero_collision_exit"].update(
            map(int, zero_collision_exit[collisions == 0])
        )
        self.totals[f"{self.phase}_calls"] += 1
        self.totals[f"{self.phase}_sims"] += num_sims
        self.totals[f"{self.phase}_zero_collision_sims"] += int(np.count_nonzero(collisions == 0))
        self.totals[f"{self.phase}_zero_collision_exits"] += int(np.count_nonzero(zero_collision_exit))
        return sheet_states


def _write_outputs(profile: PhysicsProfile, output_dir: Path, metadata: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "physics_simulation_profile_2026-12-20.json").write_text(
        json.dumps({"metadata": metadata, "totals": dict(profile.totals)}, indent=2) + "\n"
    )
    with (output_dir / "physics_simulation_profile_2026-12-20_calls.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(profile.calls[0]))
        writer.writeheader()
        writer.writerows(profile.calls)
    with (output_dir / "physics_simulation_profile_2026-12-20_distributions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["phase", "metric", "value", "count", "fraction", "cumulative_fraction"])
        for phase in ("training", "safe_greedy_evaluation"):
            selected_calls = [c for c in profile.calls if c["phase"] == phase]
            phase_sims = sum(int(c["batch_sims"]) for c in selected_calls)
            phase_calls = len(selected_calls)
            for metric in ("steps", "collisions"):
                # Counters are stored separately by phase below when events are recorded.
                counts = profile.phase_distributions[phase][metric]
                denominator = phase_sims
                cumulative_count = 0
                for value, count in sorted(counts.items()):
                    cumulative_count += count
                    writer.writerow([
                        phase, metric, value, count,
                        count / denominator if denominator else 0,
                        cumulative_count / denominator if denominator else 0,
                    ])
            counts = profile.phase_distributions[phase]["batch_iterations"]
            cumulative_count = 0
            for value, count in sorted(counts.items()):
                cumulative_count += count
                writer.writerow([
                    phase, "batch_iterations", value, count,
                    count / phase_calls if phase_calls else 0,
                    cumulative_count / phase_calls if phase_calls else 0,
                ])
            counts = profile.phase_distributions[phase]["zero_collision_exit"]
            denominator = profile.totals[f"{phase}_zero_collision_sims"]
            cumulative_count = 0
            for value, count in sorted(counts.items()):
                cumulative_count += count
                writer.writerow([
                    phase, "zero_collision_exit_among_zero_collision_sims", value,
                    count, count / denominator if denominator else 0,
                    cumulative_count / denominator if denominator else 0,
                ])

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    colors = {"training": "#247a78", "safe_greedy_evaluation": "#d07a28"}
    for phase in ("training", "safe_greedy_evaluation"):
        for axis, metric, label in zip(axes, ("steps", "collisions", "batch_iterations"),
                                      ("Loop steps per simulation", "Collisions per simulation", "Loop iterations per batch call")):
            counts = profile.phase_distributions[phase][metric]
            if counts:
                values = np.array(list(counts.keys()))
                weights = np.array(list(counts.values()))
                axis.hist(values, bins=np.arange(values.min() - 0.5, values.max() + 1.5),
                          weights=weights, alpha=0.55, label=phase.replace("_", " "),
                          color=colors[phase])
            axis.set_xlabel(label)
            axis.set_ylabel("Count")
            axis.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Physics loop and collision distributions · toy self-play run")
    fig.tight_layout()
    fig.savefig(output_dir / "physics_simulation_profile_2026-12-20.png", dpi=160)
    plt.close(fig)


def main() -> None:
    repo = REPO_ROOT
    output_dir = repo / "reports/worklogs/assets"
    initial_model = repo / "weights/self_play/back_to_beginning_sgreedy_v5_temp0p1/checkpoints/m_20.npz"
    profile = PhysicsProfile()
    original_backend = physics.run_until_stopping
    physics.run_until_stopping = profile.run_until_stopping

    started = perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix="curling-physics-profile-") as tmp:
            tmp_path = Path(tmp)
            config = self_play_training.SelfPlayConfig(
                start_turn=0, max_stones=10, num_stones_per_side=5,
                num_states=200, num_iterations=3, grid_size=(10, 10),
                halflife=5.0, hidden_layer_size=20, batch_size=100,
                training_iterations=10, learning_rate=0.5,
                robust_top_fraction=0.05, exploration_temperature=0.1,
                model_vs_greedy_game_fraction=0.3,
                model_vs_plain_greedy_game_fraction=0.1,
            )
            results = self_play_training.run_self_play(
                config=config, artifact_dir=tmp_path / "data",
                initial_model_path=initial_model, initial_dataset_path=None,
                seed=0, weights_dir=tmp_path / "weights",
            )
            checkpoint = tmp_path / "weights/checkpoints/m_3.npz"
            if not checkpoint.exists():
                checkpoints = sorted((tmp_path / "weights/checkpoints").glob("m_*.npz"))
                checkpoint = checkpoints[-1]

            profile.phase = "safe_greedy_evaluation"
            old_cache = seq.cached_physics.cache
            seq.cached_physics.cache = __import__("physics_cache").PhysicsCache(tmp_path / "eval-cache")
            try:
                eval_started = perf_counter()
                evaluation = self_play_evaluation.evaluate_head_to_head(
                    checkpoint_paths={"toy": checkpoint}, num_games=10,
                    start_turn=0, seed=2026, grid_size=(10, 10),
                    max_stones=10, opponent="safe_greedy",
                )
                eval_elapsed = perf_counter() - eval_started
            finally:
                seq.cached_physics.cache = old_cache

        metadata = {
            "training_config": asdict(config),
            "training_iterations_completed": len(results),
            "training_wall_seconds_including_profile": round(perf_counter() - started - eval_elapsed, 3),
            "evaluation_games_per_seat": 10,
            "evaluation_wall_seconds": round(eval_elapsed, 3),
            "evaluation_opponent": "safe_greedy",
            "evaluation_summary": [dict(item) for item in evaluation],
            "exit_definition": {
                "long": "released stone center x - stone radius > house center x + house radius",
                "lateral": "released stone y interval does not intersect [center_line_y - house_radius, center_line_y + house_radius]",
            },
        }
        _write_outputs(profile, output_dir, metadata)
    finally:
        physics.run_until_stopping = original_backend


if __name__ == "__main__":
    main()
