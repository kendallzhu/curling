"""Rebuild the figures and comparison data used by self_play_training_guide.tex."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).resolve().parent / "assets"
METRICS_PATH = (
    ROOT / "weights/self_play/2026-12-20_selfplay_2k_adaptive_replay_v1"
    / "stats/training_metrics.json"
)
PROFILE_PATH = (
    ROOT / "reports/worklogs/assets/"
    "self_play_fused_uncapped_20x20_1000games_2iters_2026-12-20.json"
)

# These saved evaluations use the current two-dimensional 10x10 or 20x20
# search metadata and the same safe-greedy opponent and seed. Some older
# archived runs have a three-item grid field from a different API generation;
# they are intentionally omitted from this aligned comparison.
EVALUATIONS = [
    ("2026-12-13_fresh_random_v1", "initial", "m_0", "Fresh random start"),
    ("2026-12-13_fresh_random_v1", "m_8", "m_8", "Random-play training, cp8"),
    ("2026-12-13_fresh_random_v1", "m_30", "m_30", "Random-play training, cp30"),
    ("2026-12-13_random_init_epsilon_0p05_v1", "m_8", "m_8", "5% exploration, cp8"),
    ("2026-12-13_random_init_sgreedy_epsilon_0p05_v1", "m_120", "m_120", "Safe-greedy training, cp120"),
    ("2026-12-19_constant_lr_0p05_1000_games_retain_late_v1", "m_40", "m_40", "1k games, late replay, cp40"),
    ("2026-12-19_constant_lr_0p05_1000_games_retain_late_grid20_v1", "m_40", "m_40", "20x20 search, cp40"),
    ("2026-12-20_selfplay_2k_adaptive_replay_v1", "m_50", "m_50", "2k adaptive replay, cp50"),
]


def load_metrics() -> list[dict]:
    payload = json.loads(METRICS_PATH.read_text())
    return sorted([
        {"checkpoint": int(number), **values}
        for number, values in payload["checkpoints"].items()
    ], key=lambda row: row["checkpoint"])


def load_safe_greedy_results() -> list[dict]:
    rows = []
    for run_name, evaluation_key, checkpoint, label in EVALUATIONS:
        path = ROOT / "weights/self_play" / run_name / "stats" / f"head_to_head_{evaluation_key}.json"
        payload = json.loads(path.read_text())
        parameters = payload["parameters"]
        result = next(
            row for row in payload["results"]
            if row["group"] == "both" and row["opponent"] == "safe_greedy"
        )
        grid = parameters["grid_size"]
        if len(grid) != 2:
            raise ValueError(f"Unexpected grid metadata in {path}: {grid}")
        rows.append({
            "label": label,
            "run": run_name,
            "checkpoint": payload["checkpoint"],
            "games": result["num_games"],
            "games_per_seat": parameters["games_per_seat"],
            "grid": "x".join(map(str, grid)),
            "mean_score": result["average_score"],
            "standard_error": result["standard_error"],
            "ci95_low": result["ci95_low"],
            "ci95_high": result["ci95_high"],
        })
    return rows


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    metrics = load_metrics()
    checkpoints = [row["checkpoint"] for row in metrics]

    fig, axes = plt.subplots(2, 1, figsize=(8.4, 6.2), sharex=True)
    axes[0].plot(checkpoints, [r["cross_entropy"] for r in metrics], color="#187A78", marker=".", markersize=3)
    axes[0].set_ylabel("Cross-entropy (nats)")
    axes[0].set_title("Training-set fit by checkpoint")
    axes[1].plot(checkpoints, [r["r_squared"] for r in metrics], color="#A6532A", marker=".", markersize=3)
    axes[1].set_ylabel(r"$R^2$")
    axes[1].set_xlabel("Self-play checkpoint")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.set_xlim(1, max(checkpoints))
    fig.text(
        0.5, 0.005,
        "2026-12-20 2k adaptive-replay run; each point is computed on that checkpoint's retained training rows.",
        ha="center", fontsize=8, color="#667085",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(ASSETS / "self_play_training_metrics_cp1_50.pdf", bbox_inches="tight")
    plt.close(fig)

    results = load_safe_greedy_results()
    with (ASSETS / "safe_greedy_model_versions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    fig, axis = plt.subplots(figsize=(8.4, 5.2))
    positions = list(range(len(results)))
    means = [row["mean_score"] for row in results]
    errors = [
        [row["mean_score"] - row["ci95_low"] for row in results],
        [row["ci95_high"] - row["mean_score"] for row in results],
    ]
    axis.errorbar(means, positions, xerr=errors, fmt="o", capsize=3, color="#187A78", ecolor="#667085")
    axis.axvline(0, color="#17324D", linewidth=1, alpha=0.65)
    axis.set_yticks(positions, [f"{row['label']} (N={row['games']})" for row in results])
    axis.invert_yaxis()
    axis.set_xlabel("Mean model-side net score (points/game), 95% confidence interval")
    axis.set_title("Saved safe-greedy evaluations across 10x10/20x20 model versions")
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(ASSETS / "safe_greedy_model_versions.pdf", bbox_inches="tight")
    plt.close(fig)

    profile = json.loads(PROFILE_PATH.read_text())
    categories = profile["timing_categories"]
    total_seconds = profile["wall_seconds"]
    entries = [
        ("Physics backend", categories["physics_backend_simulations"]["seconds"]),
        ("Rollout, candidate and feature preparation", categories["rollout_candidate_and_feature_preparation"]["seconds"]),
        ("Self-play network inference", categories["self_play_neural_network_inference"]["seconds"]),
        ("Network weight updates", categories["neural_network_weight_updates"]["seconds"]),
    ]
    entries.append(("Metrics, data handling, I/O and orchestration", total_seconds - sum(value for _, value in entries)))
    entries.reverse()
    labels = [name for name, _ in entries]
    seconds = [value for _, value in entries]
    percentages = [100 * value / total_seconds for value in seconds]
    fig, axis = plt.subplots(figsize=(8.4, 3.4))
    bars = axis.barh(labels, seconds, color=["#98A2B3", "#A6532A", "#187A78", "#3A7D9A", "#17324D"])
    for bar, value, share in zip(bars, seconds, percentages):
        axis.text(value + 0.9, bar.get_y() + bar.get_height() / 2, f"{value:.1f}s  ({share:.1f}%)", va="center", fontsize=8)
    axis.set_xlim(0, max(seconds) * 1.42)
    axis.set_xlabel("Measured wall time (seconds)")
    axis.set_title("Compute breakdown: two iterations, 1,000 games each, 20x20 search")
    axis.grid(axis="x", alpha=0.2)
    axis.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(ASSETS / "self_play_compute_breakdown_profile.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
