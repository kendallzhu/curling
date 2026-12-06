"""Reusable helpers for evaluating and plotting score-network calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

import dataset
import nn
import stats


@dataclass(frozen=True)
class PerturbationEvaluationData:
    """Evaluation inputs for a per-game weighted mixture of board states."""

    input_features: np.ndarray  # (games, outcomes, features)
    answers: np.ndarray  # (games, score values)
    score_values: np.ndarray
    perturbation_weights: np.ndarray

    def size(self) -> int:
        return self.input_features.shape[0]


def apply_saved_normalizer(
    raw_data: dataset.TrainingData,
    normalizer: dataset.Normalizer,
) -> dataset.TrainingData:
    """Apply a saved model normalizer to a raw-feature training dataset."""
    if raw_data.raw_inputs is None:
        raise ValueError("raw_data.raw_inputs is required to apply a saved normalizer")
    return dataset.TrainingData(
        input_features=normalizer.normalize(raw_data.raw_inputs, raw_data.mask),
        answers=raw_data.answers,
        normalizer=normalizer,
        raw_inputs=raw_data.raw_inputs,
        mask=raw_data.mask,
    )


def evaluate_model(
    neural_network: Any,
    evaluation_data: dataset.TrainingData,
    *,
    seed: int = 0,
) -> stats.NeuralNetStats:
    """Create prediction rows and compute statistics for one score network."""
    prediction_data = stats.create_prediction_dataframe(neural_network, evaluation_data)
    return stats.compute_stats(prediction_data, seed=seed)


def predict_perturbation_mixture_probabilities(
    neural_network: Any,
    evaluation_data: PerturbationEvaluationData,
) -> np.ndarray:
    """Predict each game's score distribution averaged over throw outcomes."""
    features = np.asarray(evaluation_data.input_features)
    if features.ndim != 3:
        raise ValueError("input_features must have shape (games, outcomes, features)")
    num_games, num_outcomes, feature_width = features.shape
    weights = np.asarray(evaluation_data.perturbation_weights, dtype=float)
    if weights.shape != (num_outcomes,) or np.any(weights < 0):
        raise ValueError("perturbation_weights must match outcomes and be nonnegative")
    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("perturbation_weights must sum to one")

    logits = np.asarray(
        neural_network.run(features.reshape(-1, feature_width)[:, :, None])
    )
    if logits.ndim == 2:
        logits = logits[:, :, None]
    if logits.ndim != 3 or logits.shape[2] != 1:
        raise ValueError("network output must have shape (n, scores) or (n, scores, 1)")
    probabilities = np.asarray(nn.softmax(logits))[:, :, 0]
    probabilities = probabilities.reshape(num_games, num_outcomes, -1)
    return np.average(probabilities, axis=1, weights=weights)


def compute_perturbation_mixture_stats(
    probabilities: np.ndarray,
    evaluation_data: PerturbationEvaluationData,
    *,
    seed: int = 0,
) -> stats.NeuralNetStats:
    """Compute calibration and score metrics from averaged probabilities."""
    prediction_rows = stats.create_prediction_dataframe_from_probabilities(
        probabilities,
        evaluation_data.answers,
        score_values=evaluation_data.score_values,
    )
    return stats.compute_stats(prediction_rows, seed=seed)


def evaluate_perturbation_mixture(
    neural_network: Any,
    evaluation_data: PerturbationEvaluationData,
    *,
    seed: int = 0,
) -> stats.NeuralNetStats:
    """Evaluate weighted-average probabilities over possible throw outcomes."""
    probabilities = predict_perturbation_mixture_probabilities(
        neural_network, evaluation_data
    )
    return compute_perturbation_mixture_stats(
        probabilities, evaluation_data, seed=seed
    )


def generate_throw_number_evaluation_data(
    neural_network: Any,
    normalizer: dataset.Normalizer,
    *,
    num_games: int = 40,
    seed: int = 2026,
    grid_size: tuple[int, int, int] = (10, 10, 4),
    throw_batch_size: int = 64,
) -> dict[int, PerturbationEvaluationData]:
    """Build per-throw calibration datasets from demo-style example ends.

    For throws 6–9, each dataset contains the settled boards for the nominal
    throw and every configured release perturbation. Throw 10 uses the board
    before the final throw. Starting boards and team selection follow the demo;
    throw searches and perturbed outcomes are batched.
    """
    import bot
    import curling_nn
    import physics_cache
    import scoring
    import self_play_training
    import sequential_training
    import state

    max_stones = neural_network.num_stones
    num_stones_per_side = neural_network.num_stones_per_side
    if num_games < 1:
        raise ValueError("num_games must be positive")
    if throw_batch_size < 1:
        raise ValueError("throw_batch_size must be positive")

    rng = np.random.default_rng(seed)
    start_turn = num_stones_per_side
    current_states = sequential_training.data_generation.generate_random_sheet_state_for_turn(
        turn=start_turn, num_sims=num_games, rng=rng
    )
    if start_turn != 5 or max_stones != 10:
        raise ValueError("demo-style throw evaluation currently expects a 5-stone, 10-stone end")

    raw_features_by_throw: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def demo_teams(sheet_states):
        teams = np.asarray([
            state.take_sheet_states(sheet_states, [i]).team_with_fewer_stones()[0]
            for i in range(sheet_states.x.shape[0])
        ])
        if not np.array_equal(teams, sheet_states.next_team_to_play()):
            raise ValueError("demo next-team selection disagrees with turn order")
        return teams

    def choose_throws(sheet_states, throw_number: int):
        teams = demo_teams(sheet_states)
        parts = []
        for batch_index, batch_start in enumerate(
            range(0, num_games, throw_batch_size)
        ):
            indices = np.arange(
                batch_start, min(batch_start + throw_batch_size, num_games)
            )
            batch_states = state.take_sheet_states(sheet_states, indices)
            batch_teams = teams[indices]
            if not np.all(batch_teams == batch_teams[0]):
                raise ValueError("demo-style batch must have one next team to throw")
            stream_seed = seed + 1000 * throw_number + batch_index
            searcher = bot.ThrowsGridSearcher(
                *grid_size, rng=np.random.default_rng(stream_seed)
            )
            policy = bot.ArgmaxThrowPolicy.from_value_network(
                neural_network, normalizer, searcher
            )
            parts.append(
                policy.make_throws(
                    batch_states,
                    int(batch_teams[0]),
                    rng=np.random.default_rng(stream_seed),
                )
            )
        selected = state.concat_throws(parts)
        if not np.array_equal(selected.team, teams):
            raise ValueError("selected throwers do not match the demo's next team")
        return selected

    perturbations = bot.DEFAULT_THROW_PERTURBATIONS
    perturbation_weights = np.asarray(perturbations.probabilities)

    for throw_number in range(start_turn + 1, max_stones):
        selected_throws = choose_throws(current_states, throw_number)
        num_outcomes = perturbation_weights.size
        outcome_states = state.tile_sheet_states(current_states, num_outcomes)
        outcome_throws = bot.Throws(
            angle_deg=np.concatenate([
                selected_throws.angle_deg + offset
                for offset in perturbations.angle_offsets_deg
            ]),
            speed=np.concatenate([
                selected_throws.speed + offset
                for offset in perturbations.speed_offsets
            ]),
            turn=np.tile(selected_throws.turn, num_outcomes),
            y_val=np.tile(selected_throws.y_val, num_outcomes),
            team=np.tile(selected_throws.team, num_outcomes),
        )
        outcome_states = physics_cache.cached_physics.run_until_stopping(
            sheet_states=state.add_stones_from_throws(outcome_states, outcome_throws)
        )
        if outcome_states.x.shape[1] >= max_stones:
            raise ValueError("cannot forecast from a game-ending throw")
        padded_outcomes = curling_nn.pad_sheet_states(outcome_states, max_stones)
        raw_outcomes = curling_nn.ValueInputFeatures.raw_of_sheet_states(
            padded_outcomes, max_stones
        )
        raw_outcomes = raw_outcomes.reshape(num_outcomes, num_games, -1)
        raw_features_by_throw[throw_number] = (
            np.transpose(raw_outcomes, (1, 0, 2)), perturbation_weights
        )
        actual_throws = bot.perturb_throws(selected_throws, rng=rng)
        current_states = physics_cache.cached_physics.run_until_stopping(
            sheet_states=state.add_stones_from_throws(current_states, actual_throws)
        )

    # The model does not forecast after the tenth stone; evaluate throw 10
    # from the nine-stone board immediately before the final throw.
    padded_final_start = curling_nn.pad_sheet_states(current_states, max_stones)
    raw_features_by_throw[max_stones] = (
        curling_nn.ValueInputFeatures.raw_of_sheet_states(
            padded_final_start, max_stones
        )[:, None, :],
        np.asarray([1.0]),
    )

    final_config = self_play_training.SelfPlayConfig(
        start_turn=max_stones - 1,
        max_stones=max_stones,
        num_stones_per_side=num_stones_per_side,
        grid_size=grid_size,
    )
    final_searcher = bot.ThrowsGridSearcher(
        *grid_size, rng=np.random.default_rng(seed + 1000 * max_stones)
    )
    final_policy = self_play_training.greedy_throw_policy(final_searcher, final_config)
    final_team = int(current_states.next_team_to_play()[0])
    final_throws = final_policy(current_states, final_team)
    final_throws = bot.perturb_throws(final_throws, rng=rng)
    final_states = physics_cache.cached_physics.run_until_stopping(
        sheet_states=state.add_stones_from_throws(current_states, final_throws)
    )

    final_scores = scoring.get_net_score_for_team(final_states, 0).astype(int)
    score_values = np.arange(-num_stones_per_side, num_stones_per_side + 1)
    answers = (final_scores[:, None] == score_values[None, :]).astype(float)
    evaluation_data = {}
    for throw_number, (raw_features, weights) in raw_features_by_throw.items():
        num_outcomes, feature_width = raw_features.shape[1:]
        normalized = normalizer.normalize(
            raw_features.reshape(-1, feature_width)
        ).reshape(raw_features.shape)
        evaluation_data[throw_number] = PerturbationEvaluationData(
            input_features=normalized,
            answers=answers,
            score_values=score_values,
            perturbation_weights=weights,
        )
    return evaluation_data


def plot_calibration(
    model_stats: stats.NeuralNetStats,
    title: str,
    *,
    ax=None,
):
    """Plot predicted fraction against actual fraction for calibration buckets."""
    calibration = model_stats.calibration
    predicted = np.array([bucket.predicted_fraction for bucket in calibration])
    observed = np.array([bucket.actual_fraction for bucket in calibration])
    predicted_stderr = np.array([bucket.predicted_stderr for bucket in calibration])
    observed_stderr = np.array([bucket.actual_stderr for bucket in calibration])
    counts = np.array([bucket.count for bucket in calibration])
    nonempty = counts > 0

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))
    ax.errorbar(
        predicted[nonempty], observed[nonempty],
        xerr=predicted_stderr[nonempty], yerr=observed_stderr[nonempty],
        fmt="o", capsize=3, label="calibration bucket",
    )
    ax.plot([0, 1], [0, 1], "--", color="0.5", label="perfect calibration")
    for x, y, n in zip(predicted[nonempty], observed[nonempty], counts[nonempty]):
        ax.annotate(str(n), (x, y), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.set(
        xlim=(0, 1), ylim=(0, 1),
        xlabel="predicted fraction", ylabel="actual fraction", title=title,
    )
    ax.grid(alpha=0.25)
    ax.legend()
    return ax


def plot_score_calibration_grid(
    probabilities_by_throw: dict[int, np.ndarray],
    evaluation_data_by_throw: dict[int, PerturbationEvaluationData],
    *,
    num_bins: int = 10,
    title: str = "Calibration by throw and predicted score",
):
    """Plot one reliability diagram per (throw number, predicted score)."""
    if num_bins < 1:
        raise ValueError("num_bins must be positive")
    throw_numbers = sorted(probabilities_by_throw)
    if not throw_numbers or set(throw_numbers) != set(evaluation_data_by_throw):
        raise ValueError("probability and evaluation data throws must match")
    score_values = np.asarray(evaluation_data_by_throw[throw_numbers[0]].score_values)
    figure, axes = plt.subplots(
        score_values.size,
        len(throw_numbers),
        figsize=(3.2 * len(throw_numbers), 2.1 * score_values.size),
        sharex=True,
        sharey=True,
        squeeze=False,
        constrained_layout=True,
    )

    for column, throw_number in enumerate(throw_numbers):
        data = evaluation_data_by_throw[throw_number]
        probabilities = np.asarray(probabilities_by_throw[throw_number])
        if probabilities.shape != (data.size(), score_values.size):
            raise ValueError(f"invalid probability shape for throw {throw_number}")
        if not np.array_equal(data.score_values, score_values):
            raise ValueError("all throws must use the same score values")
        actual_scores = score_values[np.argmax(data.answers, axis=1)]

        for row, score in enumerate(score_values):
            ax = axes[row, column]
            score_probabilities = probabilities[:, row]
            occurred = (actual_scores == score).astype(float)
            bin_indices = np.minimum(
                (score_probabilities * num_bins).astype(int), num_bins - 1
            )
            predicted, observed, predicted_stderr, observed_stderr = [], [], [], []
            for bin_index in range(num_bins):
                in_bin = bin_indices == bin_index
                if not np.any(in_bin):
                    continue
                bucket_predictions = score_probabilities[in_bin]
                bucket_outcomes = occurred[in_bin]
                predicted.append(float(np.mean(bucket_predictions)))
                observed.append(float(np.mean(bucket_outcomes)))
                predicted_stderr.append(
                    float(np.std(bucket_predictions, ddof=1) / np.sqrt(bucket_predictions.size))
                    if bucket_predictions.size > 1 else float("nan")
                )
                observed_stderr.append(
                    float(np.std(bucket_outcomes, ddof=1) / np.sqrt(bucket_outcomes.size))
                    if bucket_outcomes.size > 1 else float("nan")
                )

            ax.errorbar(
                predicted,
                observed,
                xerr=predicted_stderr,
                yerr=observed_stderr,
                fmt="o",
                capsize=2,
                markersize=3,
            )
            ax.plot([0, 1], [0, 1], "--", color="0.5", linewidth=0.8)
            ax.set(xlim=(0, 1), ylim=(0, 1))
            ax.grid(alpha=0.2)
            if row == 0:
                ax.set_title(f"Throw {throw_number}")
            if column == 0:
                ax.set_ylabel(f"Score {score}\nobserved fraction")
            if row == score_values.size - 1:
                ax.set_xlabel("predicted fraction")

    figure.suptitle(title)
    return figure, axes
