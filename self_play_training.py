"""Iterative self-play training for a multi-turn score network.

The notebook next to this module is intentionally just configuration and
display code.  This module owns the vectorized rollout, dataset retention,
checkpointing, and training loop.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import timedelta
import json
from pathlib import Path
import shutil
from time import perf_counter
from typing import TypedDict

import numpy as np

import curling_nn
import dataset
import nn
import physics
import scoring
import state
from bot import (
    DEFAULT_THROW_PERTURBATIONS, ThrowPerturbations, ThrowsGridSearcher,
    finish_robust_throw_selection, perturb_throws,
    prepare_robust_throw_selection,
)
import sequential_training as seq
from self_play_policy import (
    DEFAULT_EXPLORATION_TEMPERATURE, DEFAULT_ROBUST_TOP_FRACTION, ThrowPolicy,
    greedy_throw_policy as _greedy_throw_policy,
    model_throw_policy as _model_throw_policy,
    safe_greedy_throw_policy as _safe_greedy_throw_policy,
)


@dataclass(frozen=True)

class SelfPlayConfig:
    start_turn: int
    max_stones: int
    num_stones_per_side: int
    num_states: int = 500
    num_iterations: int = 30
    grid_size: tuple[int, int] = (10, 10)
    halflife: float = 5.0
    hidden_layer_size: int = 20
    batch_size: int = 100
    training_iterations: int = 30
    learning_rate: float = 0.5
    robust_top_fraction: float = DEFAULT_ROBUST_TOP_FRACTION
    # Model throws sample from softmax(value / T) over the robust pool; None keeps top-2-within-0.1.
    exploration_temperature: float | None = DEFAULT_EXPLORATION_TEMPERATURE
    model_vs_greedy_game_fraction: float = 0.1  # games against safe greedy
    model_vs_plain_greedy_game_fraction: float = 0.0
    perturbations: ThrowPerturbations = DEFAULT_THROW_PERTURBATIONS

    def __post_init__(self) -> None:
        if self.num_states <= 0:
            raise ValueError("num_states must be positive")
        if not 0.0 <= self.model_vs_greedy_game_fraction <= 1.0:
            raise ValueError("model_vs_greedy_game_fraction must be between 0 and 1")
        if not 0.0 <= self.model_vs_plain_greedy_game_fraction <= 1.0:
            raise ValueError(
                "model_vs_plain_greedy_game_fraction must be between 0 and 1"
            )
        if self.model_vs_greedy_game_fraction + self.model_vs_plain_greedy_game_fraction > 1.0:
            raise ValueError("greedy game fractions must sum to at most 1")

    def retention_probability(self) -> float:
        if self.halflife <= 0:
            raise ValueError("halflife must be positive")
        return 2.0 ** (-1.0 / self.halflife)


def _copy_initial_training_stats(
    initial_model_path: str | Path, weights_dir: Path
) -> Path | None:
    """Copy the initial sequential checkpoint's evaluation record into this run."""
    checkpoint_path = Path(initial_model_path).resolve()
    if checkpoint_path.parent.name != "checkpoints":
        return None
    source_path = (
        checkpoint_path.parent.parent
        / "stats"
        / f"{checkpoint_path.stem}_evaluation.json"
    )
    if not source_path.is_file():
        return None
    destination_dir = weights_dir / "stats" / "initial_sequential_training"
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination_path = destination_dir / source_path.name
    shutil.copy2(source_path, destination_path)
    return destination_path


_pad_states = curling_nn.pad_sheet_states
_ROW_SELECTION = "model_afterstates_v1"
_SELF_PLAY_PHYSICS_BATCH_ROWS = 48_000


class EpochMetrics(TypedDict):
    epoch: int
    cross_entropy: float
    r_squared: float | None
    mse: float


class SelfPlayIteration(TypedDict):
    new_rows: int
    training_rows: int
    loss: list[float]
    r_squared: list[float | None]
    mse: list[float]
    epoch_metrics: list[EpochMetrics]


def model_throw_policy(
    model,
    normalizer: dataset.Normalizer,
    searcher: ThrowsGridSearcher,
    config: SelfPlayConfig,
    rng: np.random.Generator | None = None,
) -> ThrowPolicy:
    return _model_throw_policy(
        model, normalizer, searcher,
        max_stones=config.max_stones,
        perturbations=config.perturbations,
        robust_top_fraction=config.robust_top_fraction,
        rng=rng,
        temperature=config.exploration_temperature,
    )


def greedy_throw_policy(
    searcher: ThrowsGridSearcher,
    config: SelfPlayConfig,
    rng: np.random.Generator | None = None,
) -> ThrowPolicy:
    return _greedy_throw_policy(
        searcher,
        perturbations=config.perturbations,
        robust_top_fraction=config.robust_top_fraction,
        rng=rng,
    )


def safe_greedy_throw_policy(
    searcher: ThrowsGridSearcher,
    config: SelfPlayConfig,
    rng: np.random.Generator | None = None,
) -> ThrowPolicy:
    return _safe_greedy_throw_policy(
        searcher,
        max_stones=config.max_stones,
        perturbations=config.perturbations,
        robust_top_fraction=config.robust_top_fraction,
        rng=rng,
    )


def rollout_games(
    start_states: state.SheetStates,
    team0_policy: ThrowPolicy,
    team1_policy: ThrowPolicy,
    *,
    config: SelfPlayConfig,
    rng: np.random.Generator,
) -> tuple[list[state.SheetStates], state.SheetStates]:
    """Play to max_stones; return boards before each throw and the final board.

    The last throw always uses the actual-score policy.
    """
    final_policy = greedy_throw_policy(
        ThrowsGridSearcher(*config.grid_size, rng=rng), config, rng
    )
    current = start_states
    visited = []
    num_throws = config.max_stones - config.start_turn
    for throw_index in range(num_throws):
        visited.append(current)
        team = int(current.next_team_to_play()[0])
        is_last_throw = throw_index == num_throws - 1
        policy = final_policy if is_last_throw else (team0_policy, team1_policy)[team]
        throws = policy(current, team)
        current = seq.cached_physics.run_until_stopping(
            sheet_states=current,
            throws=perturb_throws(throws, config.perturbations, rng),
        )
    return visited, current


def label_visited_states(
    visited: Sequence[state.SheetStates],
    final_state: state.SheetStates,
    *,
    config: SelfPlayConfig,
) -> seq.SequentialDataset:
    """Label every visited board with the final team-0 net score."""
    final_scores = scoring.get_net_score_for_team(final_state, 0)
    rows = (
        state.concat([_pad_states(states, config.max_stones) for states in visited])
        if visited else state.take_sheet_states(
            _pad_states(final_state, config.max_stones), np.array([], dtype=int)
        )
    )
    labels = np.tile(final_scores, len(visited))
    num_thrown = np.concatenate([
        np.full(states.x.shape[0], states.x.shape[1], dtype=int)
        for states in visited
    ]) if visited else np.array([], dtype=int)
    return seq.SequentialDataset(
        rows, labels, config.max_stones, config.num_stones_per_side, num_thrown,
        _ROW_SELECTION,
    )


def _generate_labeled_rollout(
    start_states: state.SheetStates,
    team0_policy: ThrowPolicy,
    team1_policy: ThrowPolicy,
    *,
    config: SelfPlayConfig,
    rng: np.random.Generator,
    model_team: int | None = None,
) -> seq.SequentialDataset:
    visited, final_state = rollout_games(
        start_states, team0_policy, team1_policy, config=config, rng=rng
    )
    after_model_throws = [
        states for states in visited[1:]
        if model_team is None or int(states.stone_teams()[0, -1]) == model_team
    ]
    return label_visited_states(after_model_throws, final_state, config=config)


def _generate_start_states(
    num_games: int, *, config: SelfPlayConfig, rng: np.random.Generator
) -> state.SheetStates:
    if num_games <= 0:
        raise ValueError("num_games must be positive")
    if not 0 <= config.start_turn < config.max_stones:
        raise ValueError(
            f"start_turn must be in [0, {config.max_stones - 1}], got {config.start_turn}"
        )
    generator = seq.data_generation.generate_random_sheet_state_for_turn
    return generator(turn=config.start_turn, num_sims=num_games, rng=rng)


def generate_self_play_batch(
    model,
    normalizer: dataset.Normalizer,
    *,
    config: SelfPlayConfig,
    rng: np.random.Generator,
    num_games: int | None = None,
) -> seq.SequentialDataset:
    """Generate labeled states after each model throw, excluding the final greedy throw."""
    num_games = config.num_states if num_games is None else num_games
    start = _generate_start_states(num_games, config=config, rng=rng)
    searcher = ThrowsGridSearcher(*config.grid_size, rng=rng)
    model_policy = model_throw_policy(model, normalizer, searcher, config, rng)
    return _generate_labeled_rollout(
        start, model_policy, model_policy, config=config, rng=rng
    )


def generate_model_vs_greedy_batch(
    model,
    normalizer: dataset.Normalizer,
    *,
    config: SelfPlayConfig,
    rng: np.random.Generator,
    num_games: int,
    opponent: str = "safe_greedy",
) -> seq.SequentialDataset:
    """Generate labeled games with teams balanced across model and greedy play.

    `opponent` is "safe_greedy" or "greedy".
    """
    if num_games <= 0:
        raise ValueError("num_games must be positive")
    opponent_policies = {
        "safe_greedy": safe_greedy_throw_policy,
        "greedy": greedy_throw_policy,
    }
    if opponent not in opponent_policies:
        raise ValueError(f"opponent must be one of {sorted(opponent_policies)}")

    model_teams = np.arange(num_games) % 2
    if rng.integers(2):
        model_teams = 1 - model_teams

    searcher = ThrowsGridSearcher(*config.grid_size, rng=rng)
    model_policy = model_throw_policy(model, normalizer, searcher, config, rng)
    greedy_policy = opponent_policies[opponent](searcher, config, rng)
    batches = []
    for model_team in (0, 1):
        team_games = int(np.count_nonzero(model_teams == model_team))
        if not team_games:
            continue
        start = _generate_start_states(team_games, config=config, rng=rng)
        policies = (
            (model_policy, greedy_policy)
            if model_team == 0
            else (greedy_policy, model_policy)
        )
        batches.append(
            _generate_labeled_rollout(
                start, *policies, config=config, rng=rng, model_team=model_team
            )
        )

    states = state.concat([batch.sheet_states for batch in batches])
    scores = np.concatenate([batch.final_scores for batch in batches])
    return seq.SequentialDataset(
        states, scores, config.max_stones, config.num_stones_per_side,
        np.concatenate([batch.thrown_counts() for batch in batches]),
        _ROW_SELECTION,
    )


@dataclass
class _BatchedRolloutGroup:
    current: state.SheetStates
    searcher: ThrowsGridSearcher
    final_searcher: ThrowsGridSearcher
    team0_policy: str
    team1_policy: str
    visited: list[state.SheetStates]


def _slice_throws(throws: state.Throws, start: int, stop: int) -> state.Throws:
    return state.Throws(
        angle_deg=throws.angle_deg[start:stop],
        speed=throws.speed[start:stop],
        turn=throws.turn[start:stop],
        team=throws.team[start:stop],
    )


def _run_physics_requests(
    requests: list[tuple[state.SheetStates, state.Throws]],
    *,
    max_batch_rows: int = _SELF_PLAY_PHYSICS_BATCH_ROWS,
) -> list[state.SheetStates]:
    """Run independent throws together, in bounded batches, without disk caching.

    The 48,000-row cap was exercised by the physics benchmark and keeps larger
    training configurations from creating unbounded backend temporaries.
    """
    if max_batch_rows <= 0:
        raise ValueError("max_batch_rows must be positive")
    result_parts: list[list[state.SheetStates]] = [[] for _ in requests]
    pending_states: list[state.SheetStates] = []
    pending_throws: list[state.Throws] = []
    pending_owners: list[tuple[int, int]] = []
    pending_rows = 0

    def flush() -> None:
        nonlocal pending_states, pending_throws, pending_owners, pending_rows
        if not pending_rows:
            return
        bases = state.concat(pending_states)
        throws = state.concat_throws(pending_throws)
        thrown = state.add_stones_from_throws(bases, throws)
        final = physics.run_until_stopping(sheet_states=thrown)
        cursor = 0
        for owner, count in pending_owners:
            result_parts[owner].append(
                state.take_sheet_states(final, np.arange(cursor, cursor + count))
            )
            cursor += count
        pending_states = []
        pending_throws = []
        pending_owners = []
        pending_rows = 0

    for owner, (base_states, throws) in enumerate(requests):
        total_rows = base_states.x.shape[0]
        if throws.angle_deg.size != total_rows:
            raise ValueError("each physics request needs one throw per state")
        offset = 0
        while offset < total_rows:
            count = min(max_batch_rows - pending_rows, total_rows - offset)
            indices = np.arange(offset, offset + count)
            pending_states.append(state.take_sheet_states(base_states, indices))
            pending_throws.append(_slice_throws(throws, offset, offset + count))
            pending_owners.append((owner, count))
            pending_rows += count
            offset += count
            if pending_rows == max_batch_rows:
                flush()
    flush()
    return [state.concat(parts) for parts in result_parts]


def _policy_outcome_scores(
    *,
    policy: str,
    team: int,
    candidate_states: state.SheetStates,
    model,
    normalizer: dataset.Normalizer,
    config: SelfPlayConfig,
) -> np.ndarray:
    if policy == "model":
        features = seq.raw_padded_sheet_state_features(
            candidate_states, config.max_stones
        )
        outputs = model.run(normalizer.normalize(features)[:, :, None])
        scores = model.expected_score(outputs).reshape(-1)
        return scores if team == 0 else -scores
    actual_scores = scoring.get_net_score_for_team(candidate_states, team)
    if policy == "safe_greedy":
        return 0.5 * (
            actual_scores
            + scoring.get_worst_net_score_if_own_house_stone_removed(
                candidate_states, team
            )
        )
    if policy != "greedy":
        raise ValueError(f"unknown throw policy {policy!r}")
    return actual_scores


def _make_training_rollout_groups(
    *, config: SelfPlayConfig, rng: np.random.Generator
) -> list[_BatchedRolloutGroup]:
    safe_games = int(config.num_states * config.model_vs_greedy_game_fraction + 0.5)
    plain_games = int(
        config.num_states * config.model_vs_plain_greedy_game_fraction + 0.5
    )
    self_play_games = config.num_states - safe_games - plain_games
    if self_play_games < 0:
        raise ValueError("greedy game fractions round to more than num_states games")

    groups: list[_BatchedRolloutGroup] = []
    if self_play_games:
        start = _generate_start_states(self_play_games, config=config, rng=rng)
        searcher = ThrowsGridSearcher(*config.grid_size, rng=rng)
        groups.append(_BatchedRolloutGroup(
            current=start,
            searcher=searcher,
            final_searcher=ThrowsGridSearcher(*config.grid_size, rng=rng),
            team0_policy="model",
            team1_policy="model",
            visited=[],
        ))

    for num_games, opponent in ((safe_games, "safe_greedy"), (plain_games, "greedy")):
        if not num_games:
            continue
        model_teams = np.arange(num_games) % 2
        if rng.integers(2):
            model_teams = 1 - model_teams
        searcher = ThrowsGridSearcher(*config.grid_size, rng=rng)
        for model_team in (0, 1):
            team_games = int(np.count_nonzero(model_teams == model_team))
            if not team_games:
                continue
            start = _generate_start_states(team_games, config=config, rng=rng)
            team_policies = (
                ("model", opponent)
                if model_team == 0
                else (opponent, "model")
            )
            groups.append(_BatchedRolloutGroup(
                current=start,
                searcher=searcher,
                final_searcher=ThrowsGridSearcher(*config.grid_size, rng=rng),
                team0_policy=team_policies[0],
                team1_policy=team_policies[1],
                visited=[],
            ))
    return groups


def _generate_batched_training_rollouts(
    model,
    normalizer: dataset.Normalizer,
    *,
    config: SelfPlayConfig,
    rng: np.random.Generator,
) -> seq.SequentialDataset:
    """Generate every training game in lockstep, combining each physics stage."""
    groups = _make_training_rollout_groups(config=config, rng=rng)
    for throw_index in range(config.max_stones - config.start_turn):
        final_throw = throw_index == config.max_stones - config.start_turn - 1
        active: list[tuple[_BatchedRolloutGroup, int, str, state.Throws, state.SheetStates]] = []
        for group in groups:
            group.visited.append(group.current)
            team = int(group.current.next_team_to_play()[0])
            policy = (
                "greedy"
                if final_throw
                else (group.team0_policy if team == 0 else group.team1_policy)
            )
            searcher = group.final_searcher if final_throw else group.searcher
            candidate_throws, candidate_states = searcher.get_throws_for_num_sims(
                team=team, sheet_states=group.current
            )
            active.append((group, team, policy, candidate_throws, candidate_states))

        exact = _run_physics_requests([
            (candidate_states, candidate_throws)
            for _, _, _, candidate_throws, candidate_states in active
        ])
        selections: list[state.Throws] = [None] * len(active)  # type: ignore[list-item]
        prepared_batches = []
        prepared_owners = []
        for index, (group, team, policy, candidates, _) in enumerate(active):
            exact_scores = _policy_outcome_scores(
                policy=policy,
                team=team,
                candidate_states=exact[index],
                model=model,
                normalizer=normalizer,
                config=config,
            )
            if config.robust_top_fraction is None:
                if policy == "model" and config.exploration_temperature is not None:
                    raise ValueError("temperature requires robust_top_fraction")
                num_states = group.current.x.shape[0]
                num_candidates = candidates.angle_deg.size // num_states
                winners = exact_scores.reshape(num_candidates, num_states).argmax(axis=0)
                chosen = winners * num_states + np.arange(num_states)
                selections[index] = state.Throws(
                    angle_deg=candidates.angle_deg[chosen],
                    speed=candidates.speed[chosen],
                    turn=candidates.turn[chosen],
                    team=candidates.team[chosen],
                )
            else:
                prepared = prepare_robust_throw_selection(
                    sheet_states=group.current,
                    candidate_throws=candidates,
                    exact_scores=exact_scores,
                    perturbations=config.perturbations,
                    top_fraction=config.robust_top_fraction,
                )
                prepared_batches.append(prepared)
                prepared_owners.append(index)

        if prepared_batches:
            noisy_results = _run_physics_requests([
                (prepared.noisy_states, prepared.noisy_throws)
                for prepared in prepared_batches
            ])
            for prepared, owner, noisy_states in zip(
                prepared_batches, prepared_owners, noisy_results
            ):
                _, team, policy, _, _ = active[owner]
                noisy_scores = _policy_outcome_scores(
                    policy=policy,
                    team=team,
                    candidate_states=noisy_states,
                    model=model,
                    normalizer=normalizer,
                    config=config,
                )
                selections[owner] = finish_robust_throw_selection(
                    prepared,
                    noisy_scores,
                    randomly_pick_between_top_n=2,
                    random_candidates_must_be_within=0.1,
                    rng=rng,
                    temperature=(
                        config.exploration_temperature if policy == "model" else None
                    ),
                )[0]

        rollout_requests = []
        for (group, _, _, _, _), selected in zip(active, selections):
            sampled = perturb_throws(selected, config.perturbations, rng)
            rollout_requests.append((group.current, sampled))
        next_states = _run_physics_requests(rollout_requests)
        for group, next_state in zip(groups, next_states):
            group.current = next_state

    batches = []
    for group in groups:
        after_model_throws = [
            states for states in group.visited[1:]
            if (group.team0_policy, group.team1_policy)[
                int(states.stone_teams()[0, -1])
            ] == "model"
        ]
        batches.append(label_visited_states(after_model_throws, group.current, config=config))
    states = state.concat([batch.sheet_states for batch in batches])
    scores = np.concatenate([batch.final_scores for batch in batches])
    if scores.size == 0:
        raise ValueError("No model throws available for training in generated games")
    return seq.SequentialDataset(
        states, scores, config.max_stones, config.num_stones_per_side,
        np.concatenate([batch.thrown_counts() for batch in batches]),
        _ROW_SELECTION,
    )


def generate_training_batch(
    model,
    normalizer: dataset.Normalizer,
    *,
    config: SelfPlayConfig,
    rng: np.random.Generator,
) -> seq.SequentialDataset:
    """Mix self-play with the configured model-vs-greedy shares.

    Each greedy share is rounded to the nearest whole game; self-play gets the rest.
    Search, robustness, and rollout simulations are combined across game groups
    while preserving candidate-major row order within each group.
    """
    return _generate_batched_training_rollouts(
        model, normalizer, config=config, rng=rng
    )


def retain_and_combine(
    previous: seq.SequentialDataset,
    new_data: seq.SequentialDataset,
    *,
    halflife: float,
    rng: np.random.Generator,
) -> seq.SequentialDataset:
    """Return D_i plus independently retained rows from X_(i-1)."""
    probability = 2.0 ** (-1.0 / halflife)
    keep = rng.random(previous.final_scores.size) < probability
    retained = state.take_sheet_states(previous.sheet_states, np.flatnonzero(keep))
    combined_states = state.concat([new_data.sheet_states, retained])
    combined_scores = np.concatenate([new_data.final_scores, previous.final_scores[keep]])
    return seq.SequentialDataset(
        combined_states, combined_scores, new_data.max_stones, new_data.num_stones_per_side,
        np.concatenate([new_data.thrown_counts(), previous.thrown_counts()[keep]]),
        _ROW_SELECTION,
    )


def train_from_weights(
    model,
    data: seq.SequentialDataset,
    *,
    config: SelfPlayConfig,
    seed: int,
) -> tuple[object, dataset.Normalizer, list[EpochMetrics]]:
    """Train in-place from the supplied checkpoint using the old schedule."""
    if config.training_iterations < 1:
        raise ValueError("training_iterations must be positive")
    training_data = data.training_data()
    loss = nn.SoftmaxCrossEntropyLoss()
    targets = np.asarray(data.final_scores, dtype=float)
    epoch_metrics: list[EpochMetrics] = []
    for iteration in range(config.training_iterations):
        learning_rate = config.learning_rate * (
            0.5 * (1.0 + np.cos(np.pi * iteration / config.training_iterations))
        )
        for batch in training_data.shuffle_batches(config.batch_size, seed=seed + iteration):
            model.train_batched(batch, loss, learning_rate, 0)
        cross_entropy = float(model.get_average_loss_batched(
            training_data.input_features, training_data.answers, loss
        ))
        predicted_scores = model.expected_score(
            model.run(training_data.input_features[:, :, None])
        ).reshape(-1)
        residuals = targets - predicted_scores
        mse = float(np.mean(residuals**2))
        total_sum_squares = float(np.sum((targets - np.mean(targets)) ** 2))
        r_squared = (
            float(1.0 - np.sum(residuals**2) / total_sum_squares)
            if total_sum_squares > 0 else None
        )
        epoch_metrics.append({
            "epoch": iteration + 1,
            "cross_entropy": cross_entropy,
            "r_squared": r_squared,
            "mse": mse,
        })
    return model, training_data.normalizer, epoch_metrics


def run_self_play(
    *,
    config: SelfPlayConfig,
    artifact_dir: str | Path,
    initial_model_path: str | Path,
    initial_dataset_path: str | Path | None,
    seed: int = 0,
    resume_from: int | None = None,
    weights_dir: str | Path | None = None,
    notebook_parameters: dict | None = None,
) -> dict[int, SelfPlayIteration]:
    """Run self-play, retaining datasets in artifact_dir and weights in weights_dir.

    A None initial_dataset_path trains the first iteration on new rows only.
    Progress and estimated remaining time are printed after each checkpoint.
    """
    artifact_dir = Path(artifact_dir)
    weights_dir = Path(weights_dir) if weights_dir is not None else None
    if resume_from is None:
        model, normalizer = seq.load_model(initial_model_path)
        previous = (
            seq.load_sequential_dataset(initial_dataset_path)
            if initial_dataset_path is not None else None
        )
        start = 1
    else:
        checkpoint_path = artifact_dir / f"m_{resume_from}.npz"
        if weights_dir is not None:
            for candidate in (
                weights_dir / "checkpoints" / f"m_{resume_from}.npz",
                weights_dir / f"m_{resume_from}.npz",
                checkpoint_path,
            ):
                if candidate.exists():
                    checkpoint_path = candidate
                    break
        model, normalizer = seq.load_model(checkpoint_path)
        previous = seq.load_sequential_dataset(artifact_dir / f"X_{resume_from}.npz")
        start = resume_from + 1
    if (previous is not None and previous.num_thrown is None
            and previous.sheet_states.x.shape[1] == config.max_stones):
        raise ValueError(
            "padded training dataset has no per-row thrown counts; "
            "start with a new self-play dataset"
        )
    if previous is not None and previous.row_selection != _ROW_SELECTION:
        raise ValueError(
            "training dataset does not identify model-after-throw rows; "
            "start a new run without the old dataset"
        )
    if previous is not None and previous.sheet_states.x.shape[1] != config.max_stones:
        previous = seq.SequentialDataset(
            _pad_states(previous.sheet_states, config.max_stones),
            previous.final_scores,
            config.max_stones,
            config.num_stones_per_side,
            previous.thrown_counts(),
            previous.row_selection,
        )

    artifact_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = (
        seq.ensure_model_checkpoint_run_dir(weights_dir)
        if weights_dir is not None else None
    )
    saved_iterations: dict[str, dict[str, object]] = {}
    saved_checkpoint_metrics: dict[str, dict[str, object]] = {}
    if weights_dir is not None:
        stats_dir = weights_dir / "stats"
        stats_dir.mkdir(parents=True, exist_ok=True)
        initial_training_stats_path = _copy_initial_training_stats(
            initial_model_path, weights_dir
        )
        repo_root = Path(seq.__file__).resolve().parent

        def input_label(path: str | Path) -> str:
            resolved = Path(path).resolve()
            try:
                return str(resolved.relative_to(repo_root))
            except ValueError:
                return f"external:{resolved.name}"

        seq.save_metadata(weights_dir / "run_config.json", {
            "run_config_version": 2,
            "category": weights_dir.parent.name,
            "run_name": weights_dir.name,
            "seed": seed,
            "config": asdict(config),
            "notebook_parameters": notebook_parameters,
            "training_data_generation": {
                "state_generator_version": "turn_based",
                "sampled_start_turn": config.start_turn,
                "sampled_start_states_per_iteration": config.num_states,
                "model_vs_greedy_game_fraction": config.model_vs_greedy_game_fraction,
                "model_vs_greedy_opponent": "safe_greedy",
                "model_vs_plain_greedy_game_fraction": config.model_vs_plain_greedy_game_fraction,
                "model_controlled_turns": list(
                    range(config.start_turn + 1, config.max_stones)
                ),
                "final_turn_policy": "actual-score throw selection",
                "row_selection": _ROW_SELECTION,
                "labeled_states_per_start_state": (
                    "One after each model throw before the final greedy throw; "
                    "both teams count in self-play."
                ),
                "label": (
                    "Final net score for team 0, copied to selected after-throw states."
                ),
                "retained_previous_row_probability": config.retention_probability(),
                "throw_search": {
                    "grid_size": list(config.grid_size),
                    "robust_top_fraction": config.robust_top_fraction,
                    "exploration_temperature": config.exploration_temperature,
                    "perturbations": asdict(config.perturbations),
                },
            },
            "network_training": {
                "hidden_layer_size": config.hidden_layer_size,
                "batch_size": config.batch_size,
                "iterations_per_checkpoint": config.training_iterations,
                "loss": "softmax cross-entropy",
                "optimizer": "mini-batch gradient descent",
                "regularization": 0.0,
                "learning_rate": config.learning_rate,
                "learning_rate_schedule": (
                    "learning_rate * 0.5 * (1 + cos(pi * iteration / iterations_per_checkpoint))"
                ),
                "normalizer": "refit from the combined training data for each checkpoint",
                "seed": "run seed + checkpoint index; batch shuffle uses seed + epoch",
            },
            "initial_model": input_label(initial_model_path),
            "initial_dataset": (
                input_label(initial_dataset_path)
                if initial_dataset_path is not None else None
            ),
            "initial_training_stats": (
                initial_training_stats_path.relative_to(weights_dir).as_posix()
                if initial_training_stats_path is not None else None
            ),
        })
        stats_path = stats_dir / "training_stats.json"
        legacy_eval_stats_dir = weights_dir / "eval_stats"
        legacy_root_stats_path = weights_dir / "training_stats.json"
        training_metrics_path = stats_dir / "training_metrics.json"
        if resume_from is not None:
            resume_stats_path = next(
                (path for path in (
                    stats_path,
                    legacy_eval_stats_dir / "training_stats.json",
                    legacy_root_stats_path,
                ) if path.exists()),
                None,
            )
            if resume_stats_path is not None:
                saved_iterations = json.loads(
                    resume_stats_path.read_text()
                ).get("iterations", {})
        legacy_metrics_path = legacy_eval_stats_dir / "training_metrics.json"
        if resume_from is not None and (
            training_metrics_path.exists() or legacy_metrics_path.exists()
        ):
            metrics_path = (
                training_metrics_path
                if training_metrics_path.exists()
                else legacy_metrics_path
            )
            saved_checkpoint_metrics = json.loads(
                metrics_path.read_text()
            ).get("checkpoints", {})

    results: dict[int, SelfPlayIteration] = {}
    started_at = last_checkpoint_at = perf_counter()
    for i in range(start, config.num_iterations + 1):
        rng = np.random.default_rng(seed + i)
        generated = generate_training_batch(
            model, normalizer, config=config, rng=rng
        )
        combined = (
            generated if previous is None
            else retain_and_combine(previous, generated, halflife=config.halflife, rng=rng)
        )
        model, normalizer, epoch_metrics = train_from_weights(
            model, combined, config=config, seed=seed + i
        )
        losses = [float(entry["cross_entropy"]) for entry in epoch_metrics]
        r_squared = [entry["r_squared"] for entry in epoch_metrics]
        mse = [float(entry["mse"]) for entry in epoch_metrics]
        seq.write_sequential_dataset(artifact_dir / f"D_{i}.npz", generated)
        seq.write_sequential_dataset(artifact_dir / f"X_{i}.npz", combined)
        checkpoint_dir = (
            weights_dir / "checkpoints" if weights_dir is not None else artifact_dir
        )
        seq.write_model(checkpoint_dir / f"m_{i}.npz", model, normalizer)
        record: SelfPlayIteration = {
            "new_rows": generated.final_scores.size,
            "training_rows": combined.final_scores.size,
            "loss": losses,
            "r_squared": r_squared,
            "mse": mse,
            "epoch_metrics": epoch_metrics,
        }
        results[i] = record
        if weights_dir is not None:
            saved_iterations[str(i)] = {
                **record,
                "final_training_loss": losses[-1] if losses else None,
            }
            seq.save_metadata(stats_path, {
                "category": weights_dir.parent.name,
                "run_name": weights_dir.name,
                "seed": seed,
                "config": asdict(config),
                "iterations": saved_iterations,
            })
            final_metrics = epoch_metrics[-1] if epoch_metrics else {}
            saved_checkpoint_metrics[str(i)] = {
                "training_rows": int(combined.final_scores.size),
                "cross_entropy": final_metrics.get("cross_entropy"),
                "r_squared": final_metrics.get("r_squared"),
                "mse": final_metrics.get("mse"),
                "epoch_metrics": epoch_metrics,
            }
            seq.save_metadata(training_metrics_path, {
                "category": weights_dir.parent.name,
                "run_name": weights_dir.name,
                "metric_scope": (
                    "Training-set fit on retained X_i data; R-squared is for "
                    "predicted expected score versus final score."
                ),
                "checkpoints": saved_checkpoint_metrics,
            })
        previous = combined
        checkpoint_at = perf_counter()
        elapsed = checkpoint_at - started_at
        remaining = elapsed / (i - start + 1) * (config.num_iterations - i)
        loss_text = f"{losses[-1]:.4f}" if losses else "n/a"
        print(
            f"Checkpoint {i}/{config.num_iterations} saved | "
            f"cross-entropy {loss_text} | "
            f"iteration {timedelta(seconds=round(checkpoint_at - last_checkpoint_at))} | "
            f"elapsed {timedelta(seconds=round(elapsed))} | "
            f"ETA {timedelta(seconds=round(remaining))}",
            flush=True,
        )
        last_checkpoint_at = checkpoint_at
    return results


from self_play_evaluation import (
    EvaluationGame,
    EvaluationRecord,
    EvaluationSummary,
    evaluate_checkpoints_against_greedy,
    evaluate_checkpoints_against_greedy_with_games,
    load_evaluation_games,
    save_evaluation_games,
    summarize_evaluation_games,
)
