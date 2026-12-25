"""Iterative self-play training for a multi-turn score network.

The notebook next to this module is intentionally just configuration and
display code.  This module owns the vectorized rollout, dataset retention,
checkpointing, and training loop.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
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
import physics_grid
import scoring
import state
from bot import (
    DEFAULT_THROW_PERTURBATIONS, RandomThrows, ThrowPerturbations, ThrowsGridSearcher,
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
    earlier_halflife_final: float | None = None
    hidden_layer_size: int = 20
    batch_size: int = 100
    training_iterations: int = 30
    learning_rate: float = 0.5
    learning_rate_schedule: str = "cosine"
    robust_top_fraction: float = DEFAULT_ROBUST_TOP_FRACTION
    # Model throws sample from softmax(value / T) over the robust pool; None keeps top-2-within-0.1.
    exploration_temperature: float | None = DEFAULT_EXPLORATION_TEMPERATURE
    epsilon: float = 0.0
    epsilon_halflife: float | None = None
    model_vs_greedy_game_fraction: float = 0.1  # games against safe greedy
    model_vs_plain_greedy_game_fraction: float = 0.0
    retain_late_afterstates: bool = False
    last_afterstate_halflife: float | None = None
    freeze_normalizer: bool = False
    perturbations: ThrowPerturbations = DEFAULT_THROW_PERTURBATIONS

    def __post_init__(self) -> None:
        if self.num_states <= 0:
            raise ValueError("num_states must be positive")
        if self.halflife < 0:
            raise ValueError("halflife must be non-negative")
        if self.earlier_halflife_final is not None and (
            not np.isfinite(self.earlier_halflife_final)
            or self.earlier_halflife_final < 0
        ):
            raise ValueError("earlier_halflife_final must be finite and non-negative")
        if self.learning_rate_schedule not in {"constant", "cosine"}:
            raise ValueError("learning_rate_schedule must be 'constant' or 'cosine'")
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError("epsilon must be between 0 and 1")
        if self.epsilon_halflife is not None and (
            not np.isfinite(self.epsilon_halflife) or self.epsilon_halflife <= 0
        ):
            raise ValueError("epsilon_halflife must be finite and positive")
        if self.last_afterstate_halflife is not None and (
            not np.isfinite(self.last_afterstate_halflife)
            or self.last_afterstate_halflife < 0
        ):
            raise ValueError("last_afterstate_halflife must be finite and non-negative")
        if self.retain_late_afterstates and self.last_afterstate_halflife is not None:
            raise ValueError("cannot combine indefinite and last-afterstate retention")
        if not 0.0 <= self.model_vs_greedy_game_fraction <= 1.0:
            raise ValueError("model_vs_greedy_game_fraction must be between 0 and 1")
        if not 0.0 <= self.model_vs_plain_greedy_game_fraction <= 1.0:
            raise ValueError(
                "model_vs_plain_greedy_game_fraction must be between 0 and 1"
            )
        if self.model_vs_greedy_game_fraction + self.model_vs_plain_greedy_game_fraction > 1.0:
            raise ValueError("greedy game fractions must sum to at most 1")
        if self.retain_late_afterstates and (
            self.model_vs_greedy_game_fraction != 1.0
            or self.model_vs_plain_greedy_game_fraction != 0.0
        ):
            raise ValueError(
                "retain_late_afterstates requires all games against safe greedy"
            )

    def retention_probability(self) -> float:
        if self.halflife == 0:
            return 0.0
        return 2.0 ** (-1.0 / self.halflife)

    def epsilon_for_iteration(self, iteration: int) -> float:
        if iteration < 1:
            raise ValueError("iteration must be positive")
        if self.epsilon_halflife is None:
            return self.epsilon
        return self.epsilon * 2.0 ** (-(iteration - 1) / self.epsilon_halflife)

    def halflife_for_iteration(self, iteration: int) -> float:
        if self.earlier_halflife_final is None:
            return self.halflife
        epsilon = self.epsilon_for_iteration(iteration)
        return self.halflife + (
            self.earlier_halflife_final - self.halflife
        ) * (1.0 - epsilon)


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
_SELF_PLAY_PHYSICS_BATCH_ROWS: int | None = None


class EpochMetrics(TypedDict):
    epoch: int
    cross_entropy: float
    r_squared: float | None
    mse: float


class SelfPlayIteration(TypedDict):
    new_rows: int
    training_rows: int
    epsilon: float
    replay_halflife: float
    loss: list[float]
    r_squared: list[float | None]
    mse: list[float]
    epoch_metrics: list[EpochMetrics]


def _random_mask(num_games: int, epsilon: float, rng: np.random.Generator) -> np.ndarray:
    if epsilon == 0:
        return np.zeros(num_games, dtype=bool)
    if epsilon == 1:
        return np.ones(num_games, dtype=bool)
    return rng.random(num_games) < epsilon


def _assign_throws(target: state.Throws, indices: np.ndarray, throws: state.Throws) -> None:
    target.angle_deg[indices] = throws.angle_deg
    target.speed[indices] = throws.speed
    target.turn[indices] = throws.turn
    target.team[indices] = throws.team


def model_throw_policy(
    model,
    normalizer: dataset.Normalizer,
    searcher: ThrowsGridSearcher,
    config: SelfPlayConfig,
    rng: np.random.Generator | None = None,
) -> ThrowPolicy:
    random_rng = rng if rng is not None else np.random.default_rng()
    model_policy = _model_throw_policy(
        model, normalizer, searcher,
        max_stones=config.max_stones,
        perturbations=config.perturbations,
        robust_top_fraction=config.robust_top_fraction,
        rng=random_rng if config.epsilon else rng,
        temperature=config.exploration_temperature,
    )
    if config.epsilon == 0:
        return model_policy

    def policy(states: state.SheetStates, team: int) -> state.Throws:
        mask = _random_mask(states.x.shape[0], config.epsilon, random_rng)
        random_indices = np.flatnonzero(mask)
        model_indices = np.flatnonzero(~mask)
        result = state.Throws(
            np.empty(mask.size), np.empty(mask.size),
            np.empty(mask.size, dtype=int), np.empty(mask.size, dtype=int),
        )
        if random_indices.size:
            _assign_throws(result, random_indices, RandomThrows(
                random_rng, random_indices.size
            ).get_throws(team))
        if model_indices.size:
            _assign_throws(result, model_indices, model_policy(
                state.take_sheet_states(states, model_indices), team
            ))
        return result

    return policy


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


def _rollout_until_final_throw(
    start_states: state.SheetStates,
    team0_policy: ThrowPolicy,
    team1_policy: ThrowPolicy,
    *,
    config: SelfPlayConfig,
    rng: np.random.Generator,
) -> tuple[list[state.SheetStates], state.SheetStates, state.Throws]:
    final_policy = greedy_throw_policy(
        ThrowsGridSearcher(*config.grid_size, rng=rng), config, rng
    )
    current = start_states
    visited = []
    num_throws = config.max_stones - config.start_turn
    for _ in range(num_throws - 1):
        visited.append(current)
        team = int(current.next_team_to_play()[0])
        policy = (team0_policy, team1_policy)[team]
        throws = policy(current, team)
        current = physics.run_until_stopping(
            sheet_states=state.add_stones_from_throws(
                current, perturb_throws(throws, config.perturbations, rng)
            ),
        )
    visited.append(current)
    team = int(current.next_team_to_play()[0])
    return visited, current, final_policy(current, team)


def rollout_games(
    start_states: state.SheetStates,
    team0_policy: ThrowPolicy,
    team1_policy: ThrowPolicy,
    *,
    config: SelfPlayConfig,
    rng: np.random.Generator,
) -> tuple[list[state.SheetStates], state.SheetStates]:
    """Play to max_stones with a sampled final throw; return visited and final boards."""
    visited, current, throws = _rollout_until_final_throw(
        start_states, team0_policy, team1_policy, config=config, rng=rng
    )
    current = physics.run_until_stopping(
        sheet_states=state.add_stones_from_throws(
            current, perturb_throws(throws, config.perturbations, rng)
        ),
    )
    return visited, current


def _final_outcome_request(
    states: state.SheetStates,
    throws: state.Throws,
    perturbations: ThrowPerturbations,
) -> tuple[state.SheetStates, state.Throws]:
    count = len(perturbations.probabilities)
    speed_offsets = perturbations.speed_offsets
    assert speed_offsets is not None
    indices = np.repeat(np.arange(states.x.shape[0]), count)
    return state.take_sheet_states(states, indices), state.Throws(
        angle_deg=throws.angle_deg[indices] + np.tile(perturbations.angle_offsets_deg, len(throws.angle_deg)),
        speed=throws.speed[indices] + np.tile(speed_offsets, len(throws.angle_deg)),
        turn=throws.turn[indices],
        team=throws.team[indices],
    )


def _final_score_distribution(
    outcomes: state.SheetStates, config: SelfPlayConfig
) -> np.ndarray:
    weights = np.asarray(config.perturbations.probabilities)
    scores = scoring.get_net_score_for_team(outcomes, 0).reshape(-1, weights.size)
    values = np.arange(-config.num_stones_per_side, config.num_stones_per_side + 1)
    if np.any(np.abs(scores) > config.num_stones_per_side):
        raise ValueError("final score exceeds configured score range")
    return ((scores[:, :, None] == values) * weights[None, :, None]).sum(axis=1)


def label_visited_states(
    visited: Sequence[state.SheetStates],
    final_state: state.SheetStates,
    *,
    config: SelfPlayConfig,
    score_probabilities: np.ndarray | None = None,
) -> seq.SequentialDataset:
    """Label visited boards with team-0 scores or final-score distributions."""
    final_scores = (
        scoring.get_net_score_for_team(final_state, 0)
        if score_probabilities is None else score_probabilities @ np.arange(
            -config.num_stones_per_side, config.num_stones_per_side + 1
        )
    )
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
        np.tile(score_probabilities, (len(visited), 1))
        if score_probabilities is not None else None,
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
    visited, before_final, final_throws = _rollout_until_final_throw(
        start_states, team0_policy, team1_policy, config=config, rng=rng
    )
    outcomes = _run_physics_requests([
        _final_outcome_request(before_final, final_throws, config.perturbations)
    ])[0]
    after_model_throws = [
        states for states in visited[1:]
        if model_team is None or int(states.stone_teams()[0, -1]) == model_team
    ]
    return label_visited_states(
        after_model_throws, before_final, config=config,
        score_probabilities=_final_score_distribution(outcomes, config),
    )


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
        np.concatenate([batch.score_targets() for batch in batches]),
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
    max_batch_rows: int | None = _SELF_PLAY_PHYSICS_BATCH_ROWS,
) -> list[state.SheetStates]:
    """Run independent throws together, without disk caching.

    ``max_batch_rows=None`` combines all independent requests in this stage
    into one physics call. A positive cap remains available for profiling.
    """
    if max_batch_rows is not None and max_batch_rows <= 0:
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
            count = (
                total_rows - offset
                if max_batch_rows is None
                else min(max_batch_rows - pending_rows, total_rows - offset)
            )
            indices = np.arange(offset, offset + count)
            pending_states.append(state.take_sheet_states(base_states, indices))
            pending_throws.append(_slice_throws(throws, offset, offset + count))
            pending_owners.append((owner, count))
            pending_rows += count
            offset += count
            if max_batch_rows is not None and pending_rows == max_batch_rows:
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
    if policy == "safe_greedy":
        return scoring.get_safe_net_score(candidate_states, team)
    if policy != "greedy":
        raise ValueError(f"unknown throw policy {policy!r}")
    return scoring.get_net_score_for_team(candidate_states, team)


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
        active: list[
            tuple[
                int,
                np.ndarray,
                state.SheetStates,
                int,
                str,
                state.Throws,
                state.Throws,
            ]
        ] = []
        selections: list[state.Throws] = []
        for group_index, group in enumerate(groups):
            group.visited.append(group.current)
            team = int(group.current.next_team_to_play()[0])
            policy = (
                "greedy"
                if final_throw
                else (group.team0_policy if team == 0 else group.team1_policy)
            )
            num_games = group.current.x.shape[0]
            mask = _random_mask(num_games, config.epsilon if policy == "model" else 0, rng)
            random_indices = np.flatnonzero(mask)
            search_indices = np.flatnonzero(~mask)
            selected = state.Throws(
                np.empty(num_games), np.empty(num_games),
                np.empty(num_games, dtype=int), np.empty(num_games, dtype=int),
            )
            selections.append(selected)
            if random_indices.size:
                _assign_throws(selected, random_indices, RandomThrows(
                    rng, random_indices.size
                ).get_throws(team))
            if not search_indices.size:
                continue
            search_states = state.take_sheet_states(group.current, search_indices)
            searcher = group.final_searcher if final_throw else group.searcher
            grid_throws = searcher.get_throws(team)
            candidate_throws = physics_grid.repeat_grid_throws(
                grid_throws, search_states.x.shape[0]
            )
            active.append(
                (
                    group_index,
                    search_indices,
                    search_states,
                    team,
                    policy,
                    candidate_throws,
                    grid_throws,
                )
            )

        exact = []
        grid_caches = []
        for active_group in active:
            search_states, grid_throws = active_group[2], active_group[6]
            if config.robust_top_fraction is None:
                exact.append(
                    physics_grid.run_grid_until_stopping(search_states, grid_throws)
                )
                grid_caches.append(None)
            else:
                exact_result, grid_cache = physics_grid.run_grid_until_stopping(
                    search_states,
                    grid_throws,
                    return_cache=True,
                    cache_angle_margin_deg=max(
                        abs(offset)
                        for offset in config.perturbations.angle_offsets_deg
                    ),
                )
                exact.append(exact_result)
                grid_caches.append(grid_cache)
        prepared_batches = []
        prepared_owners = []
        can_reuse_grid_cache = bool(grid_caches) and all(
            cache is not None for cache in grid_caches
        )
        for index, (
            group_index,
            search_indices,
            search_states,
            team,
            policy,
            candidates,
            grid_throws,
        ) in enumerate(active):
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
                num_states = search_states.x.shape[0]
                num_candidates = grid_throws.angle_deg.size
                winners = exact_scores.reshape(num_candidates, num_states).argmax(axis=0)
                chosen = winners * num_states + np.arange(num_states)
                selected = state.Throws(
                    angle_deg=candidates.angle_deg[chosen],
                    speed=candidates.speed[chosen],
                    turn=candidates.turn[chosen],
                    team=candidates.team[chosen],
                )
                _assign_throws(selections[group_index], search_indices, selected)
            else:
                prepared = prepare_robust_throw_selection(
                    sheet_states=search_states,
                    candidate_throws=candidates,
                    exact_scores=exact_scores,
                    perturbations=config.perturbations,
                    top_fraction=config.robust_top_fraction,
                    include_noisy_states=not can_reuse_grid_cache,
                )
                prepared_batches.append(prepared)
                prepared_owners.append(index)

        if prepared_batches:
            prepared_owners_and_caches = [
                (owner, grid_caches[owner]) for owner in prepared_owners
            ]
            if all(cache is not None for _, cache in prepared_owners_and_caches):
                noisy_results = [
                    physics_grid.run_perturbed_grid_until_stopping(
                        prepared.sheet_states,
                        active[owner][6],
                        prepared.noisy_throws,
                        prepared.candidate_indices,
                        prepared.perturbed_probabilities.size,
                        cache,
                        max_batch_rows=_SELF_PLAY_PHYSICS_BATCH_ROWS,
                    )
                    for prepared, (owner, cache) in zip(
                        prepared_batches, prepared_owners_and_caches
                    )
                ]
            else:
                if any(prepared.noisy_states is None for prepared in prepared_batches):
                    raise AssertionError(
                        "uncached robust physics requires prepared noisy sheet states"
                    )
                noisy_results = _run_physics_requests([
                    (prepared.noisy_states, prepared.noisy_throws)
                    for prepared in prepared_batches
                ])
            for prepared, owner, noisy_states in zip(
                prepared_batches, prepared_owners, noisy_results
            ):
                group_index, search_indices, _, team, policy, _, _ = active[owner]
                noisy_scores = _policy_outcome_scores(
                    policy=policy,
                    team=team,
                    candidate_states=noisy_states,
                    model=model,
                    normalizer=normalizer,
                    config=config,
                )
                selected = finish_robust_throw_selection(
                    prepared,
                    noisy_scores,
                    randomly_pick_between_top_n=2,
                    random_candidates_must_be_within=0.1,
                    rng=rng,
                    temperature=(
                        config.exploration_temperature if policy == "model" else None
                    ),
                )[0]
                _assign_throws(selections[group_index], search_indices, selected)

        if final_throw:
            outcomes = _run_physics_requests([
                _final_outcome_request(group.current, selected, config.perturbations)
                for group, selected in zip(groups, selections)
            ])
            final_distributions = [
                _final_score_distribution(result, config) for result in outcomes
            ]
            break

        rollout_requests = []
        for group, selected in zip(groups, selections):
            sampled = perturb_throws(selected, config.perturbations, rng)
            rollout_requests.append((group.current, sampled))
        next_states = _run_physics_requests(rollout_requests)
        for group, next_state in zip(groups, next_states):
            group.current = next_state

    batches = []
    for group, distribution in zip(groups, final_distributions):
        after_model_throws = [
            states for states in group.visited[1:]
            if (group.team0_policy, group.team1_policy)[
                int(states.stone_teams()[0, -1])
            ] == "model"
        ]
        batches.append(label_visited_states(
            after_model_throws, group.current, config=config,
            score_probabilities=distribution,
        ))
    states = state.concat([batch.sheet_states for batch in batches])
    scores = np.concatenate([batch.final_scores for batch in batches])
    if scores.size == 0:
        raise ValueError("No model throws available for training in generated games")
    return seq.SequentialDataset(
        states, scores, config.max_stones, config.num_stones_per_side,
        np.concatenate([batch.thrown_counts() for batch in batches]),
        _ROW_SELECTION,
        np.concatenate([batch.score_targets() for batch in batches]),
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
    retain_late_afterstates: bool = False,
    last_afterstate_halflife: float | None = None,
) -> seq.SequentialDataset:
    """Sample previous rows, optionally treating the last afterstate differently."""
    if halflife < 0:
        raise ValueError("halflife must be non-negative")
    if last_afterstate_halflife is not None and (
        not np.isfinite(last_afterstate_halflife) or last_afterstate_halflife < 0
    ):
        raise ValueError("last_afterstate_halflife must be finite and non-negative")
    if retain_late_afterstates and last_afterstate_halflife is not None:
        raise ValueError("cannot combine indefinite and last-afterstate retention")
    if halflife == 0 and not retain_late_afterstates and last_afterstate_halflife in (None, 0):
        return new_data
    probability = 0.0 if halflife == 0 else 2.0 ** (-1.0 / halflife)
    probabilities = np.full(previous.final_scores.size, probability)
    if last_afterstate_halflife is not None:
        last_probability = (
            0.0 if last_afterstate_halflife == 0
            else 2.0 ** (-1.0 / last_afterstate_halflife)
        )
        probabilities[previous.thrown_counts() == new_data.max_stones - 1] = last_probability
    keep = rng.random(previous.final_scores.size) < probabilities
    if retain_late_afterstates:
        thrown = previous.thrown_counts()
        keep |= (thrown == new_data.max_stones - 2) | (
            thrown == new_data.max_stones - 1
        )
    retained = state.take_sheet_states(previous.sheet_states, np.flatnonzero(keep))
    combined_states = state.concat([new_data.sheet_states, retained])
    combined_scores = np.concatenate([new_data.final_scores, previous.final_scores[keep]])
    return seq.SequentialDataset(
        combined_states, combined_scores, new_data.max_stones, new_data.num_stones_per_side,
        np.concatenate([new_data.thrown_counts(), previous.thrown_counts()[keep]]),
        _ROW_SELECTION,
        np.concatenate([new_data.score_targets(), previous.score_targets()[keep]])
        if new_data.score_probabilities is not None or previous.score_probabilities is not None
        else None,
    )


def train_from_weights(
    model,
    normalizer: dataset.Normalizer,
    data: seq.SequentialDataset,
    *,
    config: SelfPlayConfig,
    seed: int,
) -> tuple[object, dataset.Normalizer, list[EpochMetrics]]:
    """Train in-place, optionally retaining the supplied checkpoint normalizer."""
    if config.training_iterations < 1:
        raise ValueError("training_iterations must be positive")
    training_data = data.training_data(
        normalizer if config.freeze_normalizer else None
    )
    loss = nn.SoftmaxCrossEntropyLoss()
    targets = np.asarray(data.final_scores, dtype=float)
    epoch_metrics: list[EpochMetrics] = []
    for iteration in range(config.training_iterations):
        learning_rate = config.learning_rate
        if config.learning_rate_schedule == "cosine":
            learning_rate *= 0.5 * (
                1.0 + np.cos(np.pi * iteration / config.training_iterations)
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
    checkpoint_evaluator: Callable[[Path], str] | None = None,
) -> dict[int, SelfPlayIteration]:
    """Run self-play, retaining datasets in artifact_dir and weights in weights_dir.

    A None initial_dataset_path trains the first iteration on new rows only.
    Progress and estimated remaining time are printed after each checkpoint.
    An optional evaluator receives the saved checkpoint and returns progress text.
    """
    artifact_dir = Path(artifact_dir)
    weights_dir = Path(weights_dir) if weights_dir is not None else None
    retention_marker = artifact_dir / "late_retention.json"
    if config.retain_late_afterstates:
        if resume_from is None and initial_dataset_path is not None:
            raise ValueError(
                "late retention requires a new run without an initial dataset"
            )
        if resume_from is not None:
            if not retention_marker.is_file():
                raise ValueError(
                    "late retention can only resume a run started with late retention"
                )
            marker = json.loads(retention_marker.read_text())
            if (
                marker.get("max_stones") != config.max_stones
                or marker.get("safe_greedy_only") is not True
                or not isinstance(marker.get("completed_through"), int)
                or marker["completed_through"] < resume_from
            ):
                raise ValueError("late retention history is incompatible with this run")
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
            previous.score_probabilities,
        )

    artifact_dir.mkdir(parents=True, exist_ok=True)
    if config.retain_late_afterstates and resume_from is None:
        seq.save_metadata(retention_marker, {
            "max_stones": config.max_stones, "safe_greedy_only": True,
            "completed_through": 0,
        })
    elif not config.retain_late_afterstates and retention_marker.exists():
        seq.save_metadata(retention_marker, {
            "max_stones": config.max_stones, "safe_greedy_only": False,
        })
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
                    "Weighted distribution of team-0 final net scores across final-throw "
                    "release perturbations, copied to selected after-throw states."
                ),
                "replay_label_note": (
                    "Older retained sampled-score rows remain one-hot targets."
                ),
                "retained_previous_row_probability": config.retention_probability(),
                "earlier_halflife_final": config.earlier_halflife_final,
                "retain_late_afterstates": config.retain_late_afterstates,
                "last_afterstate_halflife": config.last_afterstate_halflife,
                "retention_note": (
                    "Rows after the last two model-controlled turns are retained "
                    "indefinitely; the probability applies to earlier rows."
                    if config.retain_late_afterstates
                    else "Rows after the penultimate throw use last_afterstate_halflife; other rows use the iteration's halflife."
                    if config.last_afterstate_halflife is not None
                    else "The retention probability applies to all previous rows."
                ),
                "throw_search": {
                    "grid_size": list(config.grid_size),
                    "robust_top_fraction": config.robust_top_fraction,
                    "exploration_temperature": config.exploration_temperature,
                    "epsilon": config.epsilon,
                    "epsilon_halflife": config.epsilon_halflife,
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
                "learning_rate_schedule": config.learning_rate_schedule,
                "normalizer_mode": (
                    "frozen from the supplied checkpoint"
                    if config.freeze_normalizer
                    else "refit from the combined training data for each checkpoint"
                ),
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
        iteration_epsilon = config.epsilon_for_iteration(i)
        iteration_halflife = config.halflife_for_iteration(i)
        generated = generate_training_batch(
            model, normalizer, config=replace(config, epsilon=iteration_epsilon), rng=rng
        )
        combined = (
            generated if previous is None
            else retain_and_combine(
                previous, generated, halflife=iteration_halflife, rng=rng,
                retain_late_afterstates=config.retain_late_afterstates,
                last_afterstate_halflife=config.last_afterstate_halflife,
            )
        )
        model, normalizer, epoch_metrics = train_from_weights(
            model, normalizer, combined, config=config, seed=seed + i
        )
        losses = [float(entry["cross_entropy"]) for entry in epoch_metrics]
        r_squared = [entry["r_squared"] for entry in epoch_metrics]
        mse = [float(entry["mse"]) for entry in epoch_metrics]
        seq.write_sequential_dataset(artifact_dir / f"D_{i}.npz", generated)
        seq.write_sequential_dataset(artifact_dir / f"X_{i}.npz", combined)
        checkpoint_dir = (
            weights_dir / "checkpoints" if weights_dir is not None else artifact_dir
        )
        checkpoint_path = checkpoint_dir / f"m_{i}.npz"
        seq.write_model(checkpoint_path, model, normalizer)
        if config.retain_late_afterstates:
            seq.save_metadata(retention_marker, {
                "max_stones": config.max_stones, "safe_greedy_only": True,
                "completed_through": i,
            })
        record: SelfPlayIteration = {
            "new_rows": generated.final_scores.size,
            "training_rows": combined.final_scores.size,
            "epsilon": iteration_epsilon,
            "replay_halflife": iteration_halflife,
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
        evaluation_text = (
            f" | {checkpoint_evaluator(checkpoint_path)}"
            if checkpoint_evaluator is not None else ""
        )
        checkpoint_at = perf_counter()
        elapsed = checkpoint_at - started_at
        remaining = elapsed / (i - start + 1) * (config.num_iterations - i)
        loss_text = f"{losses[-1]:.4f}" if losses else "n/a"
        training_rows = combined.final_scores.size
        replay_rows = training_rows - generated.final_scores.size
        updates = (
            (training_rows + config.batch_size - 1) // config.batch_size
        ) * config.training_iterations
        late_rows = int(np.count_nonzero(
            (combined.thrown_counts() == config.max_stones - 2)
            | (combined.thrown_counts() == config.max_stones - 1)
        ))
        print(
            f"Checkpoint {i}/{config.num_iterations} saved | "
            f"rows {training_rows} ({generated.final_scores.size} new, "
            f"{replay_rows} replay; {late_rows} late total) | "
            f"updates {updates} | epsilon {iteration_epsilon:.4f} | "
            f"replay half-life {iteration_halflife:.3f} | training cross-entropy {loss_text}{evaluation_text} | "
            f"iteration {timedelta(seconds=round(checkpoint_at - last_checkpoint_at))} | "
            f"elapsed {timedelta(seconds=round(elapsed))} | "
            f"ETA (average) {timedelta(seconds=round(remaining))}",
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
