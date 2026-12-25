"""Shared score and throw-selection helpers for self-play workflows."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

import dataset
import physics
import physics_grid
import scoring
import sequential_training as seq
import state
from bot import (
    RobustThrowSelectionBatch, ThrowPerturbations, ThrowsGridSearcher,
    select_robust_throws,
)

DEFAULT_ROBUST_TOP_FRACTION = 0.05
DEFAULT_EXPLORATION_TEMPERATURE = 0.03

ThrowPolicy = Callable[[state.SheetStates, int], state.Throws]


def _model_scores(model, normalizer, sheet_states, max_stones: int) -> np.ndarray:
    features = seq.raw_padded_sheet_state_features(sheet_states, max_stones)
    outputs = model.run(normalizer.normalize(features)[:, :, None])
    return model.expected_score(outputs)


def _choose_throw(
    sheet_states: state.SheetStates,
    team: int,
    searcher: ThrowsGridSearcher,
    exact_score,
    perturbed_score,
    perturbations: ThrowPerturbations,
    robust_top_fraction: float | None,
    rng: np.random.Generator | None = None,
    temperature: float | None = None,
    on_selection: Callable[
        [RobustThrowSelectionBatch, np.ndarray, np.ndarray], None
    ] | None = None,
) -> state.Throws:
    grid_throws = searcher.get_throws(team)
    candidates = physics_grid.repeat_grid_throws(
        grid_throws, sheet_states.x.shape[0]
    )
    candidate_states = physics_grid.run_grid_until_stopping(
        sheet_states, grid_throws
    )
    exact_scores = np.asarray(exact_score(candidate_states)).reshape(-1)
    if robust_top_fraction is None:
        if temperature is not None:
            raise ValueError("temperature requires robust_top_fraction")
        num_states = sheet_states.x.shape[0]
        winners = exact_scores.reshape(-1, num_states).argmax(axis=0)
        indices = winners * num_states + np.arange(num_states)
        return state.Throws(
            angle_deg=candidates.angle_deg[indices], speed=candidates.speed[indices],
            turn=candidates.turn[indices],
            team=candidates.team[indices],
        )

    def score_from_base(base_states, throws):
        return perturbed_score(
            physics.run_until_stopping(
                sheet_states=state.add_stones_from_throws(base_states, throws)
            )
        )

    return select_robust_throws(
        sheet_states=sheet_states,
        candidate_throws=candidates,
        exact_scores=exact_scores,
        scoring_function=score_from_base,
        perturbations=perturbations,
        top_fraction=robust_top_fraction,
        rng=rng,
        temperature=temperature,
        on_selection=on_selection,
    )


def model_throw_policy(
    model,
    normalizer: dataset.Normalizer,
    searcher: ThrowsGridSearcher,
    *,
    max_stones: int,
    perturbations: ThrowPerturbations,
    robust_top_fraction: float | None,
    rng: np.random.Generator | None = None,
    temperature: float | None = None,
    on_selection: Callable[
        [RobustThrowSelectionBatch, np.ndarray, np.ndarray], None
    ] | None = None,
) -> ThrowPolicy:
    """Robust grid search that ranks candidates by the value network."""

    def policy(states, team):
        def utility(candidate_states):
            scores = _model_scores(
                model, normalizer,
                candidate_states, max_stones,
            )
            return scores if team == 0 else -scores

        return _choose_throw(
            states, team, searcher, utility, utility,
            perturbations, robust_top_fraction, rng, temperature, on_selection,
        )

    return policy


def greedy_throw_policy(
    searcher: ThrowsGridSearcher,
    *,
    perturbations: ThrowPerturbations,
    robust_top_fraction: float | None,
    rng: np.random.Generator | None = None,
) -> ThrowPolicy:
    """Robust grid search that ranks candidates by the actual resulting score."""

    def policy(states, team):
        def utility(candidate_states):
            return scoring.get_net_score_for_team(candidate_states, team)

        return _choose_throw(
            states, team, searcher, utility, utility,
            perturbations, robust_top_fraction, rng,
        )

    return policy


def safe_greedy_throw_policy(
    searcher: ThrowsGridSearcher,
    *,
    max_stones: int,
    perturbations: ThrowPerturbations,
    robust_top_fraction: float | None,
    rng: np.random.Generator | None = None,
) -> ThrowPolicy:
    """Greedy that averages the score with its worst case if one of our house stones is removed.

    The final throw of the game uses plain greedy.
    """
    plain_policy = greedy_throw_policy(
        searcher, perturbations=perturbations,
        robust_top_fraction=robust_top_fraction, rng=rng,
    )

    def policy(states, team):
        if states.x.shape[1] == max_stones - 1:
            return plain_policy(states, team)

        def utility(candidate_states):
            return 0.5 * (
                scoring.get_net_score_for_team(candidate_states, team)
                + scoring.get_worst_net_score_if_own_house_stone_removed(candidate_states, team)
            )

        return _choose_throw(
            states, team, searcher, utility, utility,
            perturbations, robust_top_fraction, rng,
        )

    return policy
