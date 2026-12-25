import numpy as np
import math
from dataclasses import dataclass
from typing import Callable, Protocol

from numba import njit, prange

from state import (
    Throw,
    Throws,
    SheetStates,
    Velocities,
    add_new_stone,
    add_stones_from_throws,
    tile_sheet_states,
    take_sheet_states,
    empty_board,
)

from dataset import Normalizer

from constants import (
    min_release_angle,
    max_release_angle,
    min_release_speed,
    max_release_speed,
    turn_options,
    value_network_weights_path,
)

import nn
import scoring
import physics
import physics_grid
import curling_nn


class CurlingPolicy(Protocol):
    def make_throws(
        self, sheet_states: SheetStates, team: int, rng: np.random.Generator
    ) -> Throws: ...


@dataclass(frozen=True)
class ThrowPerturbations:
    """Discrete release outcomes used to rank candidate throws.

    Outcome i shifts the angle by `angle_offsets_deg[i]` and the speed by
    `speed_offsets[i]` (zeros if omitted), with chance `probabilities[i]`.
    Exactly one outcome must be the unperturbed (0, 0) release.
    """

    angle_offsets_deg: tuple[float, ...]
    probabilities: tuple[float, ...]
    speed_offsets: tuple[float, ...] | None = None

    def __post_init__(self):
        if self.speed_offsets is None:
            object.__setattr__(self, "speed_offsets", (0.0,) * len(self.angle_offsets_deg))
        speed_offsets = self.speed_offsets
        assert speed_offsets is not None
        if not (
            len(self.angle_offsets_deg) == len(self.probabilities) == len(speed_offsets)
        ):
            raise ValueError("offsets and probabilities must have the same length")
        if not self.probabilities or not float(np.isclose(sum(self.probabilities), 1.0)):
            raise ValueError("perturbation probabilities must sum to one")
        if self.exact_outcome_indices().size != 1:
            raise ValueError("exactly one perturbation outcome must be unperturbed")

    def exact_outcome_indices(self) -> np.ndarray:
        speed_offsets = self.speed_offsets
        assert speed_offsets is not None
        no_change = (np.asarray(self.angle_offsets_deg) == 0.0) & (
            np.asarray(speed_offsets) == 0.0
        )
        return np.flatnonzero(no_change)

    def probability_of(self, angle_offset_deg: float, speed_offset: float) -> float:
        speed_offsets = self.speed_offsets
        assert speed_offsets is not None
        match = np.isclose(np.asarray(self.angle_offsets_deg), angle_offset_deg) & np.isclose(
            np.asarray(speed_offsets), speed_offset
        )
        return float(np.asarray(self.probabilities)[match][0])


DEFAULT_THROW_PERTURBATIONS = ThrowPerturbations(
    angle_offsets_deg=(0.0, -0.2, 0.2, -0.4, 0.4, 0.0, 0.0, 0.0, 0.0),
    probabilities=(0.3, 0.15, 0.15, 0.05, 0.05, 0.1, 0.1, 0.05, 0.05),
    speed_offsets=(0.0, 0.0, 0.0, 0.0, 0.0, -0.02, 0.02, -0.04, 0.04),
)


@dataclass
class RobustThrowSelectionBatch:
    """Prepared perturbation simulations for a robust throw selection."""

    sheet_states: SheetStates
    candidate_throws: Throws
    scores: np.ndarray
    top_candidates: np.ndarray
    candidate_indices: np.ndarray
    selected_exact_scores: np.ndarray
    noisy_throws: Throws
    noisy_states: SheetStates | None
    probabilities: np.ndarray
    exact_offset: int
    perturbed_probabilities: np.ndarray
    num_selected: int
    num_sims: int


@njit(cache=True, parallel=True)
def _expand_robust_perturbation_rows_kernel(
    top_candidates,
    scores,
    num_sims,
    num_perturbed,
    candidate_angle,
    candidate_speed,
    candidate_turn,
    candidate_team,
    angle_offsets,
    speed_offsets,
    candidate_indices,
    selected_exact_scores,
    noisy_angle,
    noisy_speed,
    noisy_turn,
    noisy_team,
):
    """Fuse candidate/state mapping and expansion into perturbed throw rows."""
    num_selected = top_candidates.shape[0]
    for selected_state in prange(num_selected * num_sims):
        selected_index = selected_state // num_sims
        state_index = selected_state - selected_index * num_sims
        candidate_index = top_candidates[selected_index, state_index]
        candidate_row = candidate_index * num_sims + state_index
        candidate_indices[selected_state] = candidate_row
        selected_exact_scores[selected_state] = scores[
            candidate_index, state_index
        ]
        noisy_start = selected_state * num_perturbed
        for perturb_index in range(num_perturbed):
            row = noisy_start + perturb_index
            noisy_angle[row] = candidate_angle[candidate_row] + angle_offsets[
                perturb_index
            ]
            noisy_speed[row] = candidate_speed[candidate_row] + speed_offsets[
                perturb_index
            ]
            noisy_turn[row] = candidate_turn[candidate_row]
            noisy_team[row] = candidate_team[candidate_row]


def prepare_robust_throw_selection(
    *,
    sheet_states: SheetStates,
    candidate_throws: Throws,
    exact_scores: np.ndarray,
    perturbations: ThrowPerturbations = DEFAULT_THROW_PERTURBATIONS,
    top_fraction: float = 0.05,
    include_noisy_states: bool = True,
) -> RobustThrowSelectionBatch:
    """Prepare the non-exact outcome rows without running their simulations.

    Callers that have several independent throw searches can concatenate the
    returned ``noisy_states`` and ``noisy_throws`` arrays, simulate them once,
    then pass each result slice to :func:`finish_robust_throw_selection`.
    """
    num_sims = sheet_states.x.shape[0]
    if num_sims == 0:
        raise ValueError("robust selection batches require at least one state")
    if candidate_throws.angle_deg.size % num_sims:
        raise ValueError("candidate throws must contain the same count for every state")
    if not 0 < top_fraction <= 1:
        raise ValueError("top_fraction must be in (0, 1]")

    num_candidates = candidate_throws.angle_deg.size // num_sims
    scores = np.asarray(exact_scores).reshape(num_candidates, num_sims)
    num_selected = max(1, math.ceil(num_candidates * top_fraction))
    top_candidates = np.argsort(scores, axis=0)[-num_selected:]
    probabilities = np.asarray(perturbations.probabilities)
    exact_offset = int(perturbations.exact_outcome_indices()[0])
    perturbed_angles = np.delete(
        np.asarray(perturbations.angle_offsets_deg), exact_offset
    )
    perturbed_speeds = np.delete(
        np.asarray(perturbations.speed_offsets), exact_offset
    )
    perturbed_probabilities = np.delete(probabilities, exact_offset)
    num_perturbed = perturbed_probabilities.size
    candidate_indices = np.empty(top_candidates.size, dtype=np.int64)
    selected_exact_scores = np.empty(top_candidates.size, dtype=np.float64)
    noisy_throws = Throws(
        angle_deg=np.empty(candidate_indices.size * num_perturbed, dtype=np.float64),
        speed=np.empty(candidate_indices.size * num_perturbed, dtype=np.float64),
        turn=np.empty(
            candidate_indices.size * num_perturbed,
            dtype=candidate_throws.turn.dtype,
        ),
        team=np.empty(
            candidate_indices.size * num_perturbed,
            dtype=candidate_throws.team.dtype,
        ),
    )
    _expand_robust_perturbation_rows_kernel(
        np.ascontiguousarray(top_candidates, dtype=np.int64),
        np.ascontiguousarray(scores, dtype=np.float64),
        num_sims,
        num_perturbed,
        np.ascontiguousarray(candidate_throws.angle_deg, dtype=np.float64),
        np.ascontiguousarray(candidate_throws.speed, dtype=np.float64),
        np.ascontiguousarray(candidate_throws.turn),
        np.ascontiguousarray(candidate_throws.team),
        np.ascontiguousarray(perturbed_angles, dtype=np.float64),
        np.ascontiguousarray(perturbed_speeds, dtype=np.float64),
        candidate_indices,
        selected_exact_scores,
        noisy_throws.angle_deg,
        noisy_throws.speed,
        noisy_throws.turn,
        noisy_throws.team,
    )
    noisy_states = None
    if include_noisy_states:
        noisy_state_indices = np.repeat(candidate_indices % num_sims, num_perturbed)
        noisy_states = take_sheet_states(sheet_states, noisy_state_indices)
    return RobustThrowSelectionBatch(
        sheet_states=sheet_states,
        candidate_throws=candidate_throws,
        scores=scores,
        top_candidates=top_candidates,
        candidate_indices=candidate_indices,
        selected_exact_scores=selected_exact_scores,
        noisy_throws=noisy_throws,
        noisy_states=noisy_states,
        probabilities=probabilities,
        exact_offset=exact_offset,
        perturbed_probabilities=perturbed_probabilities,
        num_selected=num_selected,
        num_sims=num_sims,
    )


def finish_robust_throw_selection(
    prepared: RobustThrowSelectionBatch,
    noisy_scores: np.ndarray,
    *,
    randomly_pick_between_top_n: int = 2,
    random_candidates_must_be_within: float = 0.1,
    rng: np.random.Generator | None = None,
    temperature: float | None = None,
    on_selection: Callable[
        [RobustThrowSelectionBatch, np.ndarray, np.ndarray], None
    ] | None = None,
) -> tuple[Throws, np.ndarray, np.ndarray]:
    """Finish a prepared robust search from its simulated perturbed scores."""
    if randomly_pick_between_top_n < 1:
        raise ValueError("randomly_pick_between_top_n must be >= 1")
    if temperature is not None and temperature <= 0:
        raise ValueError("temperature must be positive")
    if rng is None:
        rng = np.random.default_rng()

    num_perturbed = prepared.perturbed_probabilities.size
    noisy_scores = np.asarray(noisy_scores).reshape(
        prepared.candidate_indices.size, num_perturbed
    )
    weighted_scores = (
        prepared.probabilities[prepared.exact_offset]
        * prepared.selected_exact_scores
        + noisy_scores @ prepared.perturbed_probabilities
    ).reshape(prepared.num_selected, prepared.num_sims)
    cols = np.arange(prepared.num_sims)
    if temperature is None:
        n_pick = min(randomly_pick_between_top_n, prepared.num_selected)
        order = np.argsort(weighted_scores, axis=0)[-n_pick:]
        top_values = weighted_scores[order, cols]
        eligible = top_values >= top_values.max(axis=0) - random_candidates_must_be_within
        keys = np.where(eligible, rng.random(eligible.shape), -1.0)
        winners = order[keys.argmax(axis=0), cols]
    else:
        logits = weighted_scores / temperature
        winners = (logits + rng.gumbel(size=logits.shape)).argmax(axis=0)
    chosen = (
        prepared.top_candidates[winners, np.arange(prepared.num_sims)]
        * prepared.num_sims
        + np.arange(prepared.num_sims)
    )
    if on_selection is not None:
        on_selection(prepared, weighted_scores, chosen)
    return (
        Throws(
            angle_deg=prepared.candidate_throws.angle_deg[chosen],
            speed=prepared.candidate_throws.speed[chosen],
            turn=prepared.candidate_throws.turn[chosen],
            team=prepared.candidate_throws.team[chosen],
        ),
        prepared.scores.ravel()[chosen],
        weighted_scores[winners, np.arange(prepared.num_sims)],
    )


def perturb_throws(
    throws: Throws,
    perturbations: ThrowPerturbations = DEFAULT_THROW_PERTURBATIONS,
    rng: np.random.Generator | None = None,
) -> Throws:
    """Sample one release outcome (angle and speed offset) per throw."""
    rng = rng if rng is not None else np.random.default_rng()
    outcomes = rng.choice(
        len(perturbations.probabilities),
        size=len(throws.angle_deg),
        p=perturbations.probabilities,
    )
    return Throws(
        angle_deg=np.asarray(throws.angle_deg)
        + np.asarray(perturbations.angle_offsets_deg)[outcomes],
        speed=np.asarray(throws.speed) + np.asarray(perturbations.speed_offsets)[outcomes],
        turn=throws.turn,
        team=throws.team,
    )


def perturb_throw(
    throw: Throw,
    perturbations: ThrowPerturbations = DEFAULT_THROW_PERTURBATIONS,
) -> Throw:
    """Sample a release from the fixed perturbation distribution."""
    outcome = int(np.random.choice(len(perturbations.probabilities), p=perturbations.probabilities))
    return Throw(
        angle_deg=throw.angle_deg + perturbations.angle_offsets_deg[outcome],
        speed=throw.speed + perturbations.speed_offsets[outcome],
        turn=throw.turn,
        team=throw.team,
    )


def _select_robust_throws_and_scores(
    *,
    sheet_states: SheetStates,
    candidate_throws: Throws,
    exact_scores: np.ndarray,
    scoring_function: Callable[[SheetStates, Throws], np.ndarray],
    perturbations: ThrowPerturbations = DEFAULT_THROW_PERTURBATIONS,
    top_fraction_to_perturb: float = 0.05,
    randomly_pick_between_top_n: int = 5,
    random_candidates_must_be_within: float = 0.1,
    rng: np.random.Generator | None = None,
    temperature: float | None = None,
    on_selection: Callable[
        [RobustThrowSelectionBatch, np.ndarray, np.ndarray], None
    ] | None = None,
) -> tuple[Throws, np.ndarray, np.ndarray]:
    """Choose top exact candidates by their weighted perturbed value.

    Candidates use the standard candidate-major, state-minor layout. Exact
    scores are supplied by the caller, so only non-exact outcomes are scored.
    Picks uniformly among the best `randomly_pick_between_top_n` candidates whose weighted value is
    within `random_candidates_must_be_within` of the best. If `temperature` is
    set, instead samples among all selected candidates with probability
    proportional to exp((value - best) / temperature).
    """
    num_sims = sheet_states.x.shape[0]
    if num_sims == 0:
        return Throws(*(np.array([]) for _ in range(4))), np.array([]), np.array([])
    prepared = prepare_robust_throw_selection(
        sheet_states=sheet_states,
        candidate_throws=candidate_throws,
        exact_scores=exact_scores,
        perturbations=perturbations,
        top_fraction=top_fraction_to_perturb,
    )
    noisy_scores = scoring_function(prepared.noisy_states, prepared.noisy_throws)
    return finish_robust_throw_selection(
        prepared,
        noisy_scores,
        randomly_pick_between_top_n=randomly_pick_between_top_n,
        random_candidates_must_be_within=random_candidates_must_be_within,
        rng=rng,
        temperature=temperature,
        on_selection=on_selection,
    )


def select_robust_throws(
    *,
    sheet_states: SheetStates,
    candidate_throws: Throws,
    exact_scores: np.ndarray,
    scoring_function: Callable[[SheetStates, Throws], np.ndarray],
    perturbations: ThrowPerturbations = DEFAULT_THROW_PERTURBATIONS,
    top_fraction: float = 0.05,
    randomly_pick_between_top_n: int = 2,
    random_candidates_must_be_within: float = 0.1,
    rng: np.random.Generator | None = None,
    temperature: float | None = None,
    on_selection: Callable[
        [RobustThrowSelectionBatch, np.ndarray, np.ndarray], None
    ] | None = None,
) -> Throws:
    """Choose top exact candidates by their weighted perturbed value."""
    selected_throws, _, _ = _select_robust_throws_and_scores(
        sheet_states=sheet_states,
        candidate_throws=candidate_throws,
        exact_scores=exact_scores,
        scoring_function=scoring_function,
        perturbations=perturbations,
        top_fraction_to_perturb=top_fraction,
        randomly_pick_between_top_n=randomly_pick_between_top_n,
        random_candidates_must_be_within=random_candidates_must_be_within,
        rng=rng,
        temperature=temperature,
        on_selection=on_selection,
    )
    return selected_throws


class ThrowSearcher(Protocol):
    def get_throws(self, team: int) -> Throws: ...

    def get_throws_for_num_sims(self, *, team: int, sheet_states: SheetStates) -> tuple[Throws, SheetStates]: ...


def _tile_throws_and_states(
    throws: Throws, sheet_states: SheetStates
) -> tuple[Throws, SheetStates]:
    num_sims = sheet_states.x.shape[0]
    n_throws = throws.angle_deg.size
    tiled_throws = Throws(
        angle_deg=np.repeat(throws.angle_deg, num_sims),
        speed=np.repeat(throws.speed, num_sims),
        turn=np.repeat(throws.turn, num_sims),
        team=np.repeat(throws.team, num_sims),
    )
    tiled_sheet_states = tile_sheet_states(sheet_states, n_throws)
    return tiled_throws, tiled_sheet_states


class ThrowsGridSearcher(ThrowSearcher):
    def __init__(
        self,
        num_angles: int,
        num_speeds: int,
        rng: np.random.Generator | None = None,
    ):
        self.num_angles = num_angles
        self.num_speeds = num_speeds
        self.rng = rng if rng is not None else np.random.default_rng()

    def _shifted_linspace(self, low: float, high: float, num: int) -> np.ndarray:
        # Random shift in [0, grid width) per dimension; clipped to stay in bounds.
        step = (high - low) / (num - 1) if num > 1 else 0.0
        offset = self.rng.uniform(0.0, step) if step > 0 else 0.0
        return np.minimum(np.linspace(low, high, num) + offset, high)

    def get_throws(self, team: int):
        angle_options = self._shifted_linspace(min_release_angle, max_release_angle, self.num_angles)
        speed_options = self._shifted_linspace(min_release_speed, max_release_speed, self.num_speeds)
        angles, speeds, turns = np.meshgrid(
            angle_options, speed_options, turn_options, indexing='ij'
        )

        return Throws(
            angle_deg=angles.flatten(),
            speed=speeds.flatten(),
            turn=turns.flatten(),
            team=np.ones(angles.size, dtype=int) * team
        )

    def get_throws_for_num_sims(self, *, team: int, sheet_states: SheetStates) -> tuple[Throws, SheetStates]:
        return _tile_throws_and_states(self.get_throws(team), sheet_states)


class RandomThrows(ThrowSearcher):
    def __init__(self, rng: np.random.Generator, n_throws_to_generate: int):
        self.rng = rng
        self.n_throws_to_generate = n_throws_to_generate

    def get_throws(self, team: int):
        return Throws(
            angle_deg=self.rng.uniform(
                min_release_angle, max_release_angle, size=self.n_throws_to_generate
            ),
            speed=self.rng.uniform(
                min_release_speed, max_release_speed, size=self.n_throws_to_generate
            ),
            turn=self.rng.choice(
                turn_options, size=self.n_throws_to_generate, replace=True
            ),
            team=np.ones(self.n_throws_to_generate, dtype=int) * team,
        )

    def get_throws_for_num_sims(self, *, team: int, sheet_states: SheetStates) -> tuple[Throws, SheetStates]:
        num_sims = sheet_states.x.shape[0]
        total_throws = num_sims * self.n_throws_to_generate
        throws = Throws(
            angle_deg=self.rng.uniform(
                min_release_angle, max_release_angle, size=total_throws
            ),
            speed=self.rng.uniform(
                min_release_speed, max_release_speed, size=total_throws
            ),
            turn=self.rng.choice(turn_options, size=total_throws, replace=True),
            team=np.ones(total_throws, dtype=int) * team,
        )
        tiled_sheet_states = tile_sheet_states(sheet_states, self.n_throws_to_generate)
        return throws, tiled_sheet_states


def score_throws_by_net_score(sheet_states: SheetStates, throws: Throws) -> np.ndarray:
    final_states = physics.run_until_stopping(
        sheet_states=add_stones_from_throws(sheet_states, throws)
    )
    return scoring.get_net_score_for_team(final_states, int(throws.team[0]))


class ArgmaxThrowPolicy(CurlingPolicy):
    def __init__(
        self,
        scoring_function: Callable[[SheetStates, Throws], np.ndarray],
        throw_searcher: ThrowSearcher,
        random_action_prob: float = 0.0,
        grid_scoring_function: Callable[[SheetStates, Throws], np.ndarray] | None = None,
    ):
        self.scoring_function = scoring_function
        self.random_action_prob = random_action_prob
        self.throw_searcher = throw_searcher
        if (
            grid_scoring_function is None
            and scoring_function is score_throws_by_net_score
        ):
            def score_grid_states(final_states, throws):
                return scoring.get_net_score_for_team(
                    final_states, int(throws.team[0])
                )

            grid_scoring_function = score_grid_states
        self.grid_scoring_function = grid_scoring_function

    @classmethod
    def max_single_turn_score(
        cls,
        throw_searcher: ThrowSearcher,
        random_action_prob: float = 0.0,
    ):
        return cls(
            scoring_function=score_throws_by_net_score,
            throw_searcher=throw_searcher,
            random_action_prob=random_action_prob,
        )

    @classmethod
    def from_value_network(
        cls,
        neural_network: curling_nn.ValueNetwork,
        normalizer: Normalizer,
        throw_searcher: ThrowSearcher,
        random_action_prob: float = 0.0,
    ):
        max_stones = neural_network.num_stones

        def score_final_states(
            final_states: SheetStates, throws: Throws
        ) -> np.ndarray:
            if final_states.x.shape[1] >= max_stones:
                # Self-play never trains on full boards; the last throw is scored exactly.
                return scoring.get_net_score_for_team(final_states, int(throws.team[0]))
            input_features = curling_nn.ValueInputFeatures.create_of_sheet_states(
                final_states, normalizer, max_stones
            )
            nn_output = neural_network.run(input_features[:, :, None])
            expected = neural_network.expected_score(nn_output)
            return np.where(throws.team == 0, 1, -1) * expected

        def scoring_function(sheet_states: SheetStates, throws: Throws) -> np.ndarray:
            final_states = physics.run_until_stopping(
                sheet_states=add_stones_from_throws(sheet_states, throws)
            )
            return score_final_states(final_states, throws)

        return cls(
            scoring_function=scoring_function,
            throw_searcher=throw_searcher,
            random_action_prob=random_action_prob,
            grid_scoring_function=score_final_states,
        )

    def make_throws_and_scores(
        self,
        sheet_states: SheetStates,
        team: int,
        rng: np.random.Generator | None = None,
        perturbations: ThrowPerturbations = DEFAULT_THROW_PERTURBATIONS,
        top_fraction: float = 0.05,
        randomly_pick_between_top_n: int = 2,
        random_candidates_must_be_within: float = 0.1,
    ) -> tuple[Throws, np.ndarray, np.ndarray]:
        if (
            isinstance(self.throw_searcher, ThrowsGridSearcher)
            and self.grid_scoring_function is not None
            and sheet_states.x.shape[0] > 0
        ):
            grid_throws = self.throw_searcher.get_throws(team)
            repeated_throws = physics_grid.repeat_grid_throws(
                grid_throws, sheet_states.x.shape[0]
            )
            tiled_starting_states = tile_sheet_states(
                sheet_states, grid_throws.angle_deg.size
            )
            final_states = physics_grid.run_grid_until_stopping(
                sheet_states, grid_throws
            )
            scores = self.grid_scoring_function(final_states, repeated_throws)
        else:
            repeated_throws, tiled_starting_states = self.throw_searcher.get_throws_for_num_sims(
                team=team, sheet_states=sheet_states
            )
            scores = self.scoring_function(tiled_starting_states, repeated_throws)
        return _select_robust_throws_and_scores(
            sheet_states=sheet_states,
            candidate_throws=repeated_throws,
            exact_scores=scores,
            scoring_function=self.scoring_function,
            perturbations=perturbations,
            top_fraction_to_perturb=top_fraction,
            randomly_pick_between_top_n=randomly_pick_between_top_n,
            random_candidates_must_be_within=random_candidates_must_be_within,
            rng=rng,
        )

    def make_throws(
        self,
        sheet_states: SheetStates,
        team: int,
        rng: np.random.Generator | None = None,
    ) -> Throws:
        throws, _, _ = self.make_throws_and_scores(sheet_states, team, rng)
        return throws


def get_throw_v_argmax(
    state: SheetStates,
    team: int,
    *,
    seed: int = 0,
    throw_searcher: ThrowSearcher | None = None,
    neural_network: curling_nn.ValueNetwork | None = None,
    normalizer: Normalizer | None = None,
) -> tuple[Throw, float, float]:
    """Suggest a throw by simulating candidates and scoring the result with V.

    The floats are (exact_score, weighted_score) for the throwing team.
    """
    if throw_searcher is None:
        throw_searcher = ThrowsGridSearcher(num_angles=20, num_speeds=20)
    if neural_network is None or normalizer is None:
        neural_network, normalizer = curling_nn.load_v_weights(
            value_network_weights_path
        )
    policy = ArgmaxThrowPolicy.from_value_network(
        neural_network=neural_network,
        normalizer=normalizer,
        throw_searcher=throw_searcher,
    )
    throws, exact_scores, weighted_scores = policy.make_throws_and_scores(
        state, team, np.random.default_rng(seed)
    )
    return (
        throws.get_throw(0),
        float(exact_scores[0]),
        float(weighted_scores[0]),
    )


def predict_score_distribution_after_throw(
    sheet_states: SheetStates,
    throw: Throw,
    *,
    neural_network: curling_nn.ValueNetwork,
    normalizer: Normalizer,
) -> np.ndarray | None:
    """Predict final-score probabilities averaged over release perturbations.

    Probabilities are ordered from the throwing team's perspective, over scores
    from -num_stones_per_side through +num_stones_per_side. The model is not
    trained to predict from a full board, so a final-throw result returns None.
    Each configured release outcome is simulated and scored by the network; the
    resulting distributions are averaged using the configured probabilities.
    """
    angle_offsets = np.asarray(DEFAULT_THROW_PERTURBATIONS.angle_offsets_deg)
    speed_offsets = np.asarray(DEFAULT_THROW_PERTURBATIONS.speed_offsets)
    weights = np.asarray(DEFAULT_THROW_PERTURBATIONS.probabilities)
    num_sims = sheet_states.x.shape[0]
    num_outcomes = angle_offsets.size

    outcome_states = tile_sheet_states(sheet_states, num_outcomes)
    outcome_throws = Throws(
        angle_deg=np.repeat(throw.angle_deg + angle_offsets, num_sims),
        speed=np.repeat(throw.speed + speed_offsets, num_sims),
        turn=np.full(num_outcomes * num_sims, throw.turn),
        team=np.full(num_outcomes * num_sims, throw.team),
    )
    final_states = physics.run_until_stopping(
        sheet_states=add_stones_from_throws(outcome_states, outcome_throws)
    )
    if final_states.x.shape[1] >= neural_network.num_stones:
        return None

    input_features = curling_nn.ValueInputFeatures.create_of_sheet_states(
        final_states, normalizer, neural_network.num_stones
    )
    logits = neural_network.run(input_features[:, :, None])
    probabilities = nn.softmax(logits).reshape(
        num_outcomes, num_sims, -1
    )
    if throw.team == 1:
        probabilities = probabilities[:, :, ::-1]
    weighted_probabilities = np.average(probabilities, axis=0, weights=weights)
    return weighted_probabilities[0].copy()


def get_throw_grid_search(state: SheetStates, team: int) -> tuple[Throw, float, float]:
    throw_searcher = ThrowsGridSearcher(num_angles=20, num_speeds=20)
    policy = ArgmaxThrowPolicy.max_single_turn_score(throw_searcher=throw_searcher)
    num_combos = (
        throw_searcher.num_angles
        * throw_searcher.num_speeds
        * len(turn_options)
    )
    print(f"Grid search: evaluating {num_combos} throws")
    throws, exact_scores, weighted_scores = policy.make_throws_and_scores(
        state, team, np.random.default_rng(0)
    )
    return (
        throws.get_throw(0),
        float(exact_scores[0]),
        float(weighted_scores[0]),
    )


def run_games(
    *,
    num_sims: int,
    num_stones_per_side: int,
    first_player: CurlingPolicy,
    second_player: CurlingPolicy,
    seed: int,
) -> list[SheetStates]:
    current_state = empty_board(num_sims)
    states = [current_state]
    rng = np.random.default_rng(seed=seed)
    for _ in range(num_stones_per_side):
        for team, player in enumerate([first_player, second_player]):
            throws = player.make_throws(states[-1], team, rng)
            current_state = physics.run_until_stopping(
                sheet_states=add_stones_from_throws(current_state, throws)
            )
            states.append(current_state)
    return states
