"""Measure s-greedy candidate collisions and analytic-bound coverage.

Run from the repository root with::

    venv/bin/python scratch/s_greedy_collision_coverage.py

The policy matches the self-play safe-greedy rollout: all exact grid candidates,
robustness perturbations for the top 5%, and one sampled release per turn.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

repo_root = Path.cwd().resolve()
while not (repo_root / "data_generation.py").exists():
    if repo_root.parent == repo_root:
        raise RuntimeError("Could not find repository root (data_generation.py)")
    repo_root = repo_root.parent
sys.path.insert(0, str(repo_root))

import physics
import scoring
import state
from bot import (
    DEFAULT_THROW_PERTURBATIONS,
    ThrowsGridSearcher,
    finish_robust_throw_selection,
    perturb_throws,
    prepare_robust_throw_selection,
)
from constants import (
    NOT_IN_PLAY_X,
    max_release_angle,
    min_release_angle,
    turn_options,
)
from scratch.throw_collision_bounds import (
    collision_angle_range,
    collision_angle_ranges_numba,
    conservative_minimum_speeds_numba,
)

_PERTURBED_ANGLE_MIN = min_release_angle + min(
    DEFAULT_THROW_PERTURBATIONS.angle_offsets_deg
)
_PERTURBED_ANGLE_MAX = max_release_angle + max(
    DEFAULT_THROW_PERTURBATIONS.angle_offsets_deg
)


def _collision_mask(before, after):
    """A resting stone moves only if the new throw collides with it."""
    if before.x.shape[1] == 0:
        return np.zeros(before.x.shape[0], dtype=bool)
    active = before.x != NOT_IN_PLAY_X
    moved = (before.x != after.x[:, : before.x.shape[1]]) | (
        before.y != after.y[:, : before.y.shape[1]]
    )
    return np.any(active & moved, axis=1)


def _bounds_for_board(board):
    positions = []
    turns = []
    game_ids = []
    for game_index in range(board.x.shape[0]):
        for stone_index in range(board.x.shape[1]):
            stone_x = float(board.x[game_index, stone_index])
            if stone_x == NOT_IN_PLAY_X:
                continue
            stone_y = float(board.y[game_index, stone_index])
            for turn in turn_options:
                positions.append((stone_x, stone_y))
                turns.append(turn)
                game_ids.append(game_index)

    bounds_by_game = [[] for _ in range(board.x.shape[0])]
    angle_bounds_by_game = [[] for _ in range(board.x.shape[0])]
    if not positions:
        return bounds_by_game, angle_bounds_by_game, 0, 0

    stone_positions = np.asarray(positions, dtype=np.float64)
    turns = np.asarray(turns, dtype=np.int8)
    game_ids = np.asarray(game_ids, dtype=np.int64)
    minimum, maximum, found = collision_angle_ranges_numba(
        stone_positions,
        turns,
        angle_min_deg=_PERTURBED_ANGLE_MIN,
        angle_max_deg=_PERTURBED_ANGLE_MAX,
    )
    minimum_speeds = conservative_minimum_speeds_numba(
        stone_positions,
        angle_min_deg=_PERTURBED_ANGLE_MIN,
        angle_max_deg=_PERTURBED_ANGLE_MAX,
    )
    for index in np.flatnonzero(found):
        turn = int(turns[index])
        angle_range = (float(minimum[index]), float(maximum[index]))
        angle_bounds_by_game[game_ids[index]].append((turn, *angle_range))
        bounds_by_game[game_ids[index]].append(
            (turn, *angle_range, float(minimum_speeds[index]))
        )
    return (
        bounds_by_game,
        angle_bounds_by_game,
        int(len(positions)),
        int(np.count_nonzero(found)),
    )


def _analytic_eligibility(angles, speeds, turns, game_ids, bounds_by_game):
    eligible = np.zeros(angles.shape, dtype=bool)
    for game_index, bounds in enumerate(bounds_by_game):
        rows = np.flatnonzero(game_ids == game_index)
        if not rows.size:
            continue
        row_turns = turns[rows]
        row_angles = angles[rows]
        row_speeds = speeds[rows]
        row_eligible = np.zeros(rows.size, dtype=bool)
        for turn, angle_min, angle_max, min_speed in bounds:
            row_eligible |= (
                (row_turns == turn)
                & (row_angles >= angle_min)
                & (row_angles <= angle_max)
                & (row_speeds >= min_speed)
            )
        eligible[rows] = row_eligible
    return eligible


def _all_perturbation_eligibility(
    throws, num_candidates, num_games, bounds_by_game, angle_bounds_by_game
):
    offsets_angle = np.asarray(DEFAULT_THROW_PERTURBATIONS.angle_offsets_deg)
    offsets_speed = np.asarray(DEFAULT_THROW_PERTURBATIONS.speed_offsets)
    num_outcomes = offsets_angle.size
    base_angles = throws.angle_deg.reshape(num_candidates, num_games)[:, 0]
    base_speeds = throws.speed.reshape(num_candidates, num_games)[:, 0]
    base_turns = throws.turn.reshape(num_candidates, num_games)[:, 0]
    outcome_eligible = np.zeros(
        (num_candidates, num_games, num_outcomes), dtype=bool
    )
    angle_only_outcomes = np.zeros_like(outcome_eligible)

    for game_index, (bounds, angle_bounds) in enumerate(
        zip(bounds_by_game, angle_bounds_by_game)
    ):
        outcome_angles = base_angles[:, None] + offsets_angle[None, :]
        outcome_speeds = base_speeds[:, None] + offsets_speed[None, :]
        game_eligible = np.zeros((num_candidates, num_outcomes), dtype=bool)
        for turn, angle_min, angle_max, min_speed in bounds:
            game_eligible |= (
                (base_turns[:, None] == turn)
                & (outcome_angles >= angle_min)
                & (outcome_angles <= angle_max)
                & (outcome_speeds >= min_speed)
            )
        outcome_eligible[:, game_index, :] = game_eligible
        angle_only_eligible = np.zeros((num_candidates, num_outcomes), dtype=bool)
        for turn, angle_min, angle_max in angle_bounds:
            angle_only_eligible |= (
                (base_turns[:, None] == turn)
                & (outcome_angles >= angle_min)
                & (outcome_angles <= angle_max)
            )
        angle_only_outcomes[:, game_index, :] = angle_only_eligible

    return (
        outcome_eligible,
        np.any(outcome_eligible, axis=2),
        np.any(angle_only_outcomes, axis=2),
    )


def _policy_utility(final_states, team, *, safe):
    score = scoring.get_net_score_for_team(final_states, team)
    if not safe:
        return score
    worst = scoring.get_worst_net_score_if_own_house_stone_removed(final_states, team)
    return 0.5 * (score + worst)


def run_experiment(num_games=100, grid_size=(20, 20), seed=20261224):
    if num_games < 1 or min(grid_size) < 1:
        raise ValueError("num_games and grid dimensions must be positive")

    current = state.empty_board(num_games)
    searcher = ThrowsGridSearcher(*grid_size, rng=np.random.default_rng(seed))
    selection_rng = np.random.default_rng([seed, 1])
    perturbation_rng = np.random.default_rng(seed + 1)
    top_fraction = 0.05
    candidate_count = grid_size[0] * grid_size[1] * len(turn_options)
    exact_collision_count = 0
    robust_perturb_collision_count = 0
    played_collision_count = 0
    exact_analytic_misses = 0
    robust_analytic_misses = 0
    played_analytic_misses = 0
    bounds_calls = 0
    valid_bounds = 0
    angle_bounds_available = 0
    conservative_speed_bounds_available = 0
    angle_only_union_misses = 0
    exact_angle_only_misses = 0
    robust_angle_only_misses = 0
    played_angle_only_misses = 0
    angle_only_miss_examples = []
    angle_only_candidates = 0
    analytic_grid_candidates = 0
    analytic_grid_outcomes = 0
    analytic_union_misses = 0
    exact_union_misses = 0
    robust_union_miss_total = 0
    played_union_misses = 0
    total_robust_perturbations = 0
    total_attempts = 0

    for turn_index in range(10):
        team = int(current.next_team_to_play()[0])
        (
            bounds_by_game,
            angle_bounds_by_game,
            num_bound_calls,
            num_angle_ranges,
        ) = _bounds_for_board(current)
        bounds_calls += num_bound_calls
        valid_bounds += sum(len(bounds) for bounds in bounds_by_game)
        angle_bounds_available += num_angle_ranges
        conservative_speed_bounds_available += num_bound_calls

        throws, candidate_boards = searcher.get_throws_for_num_sims(
            team=team, sheet_states=current
        )
        if throws.angle_deg.size != candidate_count * num_games:
            raise RuntimeError("searcher returned an unexpected candidate count")

        (
            outcome_eligible,
            union_eligible,
            angle_only_union_eligible,
        ) = _all_perturbation_eligibility(
            throws,
            candidate_count,
            num_games,
            bounds_by_game,
            angle_bounds_by_game,
        )
        analytic_grid_candidates += int(union_eligible.sum())
        analytic_grid_outcomes += int(outcome_eligible.sum())
        angle_only_candidates += int(angle_only_union_eligible.sum())

        exact_final = physics.run_until_stopping(
            sheet_states=state.add_stones_from_throws(candidate_boards, throws)
        )
        exact_collisions = _collision_mask(candidate_boards, exact_final)
        exact_scores = _policy_utility(
            exact_final, team, safe=turn_index < 9
        )
        exact_collision_count += int(exact_collisions.sum())
        total_attempts += exact_collisions.size

        exact_game_ids = np.tile(np.arange(num_games), candidate_count)
        exact_eligible = _analytic_eligibility(
            throws.angle_deg,
            throws.speed,
            throws.turn,
            exact_game_ids,
            bounds_by_game,
        )
        exact_analytic_misses += int(np.count_nonzero(exact_collisions & ~exact_eligible))
        exact_candidate_rows = np.repeat(np.arange(candidate_count), num_games)
        turn_union_misses = int(
            np.count_nonzero(
                exact_collisions
                & ~union_eligible[exact_candidate_rows, exact_game_ids]
            )
        )
        exact_union_misses += turn_union_misses
        analytic_union_misses += turn_union_misses
        turn_angle_only_misses = int(
            np.count_nonzero(
                exact_collisions
                & ~angle_only_union_eligible[exact_candidate_rows, exact_game_ids]
            )
        )
        exact_angle_only_misses += turn_angle_only_misses
        angle_only_union_misses += turn_angle_only_misses

        prepared = prepare_robust_throw_selection(
            sheet_states=current,
            candidate_throws=throws,
            exact_scores=exact_scores,
            perturbations=DEFAULT_THROW_PERTURBATIONS,
            top_fraction=top_fraction,
        )
        robust_final = physics.run_until_stopping(
            sheet_states=state.add_stones_from_throws(
                prepared.noisy_states, prepared.noisy_throws
            )
        )
        robust_collisions = _collision_mask(prepared.noisy_states, robust_final)
        robust_scores = _policy_utility(
            robust_final, team, safe=turn_index < 9
        )
        robust_perturb_collision_count += int(robust_collisions.sum())
        total_robust_perturbations += robust_collisions.size
        total_attempts += robust_collisions.size

        robust_game_ids = np.repeat(
            np.tile(np.arange(num_games), prepared.num_selected),
            prepared.perturbed_probabilities.size,
        )
        robust_eligible = _analytic_eligibility(
            prepared.noisy_throws.angle_deg,
            prepared.noisy_throws.speed,
            prepared.noisy_throws.turn,
            robust_game_ids,
            bounds_by_game,
        )
        robust_analytic_misses += int(
            np.count_nonzero(robust_collisions & ~robust_eligible)
        )
        robust_base_candidates = np.repeat(
            prepared.candidate_indices // num_games,
            prepared.perturbed_probabilities.size,
        )
        robust_union_misses = robust_collisions & ~union_eligible[
            robust_base_candidates, robust_game_ids
        ]
        turn_union_misses = int(np.count_nonzero(robust_union_misses))
        robust_union_miss_total += turn_union_misses
        analytic_union_misses += turn_union_misses
        robust_angle_only_miss_mask = robust_collisions & ~angle_only_union_eligible[
            robust_base_candidates, robust_game_ids
        ]
        if len(angle_only_miss_examples) < 5:
            for noisy_index in np.flatnonzero(robust_angle_only_miss_mask):
                candidate_game_index = int(
                    prepared.candidate_indices[
                        noisy_index // prepared.perturbed_probabilities.size
                    ]
                )
                game_index = candidate_game_index % num_games
                candidate_index = candidate_game_index // num_games
                resting = [
                    (float(x), float(y))
                    for x, y in zip(current.x[game_index], current.y[game_index])
                    if x != NOT_IN_PLAY_X
                ]
                release_angle = float(prepared.noisy_throws.angle_deg[noisy_index])
                release_speed = float(prepared.noisy_throws.speed[noisy_index])
                release_turn = int(prepared.noisy_throws.turn[noisy_index])
                ranges = [
                    collision_angle_range(x, y, turn=release_turn)
                    for x, y in resting
                ]
                angle_only_miss_examples.append(
                    {
                        "turn_number": turn_index + 1,
                        "game_index": game_index,
                        "base_candidate_index": candidate_index,
                        "base_angle_deg": float(throws.angle_deg[candidate_game_index]),
                        "base_speed_m_s": float(throws.speed[candidate_game_index]),
                        "release_angle_deg": release_angle,
                        "release_speed_m_s": release_speed,
                        "curl_direction": release_turn,
                        "resting_stones_xy_m": resting,
                        "tangent_angle_ranges_deg": ranges,
                    }
                )
                if len(angle_only_miss_examples) >= 5:
                    break
        turn_angle_only_misses = int(
            np.count_nonzero(robust_angle_only_miss_mask)
        )
        robust_angle_only_misses += turn_angle_only_misses
        angle_only_union_misses += turn_angle_only_misses

        chosen_indices = np.empty(num_games, dtype=np.int64)

        def capture_selection(_prepared, _weighted_scores, chosen):
            chosen_indices[:] = chosen

        selected, _, _ = finish_robust_throw_selection(
            prepared,
            robust_scores,
            rng=selection_rng,
            on_selection=capture_selection,
        )
        played_throws = perturb_throws(
            selected, DEFAULT_THROW_PERTURBATIONS, perturbation_rng
        )
        played_final = physics.run_until_stopping(
            sheet_states=state.add_stones_from_throws(current, played_throws)
        )
        played_collisions = _collision_mask(current, played_final)
        played_collision_count += int(played_collisions.sum())
        total_attempts += num_games

        played_eligible = _analytic_eligibility(
            played_throws.angle_deg,
            played_throws.speed,
            played_throws.turn,
            np.arange(num_games),
            bounds_by_game,
        )
        played_analytic_misses += int(
            np.count_nonzero(played_collisions & ~played_eligible)
        )
        played_base_candidates = chosen_indices // num_games
        turn_union_misses = int(
            np.count_nonzero(
                played_collisions
                & ~union_eligible[played_base_candidates, np.arange(num_games)]
            )
        )
        played_union_misses += turn_union_misses
        analytic_union_misses += turn_union_misses
        turn_angle_only_misses = int(
            np.count_nonzero(
                played_collisions
                & ~angle_only_union_eligible[
                    played_base_candidates, np.arange(num_games)
                ]
            )
        )
        played_angle_only_misses += turn_angle_only_misses
        angle_only_union_misses += turn_angle_only_misses
        current = played_final

    exact_count = candidate_count * num_games * 10
    robust_count = total_robust_perturbations
    played_count = num_games * 10
    search_count = exact_count + robust_count
    search_collisions = exact_collision_count + robust_perturb_collision_count
    result = {
        "seed": seed,
        "games": num_games,
        "turns_per_game": 10,
        "grid": list(grid_size),
        "curl_directions": len(turn_options),
        "exact_grid_attempts": exact_count,
        "exact_grid_collisions": exact_collision_count,
        "exact_grid_collision_fraction": exact_collision_count / exact_count,
        "robust_perturbation_attempts": robust_count,
        "robust_perturbation_collisions": robust_perturb_collision_count,
        "robust_perturbation_collision_fraction": (
            robust_perturb_collision_count / robust_count
        ),
        "distinct_search_position_attempts": search_count,
        "distinct_search_position_collisions": search_collisions,
        "distinct_search_position_collision_fraction": search_collisions / search_count,
        "distinct_search_collisions_missing_any_perturbation_union": (
            exact_union_misses + robust_union_miss_total
        ),
        "played_perturbed_releases": played_count,
        "played_perturbed_collisions": played_collision_count,
        "played_perturbed_collision_fraction": played_collision_count / played_count,
        "all_simulated_attempts": total_attempts,
        "all_simulated_collisions": (
            exact_collision_count
            + robust_perturb_collision_count
            + played_collision_count
        ),
        "all_simulated_collision_fraction": (
            exact_collision_count
            + robust_perturb_collision_count
            + played_collision_count
        ) / total_attempts,
        "analytic_base_candidates_with_any_perturbation": analytic_grid_candidates,
        "base_grid_candidates": exact_count,
        "analytic_base_candidate_fraction": analytic_grid_candidates / exact_count,
        "angle_only_base_candidates_with_any_perturbation": angle_only_candidates,
        "angle_only_base_candidate_fraction": angle_only_candidates / exact_count,
        "analytic_grid_perturbation_outcomes": analytic_grid_outcomes,
        "possible_grid_perturbation_outcomes": (
            exact_count * len(DEFAULT_THROW_PERTURBATIONS.probabilities)
        ),
        "angle_bound_calls": bounds_calls,
        "angle_ranges_available": angle_bounds_available,
        "conservative_min_speeds_available": conservative_speed_bounds_available,
        "joint_angle_and_speed_bounds_available": valid_bounds,
        "colliding_exact_outcomes_missing_direct_bound": exact_analytic_misses,
        "colliding_robust_perturbations_missing_direct_bound": robust_analytic_misses,
        "colliding_played_releases_missing_direct_bound": played_analytic_misses,
        "colliding_simulations_missing_any_perturbation_union": analytic_union_misses,
        "colliding_simulations_missing_angle_only_perturbation_union": angle_only_union_misses,
        "angle_only_union_misses_exact_grid": exact_angle_only_misses,
        "angle_only_union_misses_robust_perturbations": robust_angle_only_misses,
        "angle_only_union_misses_played_releases": played_angle_only_misses,
        "speed_angle_union_misses_exact_grid": exact_union_misses,
        "speed_angle_union_misses_robust_perturbations": robust_union_miss_total,
        "speed_angle_union_misses_played_releases": played_union_misses,
        "angle_only_union_miss_examples": angle_only_miss_examples,
        "perturbation_outcomes": len(DEFAULT_THROW_PERTURBATIONS.probabilities),
        "robust_top_fraction": top_fraction,
    }
    return {
        key: value.item() if isinstance(value, np.generic) else value
        for key, value in result.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--grid-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261224)
    args = parser.parse_args()
    result = run_experiment(
        num_games=args.games, grid_size=(args.grid_size, args.grid_size), seed=args.seed
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
