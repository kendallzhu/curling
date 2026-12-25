import math

import numpy as np
from numba import njit, prange

from constants import (
    center_of_target_house,
    house_outer_circle_radius,
    STONE_RADIUS_M,
)
from state import SheetStates


@njit(cache=True)
def _score_from_distances(distances, in_house, stone_teams, removed_stone):
    closest_zero = math.inf
    closest_one = math.inf
    for stone_index in range(distances.size):
        if stone_index == removed_stone or not in_house[stone_index]:
            continue
        if stone_teams[stone_index] == 0:
            closest_zero = min(closest_zero, distances[stone_index])
        else:
            closest_one = min(closest_one, distances[stone_index])
    score_zero = 0
    score_one = 0
    for stone_index in range(distances.size):
        if stone_index == removed_stone or not in_house[stone_index]:
            continue
        if stone_teams[stone_index] == 0:
            if distances[stone_index] < closest_one:
                score_zero += 1
        elif distances[stone_index] < closest_zero:
            score_one += 1
    return score_zero, score_one


@njit(cache=True, parallel=True)
def _get_score_kernel(sheet_x, sheet_y, first_team):
    num_sims, num_stones = sheet_x.shape
    scores = np.zeros((num_sims, 2), dtype=np.int64)
    house_limit = house_outer_circle_radius + STONE_RADIUS_M
    for sim_index in prange(num_sims):
        closest_zero = math.inf
        closest_one = math.inf
        distances = np.empty(num_stones, dtype=np.float64)
        in_house = np.empty(num_stones, dtype=np.bool_)
        stone_teams = np.empty(num_stones, dtype=np.int8)
        for stone_index in range(num_stones):
            dx = sheet_x[sim_index, stone_index] - center_of_target_house
            dy = sheet_y[sim_index, stone_index] - 2.5
            distance = math.sqrt(dx * dx + dy * dy)
            team = (first_team[sim_index] + stone_index) % 2
            distances[stone_index] = distance
            stone_teams[stone_index] = team
            in_house[stone_index] = distance < house_limit
            if in_house[stone_index]:
                if team == 0:
                    closest_zero = min(closest_zero, distance)
                else:
                    closest_one = min(closest_one, distance)
        for stone_index in range(num_stones):
            if not in_house[stone_index]:
                continue
            team = stone_teams[stone_index]
            if team == 0 and distances[stone_index] < closest_one:
                scores[sim_index, 0] += 1
            elif team == 1 and distances[stone_index] < closest_zero:
                scores[sim_index, 1] += 1
    return scores


@njit(cache=True, parallel=True)
def _get_worst_or_safe_net_score_kernel(
    sheet_x, sheet_y, first_team, team, average_current_and_worst
):
    num_sims, num_stones = sheet_x.shape
    scores = np.empty(num_sims, dtype=np.float64)
    house_limit = house_outer_circle_radius + STONE_RADIUS_M
    for sim_index in prange(num_sims):
        distances = np.empty(num_stones, dtype=np.float64)
        in_house = np.empty(num_stones, dtype=np.bool_)
        stone_teams = np.empty(num_stones, dtype=np.int8)
        for stone_index in range(num_stones):
            dx = sheet_x[sim_index, stone_index] - center_of_target_house
            dy = sheet_y[sim_index, stone_index] - 2.5
            distance = math.sqrt(dx * dx + dy * dy)
            stone_team = (first_team[sim_index] + stone_index) % 2
            distances[stone_index] = distance
            stone_teams[stone_index] = stone_team
            in_house[stone_index] = distance < house_limit
        base_zero, base_one = _score_from_distances(
            distances, in_house, stone_teams, -1
        )
        base_net = base_zero - base_one if team == 0 else base_one - base_zero
        worst_net = base_net
        for removed_stone in range(num_stones):
            if not in_house[removed_stone] or stone_teams[removed_stone] != team:
                continue
            score_zero, score_one = _score_from_distances(
                distances, in_house, stone_teams, removed_stone
            )
            net = score_zero - score_one if team == 0 else score_one - score_zero
            if net < worst_net:
                worst_net = net
        scores[sim_index] = (
            0.5 * (base_net + worst_net)
            if average_current_and_worst
            else worst_net
        )
    return scores


def get_score(sheet_states: SheetStates) -> np.ndarray:  # (num_sims, 2)
    return _get_score_kernel(
        np.ascontiguousarray(sheet_states.x, dtype=np.float64),
        np.ascontiguousarray(sheet_states.y, dtype=np.float64),
        np.ascontiguousarray(sheet_states.first_team),
    )


def get_net_score_for_team(
    sheet_states: SheetStates, team: int
) -> np.ndarray:  # (num_sims, 1)
    scores = get_score(sheet_states)
    return scores[:, team] - scores[:, 1 - team]


def get_worst_net_score_if_own_house_stone_removed(
    sheet_states: SheetStates, team: int
) -> np.ndarray:  # (num_sims,)
    """Lowest net score for `team` after removing any one of its stones in the house.

    Equals the current net score when the team has no stone in the house.
    """
    return _get_worst_or_safe_net_score_kernel(
        np.ascontiguousarray(sheet_states.x, dtype=np.float64),
        np.ascontiguousarray(sheet_states.y, dtype=np.float64),
        np.ascontiguousarray(sheet_states.first_team),
        team,
        False,
    ).astype(int)


def get_safe_net_score(sheet_states: SheetStates, team: int) -> np.ndarray:
    """Return the mean of the current net score and worst own-stone removal."""
    return _get_worst_or_safe_net_score_kernel(
        np.ascontiguousarray(sheet_states.x, dtype=np.float64),
        np.ascontiguousarray(sheet_states.y, dtype=np.float64),
        np.ascontiguousarray(sheet_states.first_team),
        team,
        True,
    )
