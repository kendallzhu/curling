import dataclasses

import numpy as np
from constants import house_outer_circle_radius, STONE_RADIUS_M
from state import SheetStates


def get_score(sheet_states: SheetStates) -> np.ndarray:  # (num_sims, 2)
    num_sims = sheet_states.x.shape[0]
    distance_from_center = sheet_states.distance_from_center_of_house()
    team_scores = np.zeros((num_sims, 2), dtype=int)

    if distance_from_center.shape[1] == 0:
        return team_scores

    in_house = distance_from_center < house_outer_circle_radius + STONE_RADIUS_M
    team_closest_stone_in_house = np.ones((num_sims, 2), dtype=int) * np.inf

    for i in range(2):
        team_closest_stone_in_house[:, i] = np.min(
            np.where((sheet_states.stone_teams() == i) & in_house, distance_from_center, np.inf),
            axis=1,
        )
    for i in range(2):
        team_scores[:, i] = (
            in_house & (distance_from_center < team_closest_stone_in_house[:, [1 - i]])
        ).sum(axis=1)
    return team_scores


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
    worst = get_net_score_for_team(sheet_states, team)
    if sheet_states.x.shape[1] == 0:
        return worst
    in_house = (
        sheet_states.distance_from_center_of_house()
        < house_outer_circle_radius + STONE_RADIUS_M
    )
    own_in_house = (sheet_states.stone_teams() == team) & in_house
    for stone in range(sheet_states.x.shape[1]):
        # Stone teams come from the column index, so move the stone far away instead of deleting it.
        x = sheet_states.x.copy()
        x[:, stone] = 1e6
        removed = dataclasses.replace(sheet_states, x=x)
        worst = np.where(
            own_in_house[:, stone],
            np.minimum(worst, get_net_score_for_team(removed, team)),
            worst,
        )
    return worst
