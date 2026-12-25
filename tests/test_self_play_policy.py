import numpy as np

import data_generation
import scoring
import sequential_training as seq
from bot import DEFAULT_THROW_PERTURBATIONS, ThrowsGridSearcher
from self_play_policy import greedy_throw_policy, safe_greedy_throw_policy


def _policies(max_stones: int):
    # Same grid seed gives both policies the same candidates; no robust pool keeps both deterministic argmax.
    plain = greedy_throw_policy(
        ThrowsGridSearcher(5, 5, rng=np.random.default_rng(0)),
        perturbations=DEFAULT_THROW_PERTURBATIONS,
        robust_top_fraction=None,
    )
    safe = safe_greedy_throw_policy(
        ThrowsGridSearcher(5, 5, rng=np.random.default_rng(0)),
        max_stones=max_stones,
        perturbations=DEFAULT_THROW_PERTURBATIONS,
        robust_top_fraction=None,
    )
    return plain, safe


def _final_boards(states, throws):
    return seq.physics.run_until_stopping(
        sheet_states=seq.state.add_stones_from_throws(states, throws)
    )


def test_safe_greedy_should_maximize_safe_value_and_plain_greedy_the_net_score():
    states = data_generation.generate_random_sheet_state_for_turn(
        turn=6, num_sims=20, rng=np.random.default_rng(0)
    )
    team = int(states.next_team_to_play()[0])
    plain, safe = _policies(max_stones=10)
    plain_throws, safe_throws = plain(states, team), safe(states, team)
    plain_boards = _final_boards(states, plain_throws)
    safe_boards = _final_boards(states, safe_throws)

    def safe_value(boards):
        return 0.5 * (
            scoring.get_net_score_for_team(boards, team)
            + scoring.get_worst_net_score_if_own_house_stone_removed(boards, team)
        )

    assert np.all(safe_value(safe_boards) >= safe_value(plain_boards))
    assert np.all(
        scoring.get_net_score_for_team(plain_boards, team)
        >= scoring.get_net_score_for_team(safe_boards, team)
    )
    assert np.any(plain_throws.angle_deg != safe_throws.angle_deg)


def test_safe_greedy_should_match_plain_greedy_on_the_last_throw():
    states = data_generation.generate_random_sheet_state_for_turn(
        turn=9, num_sims=5, rng=np.random.default_rng(0)
    )
    team = int(states.next_team_to_play()[0])
    plain, safe = _policies(max_stones=10)
    plain_throws, safe_throws = plain(states, team), safe(states, team)
    np.testing.assert_array_equal(plain_throws.angle_deg, safe_throws.angle_deg)
    np.testing.assert_array_equal(plain_throws.speed, safe_throws.speed)
