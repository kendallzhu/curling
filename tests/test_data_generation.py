import numpy as np
import pytest
from inline_snapshot import snapshot

import data_generation as data_generation_module
from constants import center_of_target_house
from data_generation import (
    generate_random_sheet_state_for_turn,
    random_sheet_states,
    value_network_training_data,
)


def test_random_sheet_states_should_match_requested_shape_and_team_counts():
    sheet_states = random_sheet_states(team1=3, team2=2)

    assert sheet_states.x.shape == (1, 5)
    assert sheet_states.y.shape == (1, 5)
    assert sheet_states.stone_teams().shape == (1, 5)
    assert np.sum(sheet_states.stone_teams() == 0) == 3
    assert np.sum(sheet_states.stone_teams() == 1) == 2
    assert np.all(sheet_states.velocities.v == 0.0)
    assert np.all(sheet_states.velocities.theta == 0.0)
    assert np.all(sheet_states.rotation_directions == 0)


def test_random_sheet_states_should_place_guard_stones_outside_house():
    sheet_states = random_sheet_states(
        team1=10, team2=0, rng=np.random.default_rng(42)
    )
    x = sheet_states.x[0]
    y = sheet_states.y[0]

    guard_mask = x < center_of_target_house - 2.0
    assert np.any(guard_mask)
    assert np.all((y[guard_mask] >= 2.5 - 1.0) & (y[guard_mask] <= 2.5 + 1.0))


def test_turn_state_generation_should_return_empty_board_at_turn_zero():
    sheet_states = generate_random_sheet_state_for_turn(
        turn=0, num_sims=4, rng=np.random.default_rng(0)
    )
    assert sheet_states.x.shape == (4, 0)


def test_turn_state_generation_should_reject_negative_turns():
    with pytest.raises(ValueError):
        generate_random_sheet_state_for_turn(turn=-1, rng=np.random.default_rng(0))


def test_turn_state_generation_should_keep_one_column_per_turn():
    # num_stones always equals turn exactly now (throws alternate teams, so
    # column count can't be stochastic without breaking stone_teams() parity).
    rng = np.random.default_rng(1)
    for turn in range(8):
        sheet_states = generate_random_sheet_state_for_turn(turn=turn, rng=rng)
        assert sheet_states.x.shape[1] == turn
        in_play = np.count_nonzero(sheet_states.x[0])
        assert 0 <= in_play <= turn


def test_turn_state_generation_should_be_reproducible_for_same_seed():
    # Same seed sequence must give byte-identical output; no hardcoded
    # magic numbers, so this can't go flaky if the process model changes.
    states_a = [
        generate_random_sheet_state_for_turn(turn=turn, rng=np.random.default_rng(7))
        for turn in range(8)
    ]
    states_b = [
        generate_random_sheet_state_for_turn(turn=turn, rng=np.random.default_rng(7))
        for turn in range(8)
    ]
    for a, b in zip(states_a, states_b):
        np.testing.assert_array_equal(a.x, b.x)
        np.testing.assert_array_equal(a.y, b.y)


def test_turn_state_generation_should_match_independent_histories_in_batches():
    turn = 6
    num_sims = 64
    batched = generate_random_sheet_state_for_turn(
        turn=turn, num_sims=num_sims, rng=np.random.default_rng(2026)
    )
    rng = np.random.default_rng(2026)
    separate = [
        generate_random_sheet_state_for_turn(turn=turn, rng=rng)
        for _ in range(num_sims)
    ]

    np.testing.assert_array_equal(
        batched.x, np.concatenate([sim.x for sim in separate], axis=0)
    )
    np.testing.assert_array_equal(
        batched.y, np.concatenate([sim.y for sim in separate], axis=0)
    )
    assert np.unique(batched.x != 0, axis=0).shape[0] > 1


def test_turn_state_generation_should_match_seeded_in_play_counts():
    # Regenerate with: venv/bin/python -m pytest --inline-snapshot=fix <this file>
    rng = np.random.default_rng(123)
    in_play_counts = [
        int(
            np.count_nonzero(
                generate_random_sheet_state_for_turn(turn=turn, rng=rng).x[0]
            )
        )
        for turn in range(10)
    ]
    assert in_play_counts == snapshot([0, 1, 1, 1, 1, 3, 3, 2, 4, 3])


def test_turn_state_generation_should_preserve_asymmetric_team_counts():
    # Default knockout probabilities, chosen seed/turn just happen to leave
    # team 0 with more stones in play than team 1.
    turn = 8
    sheet_states = generate_random_sheet_state_for_turn(
        turn=turn, rng=np.random.default_rng(2)
    )
    assert sheet_states.x.shape[1] == turn

    # (team, in_play) per stone column, e.g. (0, False) means a team-0 stone
    # that got knocked out.
    stones = [
        (int(team), bool(in_play))
        for team, in_play in zip(
            sheet_states.stone_teams()[0], sheet_states.x[0] != 0
        )
    ]
    assert stones == snapshot(
        [
            (0, False),
            (1, False),
            (0, False),
            (1, False),
            (0, True),
            (1, False),
            (0, True),
            (1, True),
        ]
    )
    assert sum(in_play for team, in_play in stones if team == 0) == 2
    assert sum(in_play for team, in_play in stones if team == 1) == 1


def test_value_network_training_data_should_return_one_hot_score_targets(monkeypatch):
    sheet_states = random_sheet_states(
        team1=1, team2=0, num_sims=2, rng=np.random.default_rng(0)
    )
    assert np.all(sheet_states.next_team_to_play() == 1)
    grid_calls = []
    run_grid = data_generation_module.physics_grid.run_grid_until_stopping

    def record_grid_call(states, throws):
        grid_calls.append((states.x.shape[0], throws.angle_deg.size))
        return run_grid(states, throws)

    monkeypatch.setattr(
        data_generation_module.physics_grid,
        "run_grid_until_stopping",
        record_grid_call,
    )
    data = value_network_training_data(
        sheet_states=sheet_states,
        team=1,
        rng=np.random.default_rng(0),
    )
    assert data.size() == 2
    assert data.raw_inputs.shape == (2, 1 + 6 * 2)
    assert data.answers.shape == (2, 3)
    np.testing.assert_array_equal(data.answers.sum(axis=1), 1)
    assert grid_calls == [(2, 128)]
