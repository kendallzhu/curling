import numpy as np

import physics_numba
import physics_numba_fused
import physics_numba_optimized
from scratch import physics_numpy
import scoring
import state
import curling_nn
import pytest
from constants import NOT_IN_PLAY_X, SHEET_H_M, SHEET_W_M, STONE_RADIUS_M


def _state_21_after_model_throws():
    # Game 21 from stats/self_play_evaluation_games.npz, with its four model
    # throws applied. Keep the fixture inline so the test does not depend on
    # an untracked evaluation archive.
    sheet = state.SheetStates(
        first_team=np.array([0]),
        x=np.array([[
            41.43586847573958,
            0.0,
            40.6772441071263,
            37.993972068368414,
            36.99752040485565,
            39.808184807394284,
        ]]),
        y=np.array([[
            2.7426978235531916,
            0.0,
            2.926534545284878,
            2.5380496927740217,
            3.055364697613483,
            3.457994655411225,
        ]]),
        velocities=state.Velocities(
            v=np.zeros((1, 6)), theta=np.zeros((1, 6))
        ),
        rotation_directions=np.zeros((1, 6), dtype=int),
    )
    throws = (
        state.RecordedThrow(-1.3774034350291713, 2.3105965817662106, 1, 2.7416516537370925, 0),
        state.RecordedThrow(-3.3280882805760594, 2.127291920972905, 1, 2.5040279884848684, 1),
        state.RecordedThrow(-2.428029771169104, 2.5, 0, 2.495750298563372, 0),
        state.RecordedThrow(-2.0608788026635976, 2.164848837014796, 1, 2.4574241138875106, 1),
    )
    return sheet, throws


def _simulate_game_21(max_frame_time):
    sheet, throws = _state_21_after_model_throws()
    for throw in throws:
        sheet = state.add_new_stone(sheet, throw)
        sheet = physics_numba.run_until_stopping(
            sheet_states=sheet, max_frame_time=max_frame_time
        )
    return sheet


def test_game_21_score_matches_for_fine_steps_and_infinite_step():
    infinite_step = _simulate_game_21(np.inf)
    viewer_steps = _simulate_game_21(0.1)
    fine_steps = _simulate_game_21(0.02)

    assert scoring.get_net_score_for_team(infinite_step, 0)[0] == -1
    assert scoring.get_net_score_for_team(viewer_steps, 0)[0] == -1
    assert scoring.get_net_score_for_team(fine_steps, 0)[0] == -1


@pytest.mark.parametrize(
    "backend", [physics_numba, physics_numba_fused, physics_numba_optimized, physics_numpy]
)
@pytest.mark.parametrize("max_frame_time", [np.inf, 0.05])
def test_stones_leave_sheet_and_keep_thrown_slots(backend, max_frame_time):
    sheet = state.SheetStates(
        first_team=np.zeros(4, dtype=int),
        x=np.array([[40.0], [40.0], [SHEET_W_M - 0.1], [30.0]]),
        y=np.array([[SHEET_H_M + 0.1], [-0.1], [2.5], [2.5]]),
        velocities=state.Velocities(
            v=np.ones((4, 1)),
            theta=np.array([[np.pi / 2], [-np.pi / 2], [0.0], [0.0]]),
        ),
        rotation_directions=np.array([[1], [-1], [1], [0]]),
    )
    final = backend.run_until_stopping(sheet_states=sheet, max_frame_time=max_frame_time)
    np.testing.assert_array_equal(final.x[:3], NOT_IN_PLAY_X)
    np.testing.assert_array_equal(final.y[:3], NOT_IN_PLAY_X)
    np.testing.assert_array_equal(final.velocities.v[:3], 0)
    assert final.x[3, 0] != NOT_IN_PLAY_X
    raw = curling_nn.ValueInputFeatures.raw_of_sheet_states(final, max_stones=2)
    np.testing.assert_array_equal(raw[:3, 1:3], [[0, 1]] * 3)
    np.testing.assert_array_equal(raw[:3, 3:5], [[1, 0]] * 3)
    np.testing.assert_array_equal(raw[:3, 5], 0)
    np.testing.assert_array_equal(raw[:3, 7], 0)


def test_exit_is_an_event_before_a_later_collision():
    sheet = state.SheetStates(
        first_team=np.array([0]),
        x=np.array([[40.0, 40.0]]),
        y=np.array([[SHEET_H_M + 0.1, 4.0]]),
        velocities=state.Velocities(
            v=np.array([[1.0, 2.0]]), theta=np.full((1, 2), np.pi / 2)
        ),
        rotation_directions=np.zeros((1, 2), dtype=int),
    )
    elapsed, result, collisions = physics_numba.run_to_next_collision_or_stop_with_events(
        sheet, np.inf
    )
    assert 0 < elapsed[0, 0] < 0.1
    assert result.x[0, 0] == NOT_IN_PLAY_X
    assert result.y[0, 0] == NOT_IN_PLAY_X
    assert result.velocities.v[0, 1] > 1.9
    np.testing.assert_array_equal(collisions, [[-1, -1]])


def test_stationary_stones_outside_and_at_corners():
    sheet = state.SheetStates(
        first_team=np.array([0]),
        x=np.array([[SHEET_W_M + 0.1, SHEET_W_M + 0.1, 40.0]]),
        y=np.array([[SHEET_H_M + 0.1, SHEET_H_M + 0.12, SHEET_H_M + STONE_RADIUS_M]]),
        velocities=state.Velocities(v=np.zeros((1, 3)), theta=np.zeros((1, 3))),
        rotation_directions=np.zeros((1, 3), dtype=int),
    )
    final = physics_numba.run_until_stopping(sheet_states=sheet)
    assert final.x[0, 0] != NOT_IN_PLAY_X
    assert final.x[0, 1] == NOT_IN_PLAY_X
    assert final.x[0, 2] != NOT_IN_PLAY_X


@pytest.mark.parametrize("max_frame_time", [np.inf, 0.05])
def test_stone_is_removed_if_it_would_curl_back_into_sheet(max_frame_time):
    sheet = state.SheetStates(
        first_team=np.array([0]),
        x=np.array([[30.0]]),
        y=np.array([[SHEET_H_M + STONE_RADIUS_M - 0.001]]),
        velocities=state.Velocities(v=np.array([[1.5]]), theta=np.array([[0.005]])),
        rotation_directions=np.array([[-1]]),
    )
    final = physics_numba.run_until_stopping(sheet_states=sheet, max_frame_time=max_frame_time)
    assert final.x[0, 0] == NOT_IN_PLAY_X
    assert final.y[0, 0] == NOT_IN_PLAY_X


@pytest.mark.parametrize(
    "backend", [physics_numba, physics_numba_fused, physics_numba_optimized, physics_numpy]
)
def test_inactive_stone_does_not_move_overlapping_active_stone(backend):
    sheet = state.SheetStates(
        first_team=np.array([0]),
        x=np.array([[0.0, 0.1]]),
        y=np.array([[0.0, 0.1]]),
        velocities=state.Velocities(v=np.zeros((1, 2)), theta=np.zeros((1, 2))),
        rotation_directions=np.zeros((1, 2), dtype=int),
    )
    final = backend.run_until_stopping(sheet_states=sheet)
    np.testing.assert_array_equal(final.x, [[0.0, 0.1]])
    np.testing.assert_array_equal(final.y, [[0.0, 0.1]])
