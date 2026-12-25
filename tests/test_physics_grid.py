import numpy as np
import pytest

import physics
import physics_grid
import scoring
import state
from bot import ThrowsGridSearcher
from constants import NOT_IN_PLAY_X


def _reference(sheet_states, grid_throws):
    repeated_throws = physics_grid.repeat_grid_throws(
        grid_throws, sheet_states.x.shape[0]
    )
    tiled_states = state.tile_sheet_states(
        sheet_states, grid_throws.angle_deg.size
    )
    return physics.run_until_stopping(
        sheet_states=state.add_stones_from_throws(tiled_states, repeated_throws)
    )


def test_grid_physics_matches_reference_and_simulates_every_actual_collision():
    x = np.array(
        [
            [NOT_IN_PLAY_X, NOT_IN_PLAY_X],
            [30.0, 35.0],
            [33.0, NOT_IN_PLAY_X],
        ]
    )
    y = np.array(
        [
            [NOT_IN_PLAY_X, NOT_IN_PLAY_X],
            [2.5, 1.8],
            [3.0, NOT_IN_PLAY_X],
        ]
    )
    sheets = state.SheetStates(
        first_team=np.array([0, 1, 0]),
        x=x,
        y=y,
        rotation_directions=np.zeros_like(x, dtype=np.int8),
        velocities=state.Velocities(
            v=np.zeros_like(x), theta=np.zeros_like(x)
        ),
    )
    throws = ThrowsGridSearcher(9, 7, rng=np.random.default_rng(91)).get_throws(0)

    actual = physics_grid.run_grid_until_stopping(sheets, throws)
    expected = _reference(sheets, throws)
    np.testing.assert_array_equal(actual.first_team, expected.first_team)
    np.testing.assert_array_equal(actual.rotation_directions, expected.rotation_directions)
    for actual_values, expected_values in (
        (actual.x, expected.x),
        (actual.y, expected.y),
        (actual.velocities.v, expected.velocities.v),
        (actual.velocities.theta, expected.velocities.theta),
    ):
        np.testing.assert_allclose(actual_values, expected_values, rtol=0, atol=1e-5)
    np.testing.assert_array_equal(
        scoring.get_net_score_for_team(actual, 0),
        scoring.get_net_score_for_team(expected, 0),
    )

    mask = physics_grid._collision_mask(sheets, throws)
    before_x = np.tile(sheets.x, (throws.angle_deg.size, 1))
    before_y = np.tile(sheets.y, (throws.angle_deg.size, 1))
    moved_stones = np.any(
        (before_x != expected.x[:, : sheets.x.shape[1]])
        | (before_y != expected.y[:, : sheets.y.shape[1]]),
        axis=1,
    ).reshape(mask.shape)
    assert not np.any(moved_stones & ~mask)
    assert np.any(~mask)


def test_grid_speed_reuse_matches_reference_with_single_collision(monkeypatch):
    num_states = 4
    x = np.full((num_states, 1), 30.0)
    y = np.full((num_states, 1), 2.5)
    sheets = state.SheetStates(
        first_team=np.array([0, 1, 0, 1]),
        x=x,
        y=y,
        rotation_directions=np.zeros_like(x, dtype=np.int8),
        velocities=state.Velocities(v=np.zeros_like(x), theta=np.zeros_like(x)),
    )
    angles, speeds = np.meshgrid(
        np.linspace(-6.0, 6.0, 20), np.linspace(1.8, 3.2, 20), indexing="ij"
    )
    throws = state.Throws(
        angle_deg=angles.ravel(),
        speed=speeds.ravel(),
        turn=np.tile(np.repeat([-1, 1], 10), 20),
        team=np.zeros(400, dtype=np.int8),
    )

    original_kernel = physics_grid._apply_one_collision_speed_scaling_kernel
    reused_rows = []

    def count_reused_rows(*args):
        original_kernel(*args)
        reused_rows.append(int(np.count_nonzero(args[-1])))

    monkeypatch.setattr(
        physics_grid, "_apply_one_collision_speed_scaling_kernel", count_reused_rows
    )
    actual = physics_grid.run_grid_until_stopping(sheets, throws)
    expected = _reference(sheets, throws)

    assert sum(reused_rows) > 0
    np.testing.assert_array_equal(actual.first_team, expected.first_team)
    np.testing.assert_array_equal(
        actual.rotation_directions, expected.rotation_directions
    )
    for actual_values, expected_values in (
        (actual.x, expected.x),
        (actual.y, expected.y),
        (actual.velocities.v, expected.velocities.v),
        (actual.velocities.theta, expected.velocities.theta),
    ):
        np.testing.assert_allclose(actual_values, expected_values, rtol=0, atol=1e-5)
    np.testing.assert_array_equal(
        scoring.get_net_score_for_team(actual, 0),
        scoring.get_net_score_for_team(expected, 0),
    )


def test_grid_physics_requires_resting_sheet_states():
    moving = state.SheetStates(
        first_team=np.array([0]),
        x=np.array([[25.0]]),
        y=np.array([[2.5]]),
        rotation_directions=np.array([[1]]),
        velocities=state.Velocities(
            v=np.array([[0.01]]), theta=np.array([[0.0]])
        ),
    )
    throws = state.Throws(
        angle_deg=np.array([0.0]),
        speed=np.array([2.2]),
        turn=np.array([1]),
        team=np.array([0]),
    )
    with pytest.raises(ValueError, match="stationary"):
        physics_grid.run_grid_until_stopping(moving, throws)


def test_collision_bounds_include_the_simulator_contact_tolerance():
    sheets = state.SheetStates(
        first_team=np.array([0]),
        x=np.array([[30.0]]),
        y=np.array([[2.5]]),
        rotation_directions=np.array([[0]]),
        velocities=state.Velocities(
            v=np.array([[0.0]]), theta=np.array([[0.0]])
        ),
    )
    # This grazing release collides under the physics kernel's 1% squared
    # distance tolerance, slightly beyond the nominal two-radius contact.
    throws = state.Throws(
        angle_deg=np.array([0.51655]),
        speed=np.array([2.5]),
        turn=np.array([-1]),
        team=np.array([0]),
    )
    mask = physics_grid._collision_mask(sheets, throws)
    expected = _reference(sheets, throws)
    assert mask[0, 0]
    assert expected.x[0, 0] != sheets.x[0, 0]


def test_grid_physics_falls_back_when_sheet_preprocessing_would_move_stones():
    sheets = state.SheetStates(
        first_team=np.array([0]),
        x=np.array([[30.0, 30.2]]),
        y=np.array([[2.5, 2.5]]),
        rotation_directions=np.zeros((1, 2), dtype=np.int8),
        velocities=state.Velocities(
            v=np.zeros((1, 2)), theta=np.zeros((1, 2))
        ),
    )
    throws = state.Throws(
        angle_deg=np.array([0.0]),
        speed=np.array([2.4]),
        turn=np.array([1]),
        team=np.array([0]),
    )
    actual = physics_grid.run_grid_until_stopping(sheets, throws)
    expected = _reference(sheets, throws)
    np.testing.assert_array_equal(actual.x, expected.x)
    np.testing.assert_array_equal(actual.y, expected.y)
    np.testing.assert_array_equal(actual.velocities.v, expected.velocities.v)
    np.testing.assert_array_equal(actual.velocities.theta, expected.velocities.theta)
