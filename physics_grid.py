"""Collision-aware physics evaluation for fixed-sheet throw grids."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

import physics
import state
from constants import (
    NOT_IN_PLAY_X,
    SHEET_H_M,
    SHEET_W_M,
    STONE_RADIUS_M,
)
from scratch.throw_collision_bounds import (
    collision_angle_ranges_numba,
    conservative_minimum_speeds_numba,
)


@njit(cache=True, parallel=True)
def _grid_collision_mask_kernel(
    angles,
    speeds,
    turns,
    sheet_x,
    angle_minimum,
    angle_maximum,
    angle_found,
    minimum_speeds,
    angle_tolerance,
):
    """Fuse bound membership and union all stone/curl collision subgrids."""
    num_throws = angles.shape[0]
    num_states = sheet_x.shape[0]
    num_stones = sheet_x.shape[1]
    collision_mask = np.zeros((num_throws, num_states), dtype=np.bool_)
    for flat_index in prange(num_throws * num_states):
        throw_index = flat_index // num_states
        state_index = flat_index - throw_index * num_states
        turn_index = 0 if turns[throw_index] == -1 else 1
        angle = angles[throw_index]
        speed = speeds[throw_index]
        for stone_index in range(num_stones):
            if sheet_x[state_index, stone_index] == NOT_IN_PLAY_X:
                continue
            if not angle_found[state_index, stone_index, turn_index]:
                continue
            # Keep the theoretically necessary lower bound conservative under
            # its floating-point distance and square-root calculations.
            if speed + 1e-10 < minimum_speeds[state_index, stone_index]:
                continue
            if (
                angle
                >= angle_minimum[state_index, stone_index, turn_index]
                - angle_tolerance
                and angle
                <= angle_maximum[state_index, stone_index, turn_index]
                + angle_tolerance
            ):
                collision_mask[throw_index, state_index] = True
                break
    return collision_mask


def _validate_grid(sheet_states: state.SheetStates, grid_throws: state.Throws):
    num_states = sheet_states.x.shape[0]
    if num_states == 0:
        raise ValueError("sheet_states must contain at least one state")
    if grid_throws.angle_deg.ndim != 1:
        raise ValueError("grid throws must be one-dimensional")
    if grid_throws.angle_deg.size == 0:
        raise ValueError("grid_throws must contain at least one throw")
    sizes = {
        grid_throws.angle_deg.size,
        grid_throws.speed.size,
        grid_throws.turn.size,
        grid_throws.team.size,
    }
    if len(sizes) != 1:
        raise ValueError("all grid throw arrays must have the same length")
    if np.any((grid_throws.turn != -1) & (grid_throws.turn != 1)):
        raise ValueError("grid throw turns must be -1 or 1")
    if np.any(sheet_states.velocities.v != 0):
        raise ValueError("grid evaluation requires stationary starting sheet states")
    if np.any(~np.isfinite(grid_throws.angle_deg)) or np.any(
        ~np.isfinite(grid_throws.speed)
    ):
        raise ValueError("grid throw angles and speeds must be finite")
    return num_states


def _requires_normalization(sheet_states: state.SheetStates) -> bool:
    """Check whether ordinary physics preprocessing would change the sheet."""
    radius_squared = STONE_RADIUS_M**2
    min_separation_squared = (2 * STONE_RADIUS_M) ** 2
    for state_index in range(sheet_states.x.shape[0]):
        active = sheet_states.x[state_index] != NOT_IN_PLAY_X
        x = sheet_states.x[state_index, active]
        y = sheet_states.y[state_index, active]
        dx_out = np.maximum(np.maximum(-x, 0.0), x - SHEET_W_M)
        dy_out = np.maximum(np.maximum(-y, 0.0), y - SHEET_H_M)
        if np.any(dx_out * dx_out + dy_out * dy_out > radius_squared):
            return True
        if x.size > 1:
            dx = x[:, None] - x[None, :]
            dy = y[:, None] - y[None, :]
            distance_squared = dx * dx + dy * dy
            overlap = (distance_squared > 0) & (
                distance_squared <= min_separation_squared
            )
            if np.any(np.triu(overlap, k=1)):
                return True
    return False


def _run_full_grid(sheet_states: state.SheetStates, grid_throws: state.Throws):
    num_states = sheet_states.x.shape[0]
    repeated_throws = repeat_grid_throws(grid_throws, num_states)
    tiled_states = state.tile_sheet_states(
        sheet_states, grid_throws.angle_deg.size
    )
    return physics.run_until_stopping(
        sheet_states=state.add_stones_from_throws(tiled_states, repeated_throws)
    )


def _collision_mask(
    sheet_states: state.SheetStates, grid_throws: state.Throws
) -> np.ndarray:
    num_states, num_stones = sheet_states.x.shape
    num_throws = grid_throws.angle_deg.size
    if num_stones == 0:
        return np.zeros((num_throws, num_states), dtype=bool)

    active_state_indices, active_stone_indices = np.nonzero(
        sheet_states.x != NOT_IN_PLAY_X
    )
    if not active_state_indices.size:
        return np.zeros((num_throws, num_states), dtype=bool)

    positions = np.column_stack(
        (
            sheet_states.x[active_state_indices, active_stone_indices],
            sheet_states.y[active_state_indices, active_stone_indices],
        )
    ).astype(np.float64, copy=False)
    stone_turns = np.tile(np.array([-1, 1], dtype=np.int8), positions.shape[0])
    turn_positions = np.repeat(positions, 2, axis=0)
    angle_min = float(np.min(grid_throws.angle_deg))
    angle_max = float(np.max(grid_throws.angle_deg))
    if angle_min == angle_max:
        angle_min -= 1e-8
        angle_max += 1e-8
    angle_minimum, angle_maximum, found = collision_angle_ranges_numba(
        turn_positions,
        stone_turns,
        angle_min_deg=angle_min,
        angle_max_deg=angle_max,
    )
    stone_minimum_speeds = conservative_minimum_speeds_numba(
        positions,
        angle_min_deg=angle_min,
        angle_max_deg=angle_max,
    )

    bounds_min = np.full((num_states, num_stones, 2), np.nan, dtype=np.float64)
    bounds_max = np.full_like(bounds_min, np.nan)
    bounds_found = np.zeros((num_states, num_stones, 2), dtype=np.bool_)
    minimum_speeds = np.full((num_states, num_stones), np.inf, dtype=np.float64)
    for active_index, (state_index, stone_index) in enumerate(
        zip(active_state_indices, active_stone_indices)
    ):
        minimum_speeds[state_index, stone_index] = stone_minimum_speeds[
            active_index
        ]
        for turn_index in range(2):
            bound_index = active_index * 2 + turn_index
            bounds_min[state_index, stone_index, turn_index] = angle_minimum[
                bound_index
            ]
            bounds_max[state_index, stone_index, turn_index] = angle_maximum[
                bound_index
            ]
            bounds_found[state_index, stone_index, turn_index] = found[
                bound_index
            ]

    # Angle intervals come from floating-point tangent roots; include a narrow
    # margin so a grid value exactly at a computed endpoint cannot be dropped.
    return _grid_collision_mask_kernel(
        np.ascontiguousarray(grid_throws.angle_deg, dtype=np.float64),
        np.ascontiguousarray(grid_throws.speed, dtype=np.float64),
        np.ascontiguousarray(grid_throws.turn, dtype=np.int8),
        np.ascontiguousarray(sheet_states.x, dtype=np.float64),
        bounds_min,
        bounds_max,
        bounds_found,
        minimum_speeds,
        1e-7,
    )


def repeat_grid_throws(grid_throws: state.Throws, num_states: int) -> state.Throws:
    return state.Throws(
        angle_deg=np.repeat(grid_throws.angle_deg, num_states),
        speed=np.repeat(grid_throws.speed, num_states),
        turn=np.repeat(grid_throws.turn, num_states),
        team=np.repeat(grid_throws.team, num_states),
    )


def run_grid_until_stopping(
    sheet_states: state.SheetStates, grid_throws: state.Throws
) -> state.SheetStates:
    """Evaluate grid throws on fixed resting sheets, skipping proven misses.

    Results use throw-major, state-minor order, matching
    ``ThrowsGridSearcher.get_throws_for_num_sims``. Throw paths that could
    collide with any resting stone run through the standard simulator. Other
    paths use the corresponding empty-sheet simulation and preserve all
    starting stones unchanged.
    """
    num_states = _validate_grid(sheet_states, grid_throws)
    num_throws, num_stones = grid_throws.angle_deg.size, sheet_states.x.shape[1]
    if _requires_normalization(sheet_states):
        return _run_full_grid(sheet_states, grid_throws)

    # These per-throw empty-sheet endpoints are reused for every fixed state.
    empty = state.empty_board(num_throws)
    empty_final = physics.run_until_stopping(
        sheet_states=state.add_stones_from_throws(empty, grid_throws)
    )
    collision_mask = _collision_mask(sheet_states, grid_throws)

    tiled_first_team = np.tile(sheet_states.first_team, num_throws)
    tiled_x = np.tile(sheet_states.x, (num_throws, 1))
    tiled_y = np.tile(sheet_states.y, (num_throws, 1))
    tiled_rotation = np.tile(sheet_states.rotation_directions, (num_throws, 1))
    tiled_v = np.tile(sheet_states.velocities.v, (num_throws, 1))
    tiled_theta = np.tile(sheet_states.velocities.theta, (num_throws, 1))
    tiled_throw_x = np.repeat(empty_final.x[:, -1], num_states)
    tiled_throw_y = np.repeat(empty_final.y[:, -1], num_states)
    tiled_throw_theta = np.repeat(empty_final.velocities.theta[:, -1], num_states)
    tiled_x = np.column_stack((tiled_x, tiled_throw_x))
    tiled_y = np.column_stack((tiled_y, tiled_throw_y))
    tiled_rotation = np.column_stack(
        (tiled_rotation, np.repeat(grid_throws.turn, num_states))
    )
    tiled_v = np.column_stack((tiled_v, np.zeros(num_throws * num_states)))
    tiled_theta = np.column_stack((tiled_theta, tiled_throw_theta))

    colliding_rows = np.flatnonzero(collision_mask.ravel())
    if colliding_rows.size:
        repeated_throws = repeat_grid_throws(grid_throws, num_states)
        collision_throws = state.Throws(
            angle_deg=repeated_throws.angle_deg[colliding_rows],
            speed=repeated_throws.speed[colliding_rows],
            turn=repeated_throws.turn[colliding_rows],
            team=repeated_throws.team[colliding_rows],
        )
        collision_final = physics.run_until_stopping(
            sheet_states=state.add_stones_from_throws(
                state.take_sheet_states(sheet_states, colliding_rows % num_states),
                collision_throws,
            )
        )
        tiled_x[colliding_rows] = collision_final.x
        tiled_y[colliding_rows] = collision_final.y
        tiled_rotation[colliding_rows] = collision_final.rotation_directions
        tiled_v[colliding_rows] = collision_final.velocities.v
        tiled_theta[colliding_rows] = collision_final.velocities.theta

    return state.SheetStates(
        first_team=tiled_first_team,
        x=tiled_x,
        y=tiled_y,
        rotation_directions=tiled_rotation,
        velocities=state.Velocities(v=tiled_v, theta=tiled_theta),
    )
