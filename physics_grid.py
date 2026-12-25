"""Collision-aware physics evaluation for fixed-sheet throw grids."""

from __future__ import annotations

import math
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numba import njit, prange

import physics
import physics_numba_fused
import state
from physics_boundary import _boundary_distance, outside_sheet
from constants import (
    NOT_IN_PLAY_X,
    SHEET_H_M,
    SHEET_W_M,
    STONE_RADIUS_M,
    STONE_INNER_RING_RADIUS_M,
    frac_pivot_time,
    g,
    mu,
)
from scratch.throw_collision_bounds import (
    collision_angle_ranges_numba,
    conservative_minimum_speeds_numba,
)

_DECELERATION = mu * g
_PIVOT_RADIUS = math.sqrt(
    STONE_RADIUS_M**2 / 2 + STONE_INNER_RING_RADIUS_M**2
)


@dataclass(frozen=True)
class GridPhysicsCache:
    """In-memory collision data reusable for nearby throws on these sheets."""

    bounds_min: np.ndarray
    bounds_max: np.ndarray
    bounds_found: np.ndarray
    minimum_speeds: np.ndarray
    group_indices: np.ndarray
    group_max_speeds: np.ndarray
    max_event_stats: np.ndarray
    max_was_simulated: np.ndarray

    @property
    def nbytes(self) -> int:
        return sum(
            array.nbytes
            for array in (
                self.bounds_min,
                self.bounds_max,
                self.bounds_found,
                self.minimum_speeds,
                self.group_indices,
                self.group_max_speeds,
                self.max_event_stats,
                self.max_was_simulated,
            )
        )


@dataclass(frozen=True)
class PerturbedGridStats:
    candidate_rows: int
    bound_miss_rows: int
    cache_handled_rows: int
    zero_collision_cached_rows: int
    one_collision_analytic_rows: int
    normal_physics_rows: int
    unique_empty_endpoint_rows: int
    diagnostic_seconds: float = 0.0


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


@njit(cache=True, parallel=True)
def _initialize_grid_outputs_kernel(
    num_throws,
    num_states,
    grid_turns,
    empty_x,
    empty_y,
    empty_theta,
    sheet_first_team,
    sheet_x,
    sheet_y,
    sheet_rotation,
    sheet_v,
    sheet_theta,
    output_first_team,
    output_x,
    output_y,
    output_rotation,
    output_v,
    output_theta,
):
    """Fill throw-major output boards and append their empty-sheet endpoints."""
    num_rows = num_throws * num_states
    num_stones = sheet_x.shape[1]
    for row in prange(num_rows):
        throw_index = row // num_states
        state_index = row - throw_index * num_states
        output_first_team[row] = sheet_first_team[state_index]
        for stone_index in range(num_stones):
            output_x[row, stone_index] = sheet_x[state_index, stone_index]
            output_y[row, stone_index] = sheet_y[state_index, stone_index]
            output_rotation[row, stone_index] = sheet_rotation[
                state_index, stone_index
            ]
            output_v[row, stone_index] = sheet_v[state_index, stone_index]
            output_theta[row, stone_index] = sheet_theta[
                state_index, stone_index
            ]
        output_x[row, num_stones] = empty_x[throw_index]
        output_y[row, num_stones] = empty_y[throw_index]
        output_rotation[row, num_stones] = grid_turns[throw_index]
        output_v[row, num_stones] = 0.0
        output_theta[row, num_stones] = empty_theta[throw_index]


@njit(cache=True)
def _grid_fallback_rows_kernel(
    collision_mask,
    speeds,
    group_indices,
    group_max_speeds,
    handled,
):
    """Build flattened unresolved collision rows without Python row loops."""
    num_throws, num_states = collision_mask.shape
    count = 0
    for throw_index in range(num_throws):
        group_index = group_indices[throw_index]
        needs_fallback_speed = speeds[throw_index] < group_max_speeds[group_index]
        if not needs_fallback_speed:
            continue
        for state_index in range(num_states):
            if collision_mask[throw_index, state_index] and not handled[
                throw_index, state_index
            ]:
                count += 1
    rows = np.empty(count, dtype=np.int64)
    cursor = 0
    for throw_index in range(num_throws):
        group_index = group_indices[throw_index]
        if speeds[throw_index] >= group_max_speeds[group_index]:
            continue
        for state_index in range(num_states):
            if collision_mask[throw_index, state_index] and not handled[
                throw_index, state_index
            ]:
                rows[cursor] = throw_index * num_states + state_index
                cursor += 1
    return rows


@njit(cache=True, parallel=True)
def _place_collision_bounds_kernel(
    active_state_indices,
    active_stone_indices,
    angle_minimum,
    angle_maximum,
    angle_found,
    stone_minimum_speeds,
    num_states,
    num_stones,
):
    bounds_min = np.full((num_states, num_stones, 2), np.nan)
    bounds_max = np.full((num_states, num_stones, 2), np.nan)
    bounds_found = np.zeros((num_states, num_stones, 2), dtype=np.bool_)
    minimum_speeds = np.full((num_states, num_stones), np.inf)
    for active_index in prange(active_state_indices.size):
        state_index = active_state_indices[active_index]
        stone_index = active_stone_indices[active_index]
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
            bounds_found[state_index, stone_index, turn_index] = angle_found[
                bound_index
            ]
    return bounds_min, bounds_max, bounds_found, minimum_speeds


@njit(cache=True)
def _max_throw_by_group_kernel(speeds, group_indices, num_groups):
    max_throw_indices = np.zeros(num_groups, dtype=np.int64)
    group_max_speeds = np.full(num_groups, -np.inf, dtype=np.float64)
    for throw_index in range(speeds.size):
        group_index = group_indices[throw_index]
        if speeds[throw_index] > group_max_speeds[group_index]:
            group_max_speeds[group_index] = speeds[throw_index]
            max_throw_indices[group_index] = throw_index
    return max_throw_indices, group_max_speeds


@njit(cache=True, parallel=True)
def _perturbed_collision_mask_kernel(
    angles,
    speeds,
    turns,
    source_state_indices,
    sheet_x,
    angle_minimum,
    angle_maximum,
    angle_found,
    minimum_speeds,
    angle_tolerance,
):
    """Apply cached per-sheet bounds to sparse state/throw row pairs."""
    num_rows = angles.size
    num_stones = sheet_x.shape[1]
    collision_mask = np.zeros(num_rows, dtype=np.bool_)
    for row in prange(num_rows):
        state_index = source_state_indices[row]
        turn_index = 0 if turns[row] == -1 else 1
        angle = angles[row]
        speed = speeds[row]
        for stone_index in range(num_stones):
            if sheet_x[state_index, stone_index] == NOT_IN_PLAY_X:
                continue
            if not angle_found[state_index, stone_index, turn_index]:
                continue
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
                collision_mask[row] = True
                break
    return collision_mask


@njit(cache=True, parallel=True)
def _initialize_perturbed_rows_kernel(
    candidate_indices,
    num_perturbations,
    num_states,
    perturbed_angles,
    perturbed_turns,
    endpoint_throw_slots,
    endpoint_indices,
    endpoint_x,
    endpoint_y,
    endpoint_theta,
    grid_angles,
    cache_group_indices,
    sheet_first_team,
    sheet_x,
    sheet_y,
    sheet_rotation,
    sheet_v,
    sheet_theta,
    output_first_team,
    output_x,
    output_y,
    output_rotation,
    output_v,
    output_theta,
    source_state_indices,
    group_indices,
    same_angle_as_grid,
):
    """Fuse row-to-source mapping, endpoint lookup, and result initialization."""
    num_rows = candidate_indices.size * num_perturbations
    num_stones = sheet_x.shape[1]
    for row in prange(num_rows):
        candidate_slot = row // num_perturbations
        variant_index = row - candidate_slot * num_perturbations
        flat_candidate = candidate_indices[candidate_slot]
        throw_index = flat_candidate // num_states
        state_index = flat_candidate - throw_index * num_states
        endpoint_slot = endpoint_throw_slots[throw_index]
        endpoint_index = endpoint_indices[
            endpoint_slot * num_perturbations + variant_index
        ]
        output_first_team[row] = sheet_first_team[state_index]
        source_state_indices[row] = state_index
        group_indices[row] = cache_group_indices[throw_index]
        same_angle_as_grid[row] = (
            perturbed_angles[row] == grid_angles[throw_index]
        )
        for stone_index in range(num_stones):
            output_x[row, stone_index] = sheet_x[state_index, stone_index]
            output_y[row, stone_index] = sheet_y[state_index, stone_index]
            output_rotation[row, stone_index] = sheet_rotation[
                state_index, stone_index
            ]
            output_v[row, stone_index] = sheet_v[state_index, stone_index]
            output_theta[row, stone_index] = sheet_theta[
                state_index, stone_index
            ]
        output_x[row, num_stones] = endpoint_x[endpoint_index]
        output_y[row, num_stones] = endpoint_y[endpoint_index]
        output_rotation[row, num_stones] = perturbed_turns[row]
        output_v[row, num_stones] = 0.0
        output_theta[row, num_stones] = endpoint_theta[endpoint_index]


@njit(cache=True, parallel=True)
def _apply_one_collision_speed_scaling_kernel(
    sheet_x,
    sheet_y,
    grid_speeds,
    group_indices,
    group_max_speeds,
    collision_mask,
    max_event_stats,
    max_was_simulated,
    output_x,
    output_y,
    output_rotation,
    output_v,
    output_theta,
    handled,
):
    num_throws = grid_speeds.size
    num_states = sheet_x.shape[0]
    num_stones = sheet_x.shape[1]
    thrown_stone = num_stones
    for flat_index in prange(num_throws * num_states):
        throw_index = flat_index // num_states
        state_index = flat_index - throw_index * num_states
        if not collision_mask[throw_index, state_index]:
            continue
        group_index = group_indices[throw_index]
        speed = grid_speeds[throw_index]
        if speed >= group_max_speeds[group_index]:
            continue
        stats = max_event_stats[group_index, state_index]
        if not max_was_simulated[group_index, state_index]:
            continue
        if stats[0] == 0.0:
            handled[throw_index, state_index] = True
            continue
        if stats[0] != 1.0:
            continue
        first = int(stats[2])
        second = int(stats[3])
        if first != thrown_stone and second != thrown_stone:
            continue

        if first == thrown_stone:
            max_incoming_speed = stats[8]
            target_incoming_speed = stats[10]
            theta_thrown_after = stats[13]
            speed_thrown_after = stats[12]
            theta_target_after = stats[15]
            speed_target_after = stats[14]
        else:
            max_incoming_speed = stats[10]
            target_incoming_speed = stats[8]
            theta_thrown_after = stats[15]
            speed_thrown_after = stats[14]
            theta_target_after = stats[13]
            speed_target_after = stats[12]
        if max_incoming_speed <= 0.0 or target_incoming_speed > 1e-12:
            continue

        impact_speed_squared = speed * speed - 2.0 * _DECELERATION * stats[1]
        if impact_speed_squared <= 1e-10:
            continue
        scale = math.sqrt(impact_speed_squared) / max_incoming_speed
        row = flat_index
        output_x[row, first] = stats[4]
        output_y[row, first] = stats[5]
        output_x[row, second] = stats[6]
        output_y[row, second] = stats[7]
        physics_numba_fused._separate_sim(output_x[row], output_y[row])

        output_speeds = (
            speed_thrown_after * scale,
            speed_target_after * scale,
        )
        output_headings = (theta_thrown_after, theta_target_after)
        target_stone = second if first == thrown_stone else first
        output_indices = (thrown_stone, target_stone)
        analytic_valid = True
        for moving_index in range(2):
            stone_index = output_indices[moving_index]
            outgoing_speed = output_speeds[moving_index]
            theta_start = output_headings[moving_index]
            x_start = output_x[row, stone_index]
            y_start = output_y[row, stone_index]
            if outgoing_speed > 0.0:
                distance = outgoing_speed * outgoing_speed / (
                    2.0 * _DECELERATION
                )
                rotation = output_rotation[row, stone_index]
                if outside_sheet(x_start, y_start):
                    output_x[row, stone_index] = NOT_IN_PLAY_X
                    output_y[row, stone_index] = NOT_IN_PLAY_X
                    output_theta[row, stone_index] = 0.0
                    output_v[row, stone_index] = 0.0
                    continue
                curvature = (
                    rotation / _PIVOT_RADIUS * frac_pivot_time
                    if rotation != 0
                    else 0.0
                )
                exit_distance = _boundary_distance(
                    x_start, y_start, theta_start, curvature, distance
                )
                if rotation == 0:
                    end_x = x_start + math.cos(theta_start) * distance
                    end_y = y_start + math.sin(theta_start) * distance
                    theta_end = theta_start
                else:
                    curvature = rotation / _PIVOT_RADIUS * frac_pivot_time
                    theta_end = theta_start + curvature * distance
                    end_x = x_start + (
                        math.sin(theta_end) - math.sin(theta_start)
                    ) / curvature
                    end_y = y_start + (
                        math.cos(theta_start) - math.cos(theta_end)
                    ) / curvature
                if outside_sheet(end_x, end_y):
                    output_x[row, stone_index] = NOT_IN_PLAY_X
                    output_y[row, stone_index] = NOT_IN_PLAY_X
                    output_theta[row, stone_index] = 0.0
                    output_v[row, stone_index] = 0.0
                    continue
                if math.isfinite(exit_distance):
                    # The path/event calculation says it exits, but the
                    # computed endpoint remains in play. Defer uncertain cases.
                    analytic_valid = False
                    break
                output_x[row, stone_index] = end_x
                output_y[row, stone_index] = end_y
                output_theta[row, stone_index] = theta_end
            else:
                output_theta[row, stone_index] = theta_start
            output_v[row, stone_index] = 0.0
        if analytic_valid:
            handled[throw_index, state_index] = True


@njit(cache=True, parallel=True)
def _apply_cached_perturbation_scaling_kernel(
    grid_speeds,
    source_state_indices,
    group_indices,
    same_angle_as_grid,
    collision_mask,
    group_max_speeds,
    max_event_stats,
    max_was_simulated,
    output_rotation,
    output_x,
    output_y,
    output_v,
    output_theta,
    handled,
):
    """Reuse cached exact-angle max-speed events for perturbed speed rows."""
    num_rows = grid_speeds.size
    num_stones = output_x.shape[1] - 1
    thrown_stone = num_stones
    for row in prange(num_rows):
        if not collision_mask[row] or not same_angle_as_grid[row]:
            continue
        group_index = group_indices[row]
        speed = grid_speeds[row]
        if speed >= group_max_speeds[group_index]:
            continue
        state_index = source_state_indices[row]
        if not max_was_simulated[group_index, state_index]:
            # The grid's maximum speed was a proven bound miss, so every
            # slower throw on this same angle and curl is also a miss.
            handled[row] = True
            continue
        stats = max_event_stats[group_index, state_index]
        if stats[0] == 0.0:
            handled[row] = True
            continue
        if stats[0] != 1.0:
            continue
        first = int(stats[2])
        second = int(stats[3])
        if first != thrown_stone and second != thrown_stone:
            continue

        if first == thrown_stone:
            max_incoming_speed = stats[8]
            target_incoming_speed = stats[10]
            theta_thrown_after = stats[13]
            speed_thrown_after = stats[12]
            theta_target_after = stats[15]
            speed_target_after = stats[14]
        else:
            max_incoming_speed = stats[10]
            target_incoming_speed = stats[8]
            theta_thrown_after = stats[15]
            speed_thrown_after = stats[14]
            theta_target_after = stats[13]
            speed_target_after = stats[12]
        if max_incoming_speed <= 0.0 or target_incoming_speed > 1e-12:
            continue

        impact_speed_squared = speed * speed - 2.0 * _DECELERATION * stats[1]
        if impact_speed_squared <= 1e-10:
            continue
        scale = math.sqrt(impact_speed_squared) / max_incoming_speed
        output_x[row, first] = stats[4]
        output_y[row, first] = stats[5]
        output_x[row, second] = stats[6]
        output_y[row, second] = stats[7]
        physics_numba_fused._separate_sim(output_x[row], output_y[row])

        output_speeds = (
            speed_thrown_after * scale,
            speed_target_after * scale,
        )
        output_headings = (theta_thrown_after, theta_target_after)
        target_stone = second if first == thrown_stone else first
        output_indices = (thrown_stone, target_stone)
        analytic_valid = True
        for moving_index in range(2):
            stone_index = output_indices[moving_index]
            outgoing_speed = output_speeds[moving_index]
            theta_start = output_headings[moving_index]
            x_start = output_x[row, stone_index]
            y_start = output_y[row, stone_index]
            if outgoing_speed > 0.0:
                distance = outgoing_speed * outgoing_speed / (
                    2.0 * _DECELERATION
                )
                rotation = output_rotation[row, stone_index]
                if outside_sheet(x_start, y_start):
                    output_x[row, stone_index] = NOT_IN_PLAY_X
                    output_y[row, stone_index] = NOT_IN_PLAY_X
                    output_theta[row, stone_index] = 0.0
                    output_v[row, stone_index] = 0.0
                    continue
                curvature = (
                    rotation / _PIVOT_RADIUS * frac_pivot_time
                    if rotation != 0
                    else 0.0
                )
                exit_distance = _boundary_distance(
                    x_start, y_start, theta_start, curvature, distance
                )
                if rotation == 0:
                    end_x = x_start + math.cos(theta_start) * distance
                    end_y = y_start + math.sin(theta_start) * distance
                    theta_end = theta_start
                else:
                    theta_end = theta_start + curvature * distance
                    end_x = x_start + (
                        math.sin(theta_end) - math.sin(theta_start)
                    ) / curvature
                    end_y = y_start + (
                        math.cos(theta_start) - math.cos(theta_end)
                    ) / curvature
                if outside_sheet(end_x, end_y):
                    output_x[row, stone_index] = NOT_IN_PLAY_X
                    output_y[row, stone_index] = NOT_IN_PLAY_X
                    output_theta[row, stone_index] = 0.0
                    output_v[row, stone_index] = 0.0
                    continue
                if math.isfinite(exit_distance):
                    analytic_valid = False
                    break
                output_x[row, stone_index] = end_x
                output_y[row, stone_index] = end_y
                output_theta[row, stone_index] = theta_end
            else:
                output_theta[row, stone_index] = theta_start
            output_v[row, stone_index] = 0.0
        if analytic_valid:
            handled[row] = True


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


@njit(cache=True)
def _requires_normalization_kernel(sheet_x, sheet_y):
    radius_squared = STONE_RADIUS_M * STONE_RADIUS_M
    min_separation_squared = (2.0 * STONE_RADIUS_M) ** 2
    for state_index in range(sheet_x.shape[0]):
        for first_stone in range(sheet_x.shape[1]):
            first_x = sheet_x[state_index, first_stone]
            if first_x == NOT_IN_PLAY_X:
                continue
            first_y = sheet_y[state_index, first_stone]
            dx_out = max(max(-first_x, 0.0), first_x - SHEET_W_M)
            dy_out = max(max(-first_y, 0.0), first_y - SHEET_H_M)
            if dx_out * dx_out + dy_out * dy_out > radius_squared:
                return True
            for second_stone in range(first_stone + 1, sheet_x.shape[1]):
                second_x = sheet_x[state_index, second_stone]
                if second_x == NOT_IN_PLAY_X:
                    continue
                dx = first_x - second_x
                dy = first_y - sheet_y[state_index, second_stone]
                distance_squared = dx * dx + dy * dy
                if 0.0 < distance_squared <= min_separation_squared:
                    return True
    return False


def _requires_normalization(sheet_states: state.SheetStates) -> bool:
    """Check whether ordinary physics preprocessing would change the sheet."""
    return _requires_normalization_kernel(
        np.ascontiguousarray(sheet_states.x, dtype=np.float64),
        np.ascontiguousarray(sheet_states.y, dtype=np.float64),
    )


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
    sheet_states: state.SheetStates,
    grid_throws: state.Throws,
    *,
    bounds=None,
    angle_margin_deg: float = 0.0,
) -> np.ndarray:
    num_states, num_stones = sheet_states.x.shape
    num_throws = grid_throws.angle_deg.size
    if num_stones == 0:
        return np.zeros((num_throws, num_states), dtype=bool)

    if bounds is None:
        bounds = _collision_bounds(
            sheet_states,
            angle_min_deg=float(np.min(grid_throws.angle_deg)) - angle_margin_deg,
            angle_max_deg=float(np.max(grid_throws.angle_deg)) + angle_margin_deg,
        )
    bounds_min, bounds_max, bounds_found, minimum_speeds = bounds
    # Keep intervals conservative when a grid value lies on a tangent root.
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


def _collision_bounds(
    sheet_states: state.SheetStates,
    *,
    angle_min_deg: float,
    angle_max_deg: float,
):
    num_states, num_stones = sheet_states.x.shape
    if num_stones == 0:
        return (
            np.full((num_states, 0, 2), np.nan, dtype=np.float64),
            np.full((num_states, 0, 2), np.nan, dtype=np.float64),
            np.zeros((num_states, 0, 2), dtype=np.bool_),
            np.full((num_states, 0), np.inf, dtype=np.float64),
        )

    active_state_indices, active_stone_indices = np.nonzero(
        sheet_states.x != NOT_IN_PLAY_X
    )
    if not active_state_indices.size:
        return (
            np.full((num_states, num_stones, 2), np.nan, dtype=np.float64),
            np.full((num_states, num_stones, 2), np.nan, dtype=np.float64),
            np.zeros((num_states, num_stones, 2), dtype=np.bool_),
            np.full((num_states, num_stones), np.inf, dtype=np.float64),
        )

    positions = np.column_stack(
        (
            sheet_states.x[active_state_indices, active_stone_indices],
            sheet_states.y[active_state_indices, active_stone_indices],
        )
    ).astype(np.float64, copy=False)
    stone_turns = np.tile(np.array([-1, 1], dtype=np.int8), positions.shape[0])
    turn_positions = np.repeat(positions, 2, axis=0)
    angle_min = max(-89.999999, angle_min_deg)
    angle_max = min(89.999999, angle_max_deg)
    if angle_min >= angle_max:
        angle_min = max(-89.999999, angle_min_deg - 1e-8)
        angle_max = min(89.999999, angle_max_deg + 1e-8)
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

    return _place_collision_bounds_kernel(
        active_state_indices,
        active_stone_indices,
        angle_minimum,
        angle_maximum,
        found,
        stone_minimum_speeds,
        num_states,
        num_stones,
    )


def repeat_grid_throws(grid_throws: state.Throws, num_states: int) -> state.Throws:
    return state.Throws(
        angle_deg=np.repeat(grid_throws.angle_deg, num_states),
        speed=np.repeat(grid_throws.speed, num_states),
        turn=np.repeat(grid_throws.turn, num_states),
        team=np.repeat(grid_throws.team, num_states),
    )


def _run_grid_until_stopping_collision_only(
    sheet_states: state.SheetStates, grid_throws: state.Throws
) -> state.SheetStates:
    """Evaluate fixed-sheet grid throws, skipping only proven misses.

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


def run_grid_until_stopping_speed_reuse(
    sheet_states: state.SheetStates,
    grid_throws: state.Throws,
    *,
    return_cache: bool = False,
    cache_angle_margin_deg: float = 0.0,
) -> state.SheetStates | tuple[state.SheetStates, GridPhysicsCache | None]:
    """Reuse max-speed one-collision outcomes across slower grid speeds."""
    num_states = _validate_grid(sheet_states, grid_throws)
    num_throws, num_stones = grid_throws.angle_deg.size, sheet_states.x.shape[1]
    if _requires_normalization(sheet_states):
        result = _run_full_grid(sheet_states, grid_throws)
        return (result, None) if return_cache else result

    empty = state.empty_board(num_throws)
    empty_final = physics.run_until_stopping(
        sheet_states=state.add_stones_from_throws(empty, grid_throws)
    )
    angle_min = max(
        -89.999999,
        float(np.min(grid_throws.angle_deg)) - cache_angle_margin_deg,
    )
    angle_max = min(
        89.999999,
        float(np.max(grid_throws.angle_deg)) + cache_angle_margin_deg,
    )
    if angle_min == angle_max:
        angle_min = max(-89.999999, angle_min - 1e-8)
        angle_max = min(89.999999, angle_max + 1e-8)
    collision_bounds = _collision_bounds(
        sheet_states,
        angle_min_deg=angle_min,
        angle_max_deg=angle_max,
    )
    collision_mask = _collision_mask(
        sheet_states, grid_throws, bounds=collision_bounds
    )

    num_rows = num_throws * num_states
    output_shape = (num_rows, num_stones + 1)
    tiled_first_team = np.empty(num_rows, dtype=sheet_states.first_team.dtype)
    tiled_x = np.empty(output_shape, dtype=sheet_states.x.dtype)
    tiled_y = np.empty(output_shape, dtype=sheet_states.y.dtype)
    tiled_rotation = np.empty(
        output_shape, dtype=sheet_states.rotation_directions.dtype
    )
    tiled_v = np.empty(output_shape, dtype=sheet_states.velocities.v.dtype)
    tiled_theta = np.empty(output_shape, dtype=sheet_states.velocities.theta.dtype)
    _initialize_grid_outputs_kernel(
        num_throws,
        num_states,
        np.ascontiguousarray(grid_throws.turn, dtype=np.int8),
        np.ascontiguousarray(empty_final.x[:, -1]),
        np.ascontiguousarray(empty_final.y[:, -1]),
        np.ascontiguousarray(empty_final.velocities.theta[:, -1]),
        sheet_states.first_team,
        np.ascontiguousarray(sheet_states.x),
        np.ascontiguousarray(sheet_states.y),
        np.ascontiguousarray(sheet_states.rotation_directions),
        np.ascontiguousarray(sheet_states.velocities.v),
        np.ascontiguousarray(sheet_states.velocities.theta),
        tiled_first_team,
        tiled_x,
        tiled_y,
        tiled_rotation,
        tiled_v,
        tiled_theta,
    )

    angle_turn_pairs = np.column_stack(
        (grid_throws.angle_deg, grid_throws.turn)
    )
    unique_pairs, group_indices = np.unique(
        angle_turn_pairs, axis=0, return_inverse=True
    )
    num_groups = unique_pairs.shape[0]
    max_throw_indices, group_max_speeds = _max_throw_by_group_kernel(
        np.ascontiguousarray(grid_throws.speed, dtype=np.float64),
        np.ascontiguousarray(group_indices, dtype=np.int64),
        num_groups,
    )

    max_event_stats = np.zeros(
        (num_groups, num_states, 16), dtype=np.float64
    )
    max_was_simulated = np.zeros((num_groups, num_states), dtype=np.bool_)
    max_group_ids, max_state_ids = np.nonzero(
        collision_mask[max_throw_indices]
    )
    if max_group_ids.size:
        max_throw_ids = max_throw_indices[max_group_ids]
        max_throws = state.Throws(
            angle_deg=grid_throws.angle_deg[max_throw_ids],
            speed=grid_throws.speed[max_throw_ids],
            turn=grid_throws.turn[max_throw_ids],
            team=grid_throws.team[max_throw_ids],
        )
        max_inputs = state.add_stones_from_throws(
            state.take_sheet_states(sheet_states, max_state_ids), max_throws
        )
        max_final, max_stats = (
            physics_numba_fused.run_until_stopping_with_collision_stats(
                sheet_states=max_inputs
            )
        )
        max_event_stats[max_group_ids, max_state_ids] = max_stats
        max_was_simulated[max_group_ids, max_state_ids] = True
        max_rows = max_throw_indices[max_group_ids] * num_states + max_state_ids
        tiled_x[max_rows] = max_final.x
        tiled_y[max_rows] = max_final.y
        tiled_rotation[max_rows] = max_final.rotation_directions
        tiled_v[max_rows] = max_final.velocities.v
        tiled_theta[max_rows] = max_final.velocities.theta
        for group_index, max_throw_index in enumerate(max_throw_indices):
            duplicate_max = np.flatnonzero(
                (group_indices == group_index)
                & (grid_throws.speed == group_max_speeds[group_index])
            )
            if duplicate_max.size < 2:
                continue
            for duplicate_index in duplicate_max:
                if duplicate_index == max_throw_index:
                    continue
                for state_index in range(num_states):
                    if not collision_mask[max_throw_index, state_index]:
                        continue
                    source = max_throw_index * num_states + state_index
                    target = duplicate_index * num_states + state_index
                    tiled_x[target] = tiled_x[source]
                    tiled_y[target] = tiled_y[source]
                    tiled_rotation[target] = tiled_rotation[source]
                    tiled_v[target] = tiled_v[source]
                    tiled_theta[target] = tiled_theta[source]

    handled = np.zeros((num_throws, num_states), dtype=np.bool_)
    _apply_one_collision_speed_scaling_kernel(
        np.ascontiguousarray(sheet_states.x, dtype=np.float64),
        np.ascontiguousarray(sheet_states.y, dtype=np.float64),
        np.ascontiguousarray(grid_throws.speed, dtype=np.float64),
        np.ascontiguousarray(group_indices, dtype=np.int64),
        np.ascontiguousarray(group_max_speeds, dtype=np.float64),
        np.ascontiguousarray(collision_mask, dtype=np.bool_),
        np.ascontiguousarray(max_event_stats, dtype=np.float64),
        np.ascontiguousarray(max_was_simulated, dtype=np.bool_),
        tiled_x,
        tiled_y,
        tiled_rotation,
        tiled_v,
        tiled_theta,
        handled,
    )

    fallback_rows = _grid_fallback_rows_kernel(
        np.ascontiguousarray(collision_mask),
        np.ascontiguousarray(grid_throws.speed, dtype=np.float64),
        np.ascontiguousarray(group_indices, dtype=np.int64),
        np.ascontiguousarray(group_max_speeds, dtype=np.float64),
        np.ascontiguousarray(handled),
    )
    if fallback_rows.size:
        rows = fallback_rows
        repeated_throws = repeat_grid_throws(grid_throws, num_states)
        fallback_throws = state.Throws(
            angle_deg=repeated_throws.angle_deg[rows],
            speed=repeated_throws.speed[rows],
            turn=repeated_throws.turn[rows],
            team=repeated_throws.team[rows],
        )
        fallback_final = physics.run_until_stopping(
            sheet_states=state.add_stones_from_throws(
                state.take_sheet_states(sheet_states, rows % num_states),
                fallback_throws,
            )
        )
        tiled_x[rows] = fallback_final.x
        tiled_y[rows] = fallback_final.y
        tiled_rotation[rows] = fallback_final.rotation_directions
        tiled_v[rows] = fallback_final.velocities.v
        tiled_theta[rows] = fallback_final.velocities.theta

    result = state.SheetStates(
        first_team=tiled_first_team,
        x=tiled_x,
        y=tiled_y,
        rotation_directions=tiled_rotation,
        velocities=state.Velocities(v=tiled_v, theta=tiled_theta),
    )
    if not return_cache:
        return result
    cache = GridPhysicsCache(
        bounds_min=collision_bounds[0],
        bounds_max=collision_bounds[1],
        bounds_found=collision_bounds[2],
        minimum_speeds=collision_bounds[3],
        group_indices=np.ascontiguousarray(group_indices, dtype=np.int64),
        group_max_speeds=np.ascontiguousarray(group_max_speeds),
        max_event_stats=max_event_stats,
        max_was_simulated=max_was_simulated,
    )
    return result, cache


def run_grid_until_stopping(
    sheet_states: state.SheetStates,
    grid_throws: state.Throws,
    *,
    return_cache: bool = False,
    cache_angle_margin_deg: float = 0.0,
) -> state.SheetStates | tuple[state.SheetStates, GridPhysicsCache | None]:
    """Evaluate a throw grid, reusing max-speed single-collision outcomes."""
    return run_grid_until_stopping_speed_reuse(
        sheet_states,
        grid_throws,
        return_cache=return_cache,
        cache_angle_margin_deg=cache_angle_margin_deg,
    )


def run_perturbed_grid_until_stopping(
    sheet_states: state.SheetStates,
    grid_throws: state.Throws,
    perturbed_throws: state.Throws,
    candidate_indices: np.ndarray,
    num_perturbations_per_candidate: int,
    cache: GridPhysicsCache,
    *,
    max_batch_rows: int | None = None,
    return_stats: bool = False,
) -> state.SheetStates | tuple[state.SheetStates, PerturbedGridStats]:
    """Evaluate robust-selection perturbations using an in-memory grid cache.

    Each perturbation row corresponds to one selected candidate and one
    source sheet state, in the candidate-major order produced by
    ``prepare_robust_throw_selection``.
    """
    num_states = _validate_grid(sheet_states, grid_throws)
    num_rows = perturbed_throws.angle_deg.size
    if num_perturbations_per_candidate <= 0:
        raise ValueError("num_perturbations_per_candidate must be positive")
    if candidate_indices.size * num_perturbations_per_candidate != num_rows:
        raise ValueError("candidate indices do not match perturbed throw rows")
    if max_batch_rows is not None and max_batch_rows <= 0:
        raise ValueError("max_batch_rows must be positive")
    if num_rows == 0:
        result = state.SheetStates(
            first_team=np.empty(0, dtype=sheet_states.first_team.dtype),
            x=np.empty((0, sheet_states.x.shape[1] + 1)),
            y=np.empty((0, sheet_states.y.shape[1] + 1)),
            rotation_directions=np.empty(
                (0, sheet_states.rotation_directions.shape[1] + 1),
                dtype=sheet_states.rotation_directions.dtype,
            ),
            velocities=state.Velocities(
                v=np.empty((0, sheet_states.velocities.v.shape[1] + 1)),
                theta=np.empty((0, sheet_states.velocities.theta.shape[1] + 1)),
            ),
        )
        stats = PerturbedGridStats(0, 0, 0, 0, 0, 0, 0)
        return (result, stats) if return_stats else result

    if np.any(candidate_indices < 0) or np.max(candidate_indices) // num_states >= grid_throws.angle_deg.size:
        raise ValueError("candidate index is outside the cached throw grid")

    # Perturbation offsets repeat for every candidate. Deduplicate endpoints
    # over the small throw-grid × noise-outcome table, not all state rows.
    first_throw_index = int(candidate_indices[0] // num_states)
    angle_offsets = (
        perturbed_throws.angle_deg[:num_perturbations_per_candidate]
        - grid_throws.angle_deg[first_throw_index]
    )
    speed_offsets = (
        perturbed_throws.speed[:num_perturbations_per_candidate]
        - grid_throws.speed[first_throw_index]
    )
    selected_throw_indices = np.unique(candidate_indices // num_states)
    endpoint_throw_slots = np.full(
        grid_throws.angle_deg.size, -1, dtype=np.int32
    )
    endpoint_throw_slots[selected_throw_indices] = np.arange(
        selected_throw_indices.size, dtype=np.int32
    )
    endpoint_throw_indices = np.repeat(
        selected_throw_indices,
        num_perturbations_per_candidate,
    )
    endpoint_variant_indices = np.tile(
        np.arange(num_perturbations_per_candidate, dtype=np.int64),
        selected_throw_indices.size,
    )
    endpoint_keys = np.column_stack(
        (
            grid_throws.angle_deg[endpoint_throw_indices]
            + angle_offsets[endpoint_variant_indices],
            grid_throws.speed[endpoint_throw_indices]
            + speed_offsets[endpoint_variant_indices],
            grid_throws.turn[endpoint_throw_indices],
            grid_throws.team[endpoint_throw_indices],
        )
    )
    unique_keys, endpoint_indices = np.unique(
        endpoint_keys, axis=0, return_inverse=True
    )
    unique_throws = state.Throws(
        angle_deg=unique_keys[:, 0],
        speed=unique_keys[:, 1],
        turn=unique_keys[:, 2].astype(np.int8),
        team=unique_keys[:, 3].astype(np.int8),
    )
    empty = state.empty_board(unique_keys.shape[0])
    empty_final = physics.run_until_stopping(
        sheet_states=state.add_stones_from_throws(empty, unique_throws)
    )

    output_shape = (num_rows, sheet_states.x.shape[1] + 1)
    output_first_team = np.empty(num_rows, dtype=sheet_states.first_team.dtype)
    output_x = np.empty(output_shape, dtype=sheet_states.x.dtype)
    output_y = np.empty(output_shape, dtype=sheet_states.y.dtype)
    output_rotation = np.empty(
        output_shape, dtype=sheet_states.rotation_directions.dtype
    )
    output_v = np.empty(output_shape, dtype=sheet_states.velocities.v.dtype)
    output_theta = np.empty(output_shape, dtype=sheet_states.velocities.theta.dtype)
    source_state_indices = np.empty(num_rows, dtype=np.int32)
    group_indices = np.empty(num_rows, dtype=np.int32)
    same_angle_as_grid = np.empty(num_rows, dtype=np.bool_)
    _initialize_perturbed_rows_kernel(
        candidate_indices,
        num_perturbations_per_candidate,
        num_states,
        np.ascontiguousarray(perturbed_throws.angle_deg, dtype=np.float64),
        np.ascontiguousarray(perturbed_throws.turn, dtype=np.int8),
        endpoint_throw_slots,
        endpoint_indices,
        np.ascontiguousarray(empty_final.x[:, -1]),
        np.ascontiguousarray(empty_final.y[:, -1]),
        np.ascontiguousarray(empty_final.velocities.theta[:, -1]),
        np.ascontiguousarray(grid_throws.angle_deg, dtype=np.float64),
        cache.group_indices,
        sheet_states.first_team,
        np.ascontiguousarray(sheet_states.x),
        np.ascontiguousarray(sheet_states.y),
        np.ascontiguousarray(sheet_states.rotation_directions),
        np.ascontiguousarray(sheet_states.velocities.v),
        np.ascontiguousarray(sheet_states.velocities.theta),
        output_first_team,
        output_x,
        output_y,
        output_rotation,
        output_v,
        output_theta,
        source_state_indices,
        group_indices,
        same_angle_as_grid,
    )

    collision_mask = _perturbed_collision_mask_kernel(
        np.ascontiguousarray(perturbed_throws.angle_deg, dtype=np.float64),
        np.ascontiguousarray(perturbed_throws.speed, dtype=np.float64),
        np.ascontiguousarray(perturbed_throws.turn, dtype=np.int8),
        source_state_indices,
        np.ascontiguousarray(sheet_states.x, dtype=np.float64),
        cache.bounds_min,
        cache.bounds_max,
        cache.bounds_found,
        cache.minimum_speeds,
        1e-7,
    )
    handled = np.zeros(num_rows, dtype=np.bool_)
    _apply_cached_perturbation_scaling_kernel(
        np.ascontiguousarray(perturbed_throws.speed, dtype=np.float64),
        source_state_indices,
        group_indices,
        same_angle_as_grid,
        collision_mask,
        cache.group_max_speeds,
        cache.max_event_stats,
        cache.max_was_simulated,
        output_rotation,
        output_x,
        output_y,
        output_v,
        output_theta,
        handled,
    )

    fallback_rows = np.flatnonzero(collision_mask & ~handled)
    batch_size = max_batch_rows or max(1, fallback_rows.size)
    for offset in range(0, fallback_rows.size, batch_size):
        rows = fallback_rows[offset : offset + batch_size]
        fallback_throws = state.Throws(
            angle_deg=perturbed_throws.angle_deg[rows],
            speed=perturbed_throws.speed[rows],
            turn=perturbed_throws.turn[rows],
            team=perturbed_throws.team[rows],
        )
        fallback_final = physics.run_until_stopping(
            sheet_states=state.add_stones_from_throws(
                state.take_sheet_states(sheet_states, source_state_indices[rows]),
                fallback_throws,
            )
        )
        output_x[rows] = fallback_final.x
        output_y[rows] = fallback_final.y
        output_rotation[rows] = fallback_final.rotation_directions
        output_v[rows] = fallback_final.velocities.v
        output_theta[rows] = fallback_final.velocities.theta

    result = state.SheetStates(
        first_team=output_first_team,
        x=output_x,
        y=output_y,
        rotation_directions=output_rotation,
        velocities=state.Velocities(v=output_v, theta=output_theta),
    )
    if not return_stats:
        return result
    stats_started = perf_counter()
    bound_miss_rows = int(num_rows - np.count_nonzero(collision_mask))
    cache_handled_rows = int(np.count_nonzero(handled))
    candidate_groups = group_indices
    eligible_for_cache = (
        collision_mask
        & same_angle_as_grid
        & (perturbed_throws.speed < cache.group_max_speeds[candidate_groups])
    )
    cached_event_counts = cache.max_event_stats[
        candidate_groups, source_state_indices, 0
    ]
    event_was_simulated = cache.max_was_simulated[
        candidate_groups, source_state_indices
    ]
    zero_collision_cached_rows = int(
        np.count_nonzero(
            eligible_for_cache & (~event_was_simulated | (cached_event_counts == 0.0))
        )
    )
    one_collision_analytic_rows = int(
        np.count_nonzero(handled & (cached_event_counts == 1.0))
    )
    diagnostic_seconds = perf_counter() - stats_started
    stats = PerturbedGridStats(
        candidate_rows=num_rows,
        bound_miss_rows=bound_miss_rows,
        cache_handled_rows=cache_handled_rows,
        zero_collision_cached_rows=zero_collision_cached_rows,
        one_collision_analytic_rows=one_collision_analytic_rows,
        normal_physics_rows=int(fallback_rows.size),
        unique_empty_endpoint_rows=int(unique_keys.shape[0]),
        diagnostic_seconds=diagnostic_seconds,
    )
    return result, stats
