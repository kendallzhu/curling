"""Physics traces used by the interactive throw preview."""

from dataclasses import dataclass
import math

import numpy as np

from constants import (
    NOT_IN_PLAY_X,
    STONE_INNER_RING_RADIUS_M,
    STONE_RADIUS_M,
    frac_pivot_time,
    frame_time,
    g,
    mu,
)
from physics import run_to_next_collision_or_stop_with_events
from state import SheetStates, Throw, add_new_stone


@dataclass(frozen=True)
class ProjectedPath:
    team: int
    line_points: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class ProjectedCollision:
    first_center: tuple[float, float]
    second_center: tuple[float, float]
    contact_point: tuple[float, float]


@dataclass(frozen=True)
class ThrowProjection:
    paths: tuple[ProjectedPath, ...]
    collisions: tuple[ProjectedCollision, ...]


def _capped_points(points, max_points):
    if len(points) <= max_points:
        return tuple(points)
    indices = np.linspace(0, len(points) - 1, max_points, dtype=int)
    return tuple(points[index] for index in indices)


def _sample_physics_segment(
    start, end, speed, theta, rotation_direction, duration, max_spacing_s=0.025
):
    subdivisions = max(1, min(4, math.ceil(duration / max_spacing_s)))
    deceleration = mu * g
    turn_factor = (
        rotation_direction
        / math.sqrt(STONE_RADIUS_M**2 / 2 + STONE_INNER_RING_RADIUS_M**2)
        * frac_pivot_time
        if rotation_direction != 0
        else 0.0
    )
    samples = []
    for index in range(1, subdivisions + 1):
        elapsed = duration * index / subdivisions
        distance = speed * elapsed - deceleration * elapsed**2 / 2
        current_theta = theta + turn_factor * distance
        if rotation_direction == 0:
            x = start[0] + math.cos(theta) * distance
            y = start[1] + math.sin(theta) * distance
        else:
            x = start[0] + (math.sin(current_theta) - math.sin(theta)) / turn_factor
            y = start[1] + (math.cos(theta) - math.cos(current_theta)) / turn_factor
        samples.append((x, y))
    if end is not None:
        samples[-1] = end
    return samples


def minimum_distance_to_physics_segment(
    target,
    start,
    end,
    speed,
    theta,
    rotation_direction,
    duration,
    *,
    max_spacing_s=0.05,
):
    """Approximate point-to-curve distance using short chords along one segment."""
    if duration <= 0:
        return math.hypot(target[0] - start[0], target[1] - start[1])

    subdivisions = max(1, math.ceil(duration / max_spacing_s))
    elapsed = np.linspace(0.0, duration, subdivisions + 1)
    distance = speed * elapsed - (mu * g / 2) * elapsed**2
    turn_factor = (
        rotation_direction
        / math.sqrt(STONE_RADIUS_M**2 / 2 + STONE_INNER_RING_RADIUS_M**2)
        * frac_pivot_time
        if rotation_direction != 0
        else 0.0
    )
    current_theta = theta + turn_factor * distance
    if rotation_direction == 0:
        x = start[0] + math.cos(theta) * distance
        y = start[1] + math.sin(theta) * distance
    else:
        x = start[0] + (np.sin(current_theta) - math.sin(theta)) / turn_factor
        y = start[1] + (math.cos(theta) - np.cos(current_theta)) / turn_factor
    x[-1], y[-1] = end

    dx = np.diff(x)
    dy = np.diff(y)
    length_squared = dx**2 + dy**2
    projection = np.divide(
        (target[0] - x[:-1]) * dx + (target[1] - y[:-1]) * dy,
        length_squared,
        out=np.zeros_like(length_squared),
        where=length_squared > 0,
    )
    projection = np.clip(projection, 0.0, 1.0)
    nearest_x = x[:-1] + projection * dx
    nearest_y = y[:-1] + projection * dy
    return float(
        np.sqrt(
            np.min((target[0] - nearest_x) ** 2 + (target[1] - nearest_y) ** 2)
        )
    )


def run_throw_projection(
    sheet_states: SheetStates,
    throw: Throw,
    *,
    max_frame_time: float = frame_time,
    max_points_per_path: int = 100,
    max_steps: int = 2000,
) -> ThrowProjection:
    """Simulate one configured throw and collect sampled paths and contacts."""
    if sheet_states.x.shape[0] != 1:
        raise ValueError("throw projection expects exactly one sheet state")
    if max_points_per_path < 2:
        raise ValueError("max_points_per_path must be at least two")

    states = add_new_stone(sheet_states, throw)
    stone_count = states.x.shape[1]
    teams = states.stone_teams()[0]
    line_points = [[] for _ in range(stone_count)]
    thrown_index = stone_count - 1
    release_point = (float(states.x[0, thrown_index]), float(states.y[0, thrown_index]))
    line_points[thrown_index].append(release_point)
    collisions = []

    for _ in range(max_steps):
        if not np.any(states.velocities.v[0] > 0):
            break

        previous_x = states.x[0].copy()
        previous_y = states.y[0].copy()
        previous_speed = states.velocities.v[0].copy()
        previous_theta = states.velocities.theta[0].copy()
        step_times, states, collision_pairs = run_to_next_collision_or_stop_with_events(
            sheet_states=states, max_frame_time=max_frame_time
        )
        duration = float(step_times[0, 0])

        for stone_index in range(stone_count):
            if previous_x[stone_index] == NOT_IN_PLAY_X:
                continue
            old_point = (float(previous_x[stone_index]), float(previous_y[stone_index]))
            new_point = (
                None
                if states.x[0, stone_index] == NOT_IN_PLAY_X
                else (float(states.x[0, stone_index]), float(states.y[0, stone_index]))
            )
            if old_point != new_point:
                if not line_points[stone_index]:
                    line_points[stone_index].append(old_point)
                line_points[stone_index].extend(
                    _sample_physics_segment(
                        start=old_point,
                        end=new_point,
                        speed=float(previous_speed[stone_index]),
                        theta=float(previous_theta[stone_index]),
                        rotation_direction=int(states.rotation_directions[0, stone_index]),
                        duration=duration,
                    )
                )

        first_index, second_index = collision_pairs[0]
        if first_index >= 0:
            first_x, first_y = states.x[0, first_index], states.y[0, first_index]
            second_x, second_y = states.x[0, second_index], states.y[0, second_index]
            dx, dy = second_x - first_x, second_y - first_y
            distance = float(np.hypot(dx, dy))
            if distance > 0:
                collisions.append(
                    ProjectedCollision(
                        first_center=(float(first_x), float(first_y)),
                        second_center=(float(second_x), float(second_y)),
                        contact_point=(
                            float(first_x + STONE_RADIUS_M * dx / distance),
                            float(first_y + STONE_RADIUS_M * dy / distance),
                        ),
                    )
                )
    else:
        raise RuntimeError("throw projection exceeded its simulation step limit")

    paths = tuple(
        ProjectedPath(
            team=int(teams[index]),
            line_points=_capped_points(points, max_points_per_path * 4),
        )
        for index, points in enumerate(line_points)
        if len(points) >= 2
    )
    return ThrowProjection(paths=paths, collisions=tuple(collisions))
