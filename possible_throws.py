"""Prediction grids and a companion window for selecting curling throws."""

import time
from dataclasses import dataclass

import numpy as np
import pygame
from pygame._sdl2.video import Renderer, Texture, Window

import curling_nn
import physics
import scoring
from constants import (
    NOT_IN_PLAY_X,
    STONE_RADIUS_M,
    max_release_angle,
    max_release_speed,
    min_release_angle,
    min_release_speed,
)
from state import Throw, Throws, add_stones_from_throws, tile_sheet_states
from throw_projection import (
    ProjectedCollision,
    ProjectedPath,
    ThrowProjection,
    _capped_points,
    _sample_physics_segment,
)


WINDOW_SIZE = (1120, 700)
GRID_SIZE = 20
TURNS = (-1, 1)  # counterclockwise, clockwise
VALUE_MODE = "value"
IMMEDIATE_MODE = "immediate"

BACKGROUND = (20, 23, 30)
PANEL_BACKGROUND = (31, 35, 44)
TEXT_COLOR = (225, 228, 234)
MUTED_COLOR = (165, 172, 185)
RED_COLOR = (200, 50, 50)
YELLOW_COLOR = (200, 200, 20)
COUNTERCLOCKWISE_COLOR = (60, 100, 220)
ARROW_KEYS = (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_UP, pygame.K_DOWN)
ARROW_REPEAT_SECONDS = 0.05


@dataclass(frozen=True)
class PossibleThrowScores:
    """Score predictions indexed by curl direction, angle, and speed."""

    angles_deg: np.ndarray
    speeds: np.ndarray
    immediate_scores: np.ndarray
    expected_final_scores: np.ndarray
    throwing_team: int
    trajectories: "CandidateTrajectoryCache | None" = None

    def scores_for(self, mode: str) -> np.ndarray:
        if mode == VALUE_MODE:
            return self.expected_final_scores
        if mode == IMMEDIATE_MODE:
            return self.immediate_scores
        raise ValueError(f"unknown possible-throw score mode: {mode}")


@dataclass(frozen=True)
class CandidateTrajectoryCache:
    """Saved physics path parameters and projections for every heatmap throw."""

    candidate_indices: np.ndarray
    stone_indices: np.ndarray
    step_indices: np.ndarray
    starts: np.ndarray
    speeds: np.ndarray
    thetas: np.ndarray
    rotation_directions: np.ndarray
    durations: np.ndarray
    ends: np.ndarray
    chord_candidate_indices: np.ndarray
    chord_starts: np.ndarray
    chord_ends: np.ndarray
    stone_teams: np.ndarray
    collisions: tuple[tuple[ProjectedCollision, ...], ...]

    @property
    def candidate_count(self):
        return len(self.stone_teams)

    def projection_for(self, candidate_index: int) -> ThrowProjection:
        paths = []
        candidate_segments = np.flatnonzero(
            self.candidate_indices == candidate_index
        )
        for stone_index in np.unique(self.stone_indices[candidate_segments]):
            segment_indices = candidate_segments[
                self.stone_indices[candidate_segments] == stone_index
            ]
            segment_indices = segment_indices[
                np.argsort(self.step_indices[segment_indices], kind="stable")
            ]
            points = []
            for segment_index in segment_indices:
                start = tuple(self.starts[segment_index])
                end = tuple(self.ends[segment_index])
                segment_points = _sample_physics_segment(
                    start,
                    end,
                    float(self.speeds[segment_index]),
                    float(self.thetas[segment_index]),
                    int(self.rotation_directions[segment_index]),
                    float(self.durations[segment_index]),
                    max_spacing_s=0.025,
                )
                if not points:
                    points.append(start)
                elif points[-1] != start:
                    points.append(start)
                points.extend(segment_points)
            if len(points) >= 2:
                paths.append(
                    ProjectedPath(
                        team=int(self.stone_teams[candidate_index, stone_index]),
                        line_points=_capped_points(points, 400),
                    )
                )
        return ThrowProjection(
            paths=tuple(paths),
            collisions=self.collisions[candidate_index],
        )


def _simulate_candidates_with_trajectories(states, *, max_steps=2000):
    """Run the batch once while saving each quadratic-in-time motion segment."""
    candidate_count, stone_count = states.x.shape
    stone_teams = states.stone_teams()
    collision_records = [[] for _ in range(candidate_count)]
    segment_records = []
    chord_candidate_indices = []
    chord_starts = []
    chord_ends = []

    for step_index in range(max_steps):
        previous_speed = states.velocities.v.copy()
        if not np.any(previous_speed > 0):
            break
        previous_x = states.x.copy()
        previous_y = states.y.copy()
        previous_theta = states.velocities.theta.copy()
        previous_rotation = states.rotation_directions.copy()
        step_times, states, collision_pairs = (
            physics.run_to_next_collision_or_stop_with_events(
                sheet_states=states, max_frame_time=np.inf
            )
        )

        for candidate_index in np.flatnonzero(previous_speed.max(axis=1) > 0):
            duration = float(step_times[candidate_index, 0])
            if not np.isfinite(duration) or duration <= 0:
                continue
            for stone_index in np.flatnonzero(previous_speed[candidate_index] > 0):
                if previous_x[candidate_index, stone_index] == NOT_IN_PLAY_X:
                    continue
                start = (
                    float(previous_x[candidate_index, stone_index]),
                    float(previous_y[candidate_index, stone_index]),
                )
                end = (
                    float(states.x[candidate_index, stone_index]),
                    float(states.y[candidate_index, stone_index]),
                )
                speed = float(previous_speed[candidate_index, stone_index])
                theta = float(previous_theta[candidate_index, stone_index])
                rotation = int(previous_rotation[candidate_index, stone_index])
                points = _sample_physics_segment(
                    start, None if end[0] == NOT_IN_PLAY_X else end,
                    speed, theta, rotation, duration, max_spacing_s=0.025,
                )
                end = points[-1]
                segment_records.append(
                    (
                        candidate_index,
                        stone_index,
                        step_index,
                        start,
                        speed,
                        theta,
                        rotation,
                        duration,
                        end,
                    )
                )
                sampled_path = np.asarray([start, *points], dtype=float)
                chord_count = len(sampled_path) - 1
                chord_candidate_indices.append(
                    np.full(chord_count, candidate_index, dtype=np.int32)
                )
                chord_starts.append(sampled_path[:-1])
                chord_ends.append(sampled_path[1:])

            first_index, second_index = collision_pairs[candidate_index]
            if first_index >= 0:
                first = (
                    float(states.x[candidate_index, first_index]),
                    float(states.y[candidate_index, first_index]),
                )
                second = (
                    float(states.x[candidate_index, second_index]),
                    float(states.y[candidate_index, second_index]),
                )
                dx, dy = second[0] - first[0], second[1] - first[1]
                distance = float(np.hypot(dx, dy))
                if distance > 0:
                    collision_records[candidate_index].append(
                        ProjectedCollision(
                            first_center=first,
                            second_center=second,
                            contact_point=(
                                first[0] + STONE_RADIUS_M * dx / distance,
                                first[1] + STONE_RADIUS_M * dy / distance,
                            ),
                        )
                    )
    else:
        raise RuntimeError("possible-throw simulation exceeded its step limit")

    if segment_records:
        candidate_indices, stone_indices, step_indices, starts, speeds, thetas, rotations, durations, ends = zip(*segment_records)
        starts_array = np.asarray(starts, dtype=float)
        ends_array = np.asarray(ends, dtype=float)
    else:
        candidate_indices = stone_indices = step_indices = rotations = ()
        speeds = thetas = durations = ()
        starts_array = ends_array = np.empty((0, 2), dtype=float)
    return states, CandidateTrajectoryCache(
        candidate_indices=np.asarray(candidate_indices, dtype=np.int32),
        stone_indices=np.asarray(stone_indices, dtype=np.int16),
        step_indices=np.asarray(step_indices, dtype=np.int16),
        starts=starts_array,
        speeds=np.asarray(speeds, dtype=float),
        thetas=np.asarray(thetas, dtype=float),
        rotation_directions=np.asarray(rotations, dtype=np.int8),
        durations=np.asarray(durations, dtype=float),
        ends=ends_array,
        chord_candidate_indices=(
            np.concatenate(chord_candidate_indices)
            if chord_candidate_indices
            else np.empty(0, dtype=np.int32)
        ),
        chord_starts=(
            np.concatenate(chord_starts, axis=0)
            if chord_starts
            else np.empty((0, 2), dtype=float)
        ),
        chord_ends=(
            np.concatenate(chord_ends, axis=0)
            if chord_ends
            else np.empty((0, 2), dtype=float)
        ),
        stone_teams=stone_teams,
        collisions=tuple(tuple(records) for records in collision_records),
    )


def compute_possible_throw_scores(
    sheet_states,
    team: int,
    value_network,
    normalizer,
    *,
    grid_size: int = GRID_SIZE,
) -> PossibleThrowScores:
    """Simulate both curl directions over a speed/angle grid in one batch."""
    if sheet_states.x.shape[0] != 1:
        raise ValueError("possible-throw predictions expect exactly one sheet state")
    if grid_size < 2:
        raise ValueError("grid_size must be at least two")

    angles = np.linspace(min_release_angle, max_release_angle, grid_size)
    speeds = np.linspace(min_release_speed, max_release_speed, grid_size)
    angle_grid, speed_grid = np.meshgrid(angles, speeds, indexing="ij")
    candidates_per_direction = grid_size * grid_size
    throws = Throws(
        angle_deg=-np.tile(angle_grid.ravel(), len(TURNS)),
        speed=np.tile(speed_grid.ravel(), len(TURNS)),
        turn=np.repeat(np.asarray(TURNS), candidates_per_direction),
        team=np.full(len(TURNS) * candidates_per_direction, team, dtype=int),
    )
    candidate_states = tile_sheet_states(sheet_states, len(throws.team))
    settled_states, trajectories = _simulate_candidates_with_trajectories(
        add_stones_from_throws(candidate_states, throws)
    )

    immediate = scoring.get_net_score_for_team(settled_states, team).reshape(
        len(TURNS), grid_size, grid_size
    )
    if settled_states.x.shape[1] >= value_network.num_stones:
        # The value network is not trained on full boards; the final throw has
        # an exact score, matching the bot's value-based search behavior.
        expected_final = immediate.copy()
    else:
        features = curling_nn.ValueInputFeatures.create_of_sheet_states(
            settled_states, normalizer, value_network.num_stones
        )
        network_output = value_network.run(features[:, :, None])
        red_minus_yellow = value_network.expected_score(network_output)
        team_perspective = red_minus_yellow if team == 0 else -red_minus_yellow
        expected_final = team_perspective.reshape(
            len(TURNS), grid_size, grid_size
        )

    return PossibleThrowScores(
        angles_deg=angles,
        speeds=speeds,
        immediate_scores=immediate,
        expected_final_scores=expected_final,
        throwing_team=team,
        trajectories=trajectories,
    )


def select_best_throw_index_for_point(
    sheet_states,
    scores: PossibleThrowScores,
    target,
    previous_angle: float,
    previous_speed: float,
    *,
    max_steps: int = 2000,
) -> int:
    """Find the closest saved throw path without running another simulation."""
    if sheet_states.x.shape[0] != 1:
        raise ValueError("board-point throw selection expects one sheet state")
    trajectories = scores.trajectories
    if trajectories is None or not len(trajectories.chord_candidate_indices):
        raise ValueError("possible-throw trajectories have not been cached")
    target = np.asarray(target, dtype=float)
    starts = trajectories.chord_starts
    vectors = trajectories.chord_ends - starts
    length_squared = np.einsum("ij,ij->i", vectors, vectors)
    projection = np.divide(
        np.einsum("ij,ij->i", target - starts, vectors),
        length_squared,
        out=np.zeros_like(length_squared),
        where=length_squared > 0,
    )
    projection = np.clip(projection, 0.0, 1.0)
    nearest = starts + projection[:, None] * vectors
    distances = np.linalg.norm(target - nearest, axis=1)
    closest_distances = np.full(trajectories.candidate_count, np.inf)
    np.minimum.at(
        closest_distances, trajectories.chord_candidate_indices, distances
    )
    minimum_distance = float(np.min(closest_distances))
    tied_candidates = np.flatnonzero(
        np.isclose(closest_distances, minimum_distance, rtol=1e-7, atol=1e-6)
    )
    candidates_per_direction = len(scores.angles_deg) * len(scores.speeds)
    local_indices = tied_candidates % candidates_per_direction
    angle_indices, speed_indices = np.unravel_index(
        local_indices, (len(scores.angles_deg), len(scores.speeds))
    )
    normalized_angles = (
        scores.angles_deg[angle_indices] - previous_angle
    ) / (max_release_angle - min_release_angle)
    normalized_speeds = (
        scores.speeds[speed_indices] - previous_speed
    ) / (max_release_speed - min_release_speed)
    tie_break_distances = normalized_angles**2 + normalized_speeds**2
    return int(tied_candidates[np.argmin(tie_break_distances)])


def throw_for_candidate(scores: PossibleThrowScores, candidate_index: int) -> Throw:
    candidates_per_direction = len(scores.angles_deg) * len(scores.speeds)
    turn = TURNS[candidate_index // candidates_per_direction]
    local_index = candidate_index % candidates_per_direction
    angle_index, speed_index = np.unravel_index(
        local_index, (len(scores.angles_deg), len(scores.speeds))
    )
    return Throw(
        angle_deg=-float(scores.angles_deg[angle_index]),
        speed=float(scores.speeds[speed_index]),
        turn=turn,
        team=scores.throwing_team,
    )


def select_best_throw_for_point(
    sheet_states,
    scores: PossibleThrowScores,
    target,
    previous_angle: float,
    previous_speed: float,
) -> Throw:
    """Select the closest cached throw path and return its throw parameters."""
    index = select_best_throw_index_for_point(
        sheet_states, scores, target, previous_angle, previous_speed
    )
    return throw_for_candidate(scores, index)


def _blend(first, second, amount):
    return tuple(
        round(a * (1.0 - amount) + b * amount)
        for a, b in zip(first, second)
    )


def _score_color(value, min_value, max_value, throwing_team):
    if max_value - min_value <= 1e-12:
        yellow_fraction = 0.5
    else:
        yellow_fraction = (float(value) - min_value) / (max_value - min_value)
        if throwing_team == 0:
            yellow_fraction = 1.0 - yellow_fraction
    return _blend(RED_COLOR, YELLOW_COLOR, yellow_fraction)


def _draw_mode_button(surface, rect, text, active):
    pygame.draw.rect(
        surface,
        (91, 102, 130) if active else (49, 54, 66),
        rect,
        border_radius=7,
    )
    font = pygame.font.SysFont(None, 21)
    label = font.render(text, True, TEXT_COLOR)
    surface.blit(label, label.get_rect(center=rect.center))


def _panel_layout(index):
    panel_width = 538
    panel = pygame.Rect(20 + index * 542, 96, panel_width, 538)
    plot = pygame.Rect(panel.x + 76, panel.y + 66, panel.width - 100, 390)
    return panel, plot


def select_throw_at(scores: PossibleThrowScores, position):
    """Return the nearest grid throw under a point in either heatmap."""
    for direction_index, turn_value in enumerate(TURNS):
        _, plot = _panel_layout(direction_index)
        if not plot.collidepoint(position):
            continue
        speed_index = round(
            (position[0] - plot.left)
            / (plot.width - 1)
            * (len(scores.speeds) - 1)
        )
        angle_index = round(
            (plot.bottom - 1 - position[1])
            / (plot.height - 1)
            * (len(scores.angles_deg) - 1)
        )
        speed_index = min(max(speed_index, 0), len(scores.speeds) - 1)
        angle_index = min(max(angle_index, 0), len(scores.angles_deg) - 1)
        return (
            float(scores.angles_deg[angle_index]),
            float(scores.speeds[speed_index]),
            turn_value,
        )
    return None


def step_throw_on_grid(
    scores: "PossibleThrowScores",
    angle_deg: float,
    speed: float,
    turn: int,
    key: int,
) -> tuple[float, float, int] | None:
    """Move one grid cell from the nearest current point, clamping at edges."""
    if key == pygame.K_SPACE:
        next_turn = -turn if turn in TURNS else 1
        return angle_deg, speed, next_turn

    angle_index = int(np.argmin(np.abs(scores.angles_deg - angle_deg)))
    speed_index = int(np.argmin(np.abs(scores.speeds - speed)))
    if key == pygame.K_LEFT:
        speed_index = max(0, speed_index - 1)
    elif key == pygame.K_RIGHT:
        speed_index = min(len(scores.speeds) - 1, speed_index + 1)
    elif key == pygame.K_UP:
        angle_index = min(len(scores.angles_deg) - 1, angle_index + 1)
    elif key == pygame.K_DOWN:
        angle_index = max(0, angle_index - 1)
    else:
        return None
    return (
        float(scores.angles_deg[angle_index]),
        float(scores.speeds[speed_index]),
        turn,
    )


def render_possible_throw_surface(
    scores: PossibleThrowScores | None,
    *,
    mode: str = VALUE_MODE,
    angle_deg: float = 0.0,
    speed: float = 2.2,
    turn: int = 1,
    size=WINDOW_SIZE,
):
    """Render the companion-window contents to a surface (also used by screenshots)."""
    pygame.font.init()
    surface = pygame.Surface(size)
    surface.fill(BACKGROUND)
    title_font = pygame.font.SysFont(None, 29)
    small_font = pygame.font.SysFont(None, 17)
    axis_font = pygame.font.SysFont(None, 18)
    surface.blit(title_font.render("Possible throws", True, TEXT_COLOR), (20, 20))
    controls = small_font.render(
        "Left/Right speed | Up/Down angle | Space curl", True, MUTED_COLOR
    )
    surface.blit(controls, controls.get_rect(topright=(1100, 27)))

    value_button = pygame.Rect(246, 15, 257, 40)
    immediate_button = pygame.Rect(513, 15, 208, 40)
    _draw_mode_button(
        surface, value_button, "Expected final score", mode == VALUE_MODE
    )
    _draw_mode_button(
        surface, immediate_button, "Immediate score", mode == IMMEDIATE_MODE
    )

    mode_scores = scores.scores_for(mode) if scores is not None else None
    min_score = float(np.min(mode_scores)) if mode_scores is not None else 0.0
    max_score = float(np.max(mode_scores)) if mode_scores is not None else 0.0
    direction_names = ("Counterclockwise", "Clockwise")
    for direction_index, turn_value in enumerate(TURNS):
        panel, plot = _panel_layout(direction_index)
        pygame.draw.rect(surface, PANEL_BACKGROUND, panel, border_radius=9)
        border = (174, 184, 211) if turn_value == turn else (75, 82, 98)
        pygame.draw.rect(surface, border, panel, width=2, border_radius=9)
        heading_color = (
            COUNTERCLOCKWISE_COLOR if turn_value == -1 else RED_COLOR
        )
        heading = title_font.render(
            direction_names[direction_index], True, heading_color
        )
        surface.blit(heading, (panel.x + 14, panel.y + 13))
        surface.blit(
            small_font.render("Angle (degrees)", True, MUTED_COLOR),
            (panel.x + 7, panel.y + 45),
        )

        if mode_scores is not None:
            assert scores is not None
            matrix = mode_scores[direction_index]
            grid_size = len(scores.angles_deg)
            for angle_index in range(grid_size):
                center_y = plot.bottom - 1 - round(
                    angle_index * (plot.height - 1) / (grid_size - 1)
                )
                top = (
                    plot.top
                    if angle_index == grid_size - 1
                    else (center_y + (plot.bottom - 1 - round(
                        (angle_index + 1) * (plot.height - 1) / (grid_size - 1)
                    ))) // 2
                )
                bottom = (
                    plot.bottom
                    if angle_index == 0
                    else (center_y + (plot.bottom - 1 - round(
                        (angle_index - 1) * (plot.height - 1) / (grid_size - 1)
                    ))) // 2 + 1
                )
                for speed_index in range(grid_size):
                    center_x = plot.left + round(
                        speed_index * (plot.width - 1) / (grid_size - 1)
                    )
                    left = (
                        plot.left
                        if speed_index == 0
                        else (center_x + plot.left + round(
                            (speed_index - 1) * (plot.width - 1) / (grid_size - 1)
                        )) // 2
                    )
                    right = (
                        plot.right
                        if speed_index == grid_size - 1
                        else (center_x + plot.left + round(
                            (speed_index + 1) * (plot.width - 1) / (grid_size - 1)
                        )) // 2 + 1
                    )
                    pygame.draw.rect(
                        surface,
                        _score_color(
                            matrix[angle_index, speed_index],
                            min_score,
                            max_score,
                            scores.throwing_team,
                        ),
                        pygame.Rect(left, top, right - left, bottom - top),
                    )

            pygame.draw.rect(surface, (135, 143, 159), plot, width=1)
            for tick_angle in (-4, -2, 0, 2, 4):
                tick_y = plot.bottom - 1 - round(
                    (tick_angle - min_release_angle)
                    / (max_release_angle - min_release_angle)
                    * (plot.height - 1)
                )
                pygame.draw.line(
                    surface, (88, 95, 109), (plot.left, tick_y),
                    (plot.right, tick_y), 1
                )
                label = axis_font.render(str(tick_angle), True, MUTED_COLOR)
                surface.blit(label, (plot.left - 31, tick_y - label.get_height() // 2))
            for tick_speed in (min_release_speed, 2.25, max_release_speed):
                tick_x = plot.left + round(
                    (tick_speed - min_release_speed)
                    / (max_release_speed - min_release_speed)
                    * (plot.width - 1)
                )
                pygame.draw.line(
                    surface, (88, 95, 109), (tick_x, plot.top),
                    (tick_x, plot.bottom), 1
                )
                label = axis_font.render(f"{tick_speed:.2f}", True, MUTED_COLOR)
                surface.blit(
                    label,
                    label.get_rect(midtop=(tick_x, plot.bottom + 5)),
                )

            marker_x = plot.left + round(
                (speed - min_release_speed)
                / (max_release_speed - min_release_speed)
                * (plot.width - 1)
            )
            marker_y = plot.bottom - 1 - round(
                (angle_deg - min_release_angle)
                / (max_release_angle - min_release_angle)
                * (plot.height - 1)
            )
            if turn_value == turn:
                pygame.draw.circle(
                    surface, (18, 20, 25), (marker_x, marker_y), 8
                )
                pygame.draw.circle(
                    surface, (255, 255, 255), (marker_x, marker_y), 5
                )
        else:
            pygame.draw.rect(surface, (75, 82, 98), plot, width=1)
            waiting = axis_font.render("Calculating throw predictions…", True, MUTED_COLOR)
            surface.blit(waiting, waiting.get_rect(center=plot.center))

        speed_label = axis_font.render("Speed (m/s)", True, MUTED_COLOR)
        surface.blit(speed_label, speed_label.get_rect(midtop=(plot.centerx, plot.bottom + 28)))

    if scores is not None:
        scale_label = small_font.render(
            "Score difference (stones)", True, MUTED_COLOR
        )
        surface.blit(
            scale_label, scale_label.get_rect(midtop=(560, 639))
        )
        legend = pygame.Rect(220, 660, 680, 13)
        for index in range(legend.width):
            fraction = index / max(1, legend.width - 1)
            value = min_score + fraction * (max_score - min_score)
            color = _score_color(
                value, min_score, max_score, scores.throwing_team
            )
            pygame.draw.line(
                surface, color, (legend.left + index, legend.top),
                (legend.left + index, legend.bottom - 1)
            )
        pygame.draw.rect(surface, (120, 127, 141), legend, width=1)
        high_label = small_font.render(
            "Red-favorable" if scores.throwing_team == 0 else "Yellow-favorable",
            True,
            MUTED_COLOR,
        )
        low_label = small_font.render(
            "Yellow-favorable" if scores.throwing_team == 0 else "Red-favorable",
            True,
            MUTED_COLOR,
        )
        surface.blit(low_label, (20, 657))
        surface.blit(high_label, high_label.get_rect(topright=(1100, 657)))
        low_value = small_font.render(f"{min_score:.1f}", True, MUTED_COLOR)
        high_value = small_font.render(f"{max_score:.1f}", True, MUTED_COLOR)
        surface.blit(low_value, (legend.left, legend.bottom + 2))
        surface.blit(
            high_value,
            high_value.get_rect(topright=(legend.right, legend.bottom + 2)),
        )
        if min_score < 0 < max_score:
            zero_x = legend.left + round(
                -min_score / (max_score - min_score) * (legend.width - 1)
            )
            pygame.draw.line(
                surface,
                TEXT_COLOR,
                (zero_x, legend.top - 2),
                (zero_x, legend.bottom + 1),
                1,
            )
            zero = small_font.render("0", True, MUTED_COLOR)
            surface.blit(zero, zero.get_rect(midtop=(zero_x, legend.bottom + 2)))
    return surface


class PossibleThrowsWindow:
    """A second SDL window for inspecting and selecting possible throws."""

    def __init__(self):
        self.window = Window("Possible throws", size=WINDOW_SIZE)
        self.renderer = Renderer(self.window)
        self.surface = pygame.Surface(WINDOW_SIZE)
        self.texture = Texture.from_surface(self.renderer, self.surface)
        self.scores = None
        self.mode = VALUE_MODE
        self.focused = False
        self.pointer_inside = False
        self.held_arrow_key = None
        self.next_arrow_repeat_at = None
        self.space_down = False
        self._render_key = None

    def owns_event(self, event) -> bool:
        event_window = getattr(event, "window", None)
        if event_window is None:
            event_window = getattr(event, "windowID", None)
        event_window_id = getattr(event_window, "id", event_window)
        if event.type == pygame.WINDOWENTER:
            self.pointer_inside = event_window_id == self.window.id
            return self.pointer_inside
        if event.type == pygame.WINDOWLEAVE and event_window_id == self.window.id:
            self.pointer_inside = False
            return True
        if event.type == pygame.WINDOWFOCUSGAINED:
            self.focused = event_window_id == self.window.id
            return self.focused
        if (
            event.type == pygame.WINDOWFOCUSLOST
            and event_window_id == self.window.id
        ):
            self.focused = False
            self.cancel_arrow_repeat()
            self.space_down = False
            return True
        if event_window_id is not None:
            return event_window_id == self.window.id
        # Pygame attaches its Window object to window events but omits the ID on
        # mouse events. Route mouse input by pointer entry; route keyboard input
        # by window focus.
        if event.type in (
            pygame.MOUSEMOTION,
            pygame.MOUSEBUTTONDOWN,
            pygame.MOUSEBUTTONUP,
            pygame.MOUSEWHEEL,
        ):
            return self.pointer_inside
        return self.focused

    def set_scores(self, scores):
        self.scores = scores
        self._render_key = None

    def handle_event(self, event, current_selection=None):
        if not self.owns_event(event):
            return None
        if event.type == pygame.KEYDOWN and current_selection is not None:
            return self.handle_navigation_key(
                event.key, current_selection, now=time.monotonic()
            )
        if event.type != pygame.MOUSEBUTTONDOWN or getattr(event, "button", 1) != 1:
            return None
        position = event.pos
        if pygame.Rect(246, 15, 257, 40).collidepoint(position):
            self.mode = VALUE_MODE
            self._render_key = None
            return None
        if pygame.Rect(513, 15, 208, 40).collidepoint(position):
            self.mode = IMMEDIATE_MODE
            self._render_key = None
            return None
        if self.scores is None:
            return None
        selection = select_throw_at(self.scores, position)
        if selection is not None:
            self._render_key = None
        return selection

    def handle_navigation_key(
        self,
        key: int,
        current_selection: tuple[float, float, int],
        *,
        now: float,
    ) -> tuple[float, float, int] | None:
        if key == pygame.K_SPACE:
            if self.space_down or self.scores is None:
                return None
            self.space_down = True
            angle_deg, speed, turn = current_selection
            return step_throw_on_grid(
                self.scores, angle_deg, speed, turn, pygame.K_SPACE
            )
        if key not in ARROW_KEYS or self.scores is None:
            return None
        if self.held_arrow_key == key:
            return None
        self.held_arrow_key = key
        self.next_arrow_repeat_at = now + ARROW_REPEAT_SECONDS
        angle_deg, speed, turn = current_selection
        return step_throw_on_grid(self.scores, angle_deg, speed, turn, key)

    def release_navigation_key(self, key):
        if key == pygame.K_SPACE:
            self.space_down = False
        if key == self.held_arrow_key:
            self.cancel_arrow_repeat()

    def cancel_arrow_repeat(self):
        self.held_arrow_key = None
        self.next_arrow_repeat_at = None

    def repeat_arrow_if_due(self, current_selection: tuple[float, float, int], *, now: float):
        if (
            self.held_arrow_key is None
            or self.next_arrow_repeat_at is None
            or now < self.next_arrow_repeat_at
        ):
            return None
        self.next_arrow_repeat_at = now + ARROW_REPEAT_SECONDS
        if self.scores is None:
            return None
        angle_deg, speed, turn = current_selection
        return step_throw_on_grid(
            self.scores, angle_deg, speed, turn, self.held_arrow_key
        )

    def present(self, *, angle_deg, speed, turn):
        render_key = (
            id(self.scores), self.mode, float(angle_deg), float(speed), int(turn)
        )
        if render_key != self._render_key:
            self.surface = render_possible_throw_surface(
                self.scores,
                mode=self.mode,
                angle_deg=angle_deg,
                speed=speed,
                turn=turn,
            )
            self.texture.update(self.surface)
            self._render_key = render_key
        self.renderer.clear()
        self.texture.draw(dstrect=pygame.Rect((0, 0), tuple(self.window.size)))
        self.renderer.present()

    def close(self):
        self.window.destroy()
