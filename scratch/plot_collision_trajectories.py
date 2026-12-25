"""Plot curling collision paths, including an ordered-pair counterexample.

Run from the repository root with::

    venv/bin/python scratch/plot_collision_trajectories.py

The default view compares two speeds where a slower throw hits pair (6, 10)
but the faster throw does not. Use ``--example three-stone-chain`` for the
speed sweep. Press Escape or close the window to quit; ``--save`` saves a view.
"""

import argparse
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

repo_root = Path.cwd().resolve()
while not (repo_root / "data_generation.py").exists():
    if repo_root.parent == repo_root:
        raise RuntimeError("Could not find the repository root (data_generation.py)")
    repo_root = repo_root.parent
sys.path.insert(0, str(repo_root))

import numpy as np
import pygame

from constants import (
    SHEET_H_M,
    STONE_INNER_RING_RADIUS_M,
    STONE_RADIUS_M,
    center_line_y,
    center_of_target_house,
    frac_pivot_time,
    house_button_radius,
    house_outer_circle_radius,
    starting_release_point,
)
from deprecated.physics_numba import run_to_next_collision_or_stop
from state import SheetStates, Velocities, release_y


ICE_COLOR = (200, 220, 255)
INK = (32, 44, 70)
HOUSE_RINGS = (
    (1.83, (60, 100, 220)),
    (1.22, (255, 255, 255)),
    (0.61, (220, 80, 80)),
    (house_button_radius, (255, 255, 255)),
)
INCOMING_TURN = -1  # Negative rotation is clockwise for a throw toward +x.
IMPACT_OFFSET_M = 0.12
RESTING_STONES = (
    (37.0, center_line_y),
    (38.3, 2.01),
    (39.25, 2.05),
)
# These near-hit speeds keep the full post-impact slide in the house-focused view.
MIN_PLOTTED_SPEED = 2.03
MAX_PLOTTED_SPEED = 2.15

# Reproducible dense board from the collision-sequence sweep (seed 20261225,
# configuration 136). All resting stones are inside the house.
PAIR_EXAMPLE_ANGLE_DEG = 1.1123496341463015
PAIR_EXAMPLE_TURN = -1
PAIR_EXAMPLE_SPEEDS = (2.325, 2.350)
PAIR_EXAMPLE = (6, 10)
PAIR_EXAMPLE_STONES = (
    (39.460983947, 1.229647377),
    (39.741181114, 1.480638027),
    (40.012896154, 1.710314785),
    (40.278613929, 1.960134722),
    (39.225798104, 1.500833236),
    (39.504262240, 1.732625830),
    (39.753370134, 1.988773795),
    (40.025352860, 2.224276728),
    (38.977305836, 1.768578897),
    (39.258119575, 2.017275400),
    (39.520582734, 2.254895914),
    (39.794887582, 2.488832459),
    (38.739724426, 2.028472934),
    (39.005204018, 2.284758163),
    (39.289503382, 2.509402809),
    (39.552871534, 2.753753785),
)


def _view_bounds():
    """Frame the house's outer edge between 50% and 90% of the sheet view."""
    view_width = (2 * house_outer_circle_radius) / 0.4
    left = center_of_target_house - house_outer_circle_radius - 0.5 * view_width
    return left, left + view_width


def _incoming_angle_for_glancing_hit():
    """Aim the clockwise-curving path to hit with the requested side offset."""
    pivot_radius = math.sqrt(STONE_RADIUS_M**2 / 2 + STONE_INNER_RING_RADIUS_M**2)
    curvature = INCOMING_TURN / pivot_radius * frac_pivot_time
    horizontal_gap = math.sqrt((2 * STONE_RADIUS_M) ** 2 - IMPACT_OFFSET_M**2)
    first_stone_x, first_stone_y = RESTING_STONES[0]
    contact_x = first_stone_x - horizontal_gap
    delta_x = contact_x - starting_release_point
    desired_y = first_stone_y + IMPACT_OFFSET_M

    def y_at_contact(angle_deg):
        theta_0 = math.radians(angle_deg)
        sin_theta = math.sin(theta_0) + curvature * delta_x
        if not -1 <= sin_theta <= 1:
            raise ValueError("The requested glancing hit is outside the curling path range")
        theta = math.asin(sin_theta)
        return release_y(angle_deg) + (math.cos(theta_0) - math.cos(theta)) / curvature

    low, high = -4.0, 4.0
    low_error = y_at_contact(low) - desired_y
    high_error = y_at_contact(high) - desired_y
    if low_error * high_error > 0:
        raise ValueError("Could not find a release angle for the requested impact offset")
    for _ in range(60):
        middle = (low + high) / 2
        middle_error = y_at_contact(middle) - desired_y
        if middle_error * low_error <= 0:
            high = middle
            high_error = middle_error
        else:
            low = middle
            low_error = middle_error
    return (low + high) / 2


def simulate_three_stone_chain(num_throws=7):
    """Simulate a clockwise-curving speed sweep through a three-stone setup."""
    if num_throws < 2:
        raise ValueError("num_throws must be at least 2")

    speeds = np.linspace(MIN_PLOTTED_SPEED, MAX_PLOTTED_SPEED, num_throws)
    angles = np.full(num_throws, _incoming_angle_for_glancing_hit())
    num_sims = len(speeds)
    num_stones = 1 + len(RESTING_STONES)
    states = SheetStates(
        first_team=np.zeros(num_sims, dtype=int),
        x=np.column_stack(
            (np.full(num_sims, starting_release_point),)
            + tuple(np.full(num_sims, x) for x, _ in RESTING_STONES)
        ),
        y=np.column_stack(
            (release_y(angles),)
            + tuple(np.full(num_sims, y) for _, y in RESTING_STONES)
        ),
        velocities=Velocities(
            v=np.column_stack((speeds, np.zeros((num_sims, num_stones - 1)))),
            theta=np.column_stack(
                (np.deg2rad(angles), np.zeros((num_sims, num_stones - 1)))
            ),
        ),
        rotation_directions=np.column_stack(
            (
                np.full(num_sims, INCOMING_TURN),
                np.zeros((num_sims, num_stones - 1)),
            )
        ),
    )

    pre_paths = [
        [(float(states.x[i, 0]), float(states.y[i, 0]))] for i in range(num_sims)
    ]
    post_paths = [[[] for _ in range(num_stones)] for _ in range(num_sims)]
    collision_points = [None] * num_sims
    collision_pairs = [[] for _ in range(num_sims)]
    collided = np.zeros(num_sims, dtype=bool)
    moving_stones = np.zeros((num_sims, num_stones), dtype=bool)
    done = np.zeros(num_sims, dtype=bool)

    for _ in range(2000):
        if np.all(done):
            break
        _, states, physics_events = run_to_next_collision_or_stop(
            sheet_states=states, max_frame_time=0.08, capture_events=True
        )
        for i in range(num_sims):
            if done[i]:
                continue
            points = [
                (float(states.x[i, j]), float(states.y[i, j]))
                for j in range(num_stones)
            ]
            if not collided[i]:
                pre_paths[i].append(points[0])
                if physics_events[i, 0] >= 0:
                    collided[i] = True
                    collision_points[i] = points[0]
            if physics_events[i, 0] >= 0:
                first, second = (int(index) for index in physics_events[i])
                collision_pairs[i].append((first, second))
                moving_stones[i, first] = True
                moving_stones[i, second] = True
            for j in np.flatnonzero(moving_stones[i]):
                post_paths[i][j].append(points[j])
            done[i] = bool(np.max(states.velocities.v[i]) == 0)
    else:
        raise RuntimeError("Simulation exceeded 2,000 physics steps")

    if not np.all(collided):
        misses = np.flatnonzero(~collided).tolist()
        raise RuntimeError(f"These speed samples did not hit the resting stone: {misses}")

    return [
        {
            "speed": float(speeds[i]),
            "angle_deg": float(angles[i]),
            "pre": pre_paths[i],
            "post_paths": post_paths[i],
            "resting_involved": int(np.sum(moving_stones[i, 1:])),
            "collision_pairs": collision_pairs[i],
            "collision": collision_points[i],
        }
        for i in range(num_sims)
    ]


def simulate_missing_pair_example():
    """Replay the two speeds where pair (6, 10) disappears at higher speed."""
    resting = np.asarray(PAIR_EXAMPLE_STONES, dtype=float)
    num_runs = len(PAIR_EXAMPLE_SPEEDS)
    num_resting = len(resting)
    num_stones = num_resting + 1
    angles = np.full(num_runs, PAIR_EXAMPLE_ANGLE_DEG)
    states = SheetStates(
        first_team=np.zeros(num_runs, dtype=int),
        x=np.column_stack(
            (np.tile(resting[:, 0], (num_runs, 1)),
             np.full(num_runs, starting_release_point))
        ),
        y=np.column_stack(
            (np.tile(resting[:, 1], (num_runs, 1)), release_y(angles))
        ),
        velocities=Velocities(
            v=np.column_stack(
                (np.zeros((num_runs, num_resting)), PAIR_EXAMPLE_SPEEDS)
            ),
            theta=np.column_stack(
                (
                    np.zeros((num_runs, num_resting)),
                    np.full(num_runs, math.radians(PAIR_EXAMPLE_ANGLE_DEG)),
                )
            ),
        ),
        rotation_directions=np.column_stack(
            (
                np.zeros((num_runs, num_resting), dtype=int),
                np.full(num_runs, PAIR_EXAMPLE_TURN, dtype=int),
            )
        ),
    )

    paths = [
        [
            [(float(states.x[run, stone]), float(states.y[run, stone]))]
            for stone in range(num_stones)
        ]
        for run in range(num_runs)
    ]
    moving = np.zeros((num_runs, num_stones), dtype=bool)
    moving[:, -1] = True
    events = [[] for _ in range(num_runs)]
    done = np.zeros(num_runs, dtype=bool)

    for _ in range(3000):
        if np.all(done):
            break
        _, states, collision_pairs = run_to_next_collision_or_stop(
            sheet_states=states, max_frame_time=0.08, capture_events=True
        )
        for run in range(num_runs):
            if done[run]:
                continue
            if collision_pairs[run, 0] >= 0:
                first, second = (int(index) for index in collision_pairs[run])
                moving[run, first] = True
                moving[run, second] = True
                events[run].append(
                    {
                        "pair": (first, second),
                        "positions": (
                            (float(states.x[run, first]), float(states.y[run, first])),
                            (float(states.x[run, second]), float(states.y[run, second])),
                        ),
                    }
                )
            for stone in np.flatnonzero(moving[run]):
                x = float(states.x[run, stone])
                y = float(states.y[run, stone])
                if x != 0.0:
                    paths[run][stone].append((x, y))
            done[run] = not bool(np.max(states.velocities.v[run]) > 0)
    else:
        raise RuntimeError("Counterexample replay exceeded 3,000 physics steps")

    results = []
    for run, speed in enumerate(PAIR_EXAMPLE_SPEEDS):
        results.append(
            {
                "speed": speed,
                "paths": paths[run],
                "events": events[run],
                "sequence": [event["pair"] for event in events[run]],
            }
        )
    if PAIR_EXAMPLE not in results[0]["sequence"]:
        raise RuntimeError("The slower counterexample replay lost its target pair")
    if PAIR_EXAMPLE in results[1]["sequence"]:
        raise RuntimeError("The faster counterexample replay unexpectedly hit the target pair")
    return {"resting_stones": resting, "throws": results}


def _speed_color(index, count):
    """Return a legible blue-to-red color for one speed sample."""
    fraction = index / max(1, count - 1)
    stops = ((30, 92, 180), (28, 150, 145), (220, 88, 65))
    scaled = fraction * (len(stops) - 1)
    lower = min(int(scaled), len(stops) - 2)
    blend = scaled - lower
    return tuple(
        round(stops[lower][channel] * (1 - blend) + stops[lower + 1][channel] * blend)
        for channel in range(3)
    )


def _dashed_path(surface, color, points, width, dash=10, gap=7):
    """Draw a polyline with pixel-length dashes."""
    if len(points) < 2:
        return
    drawing = True
    remaining = dash
    for start, end in zip(points, points[1:]):
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = float(np.hypot(dx, dy))
        if length == 0:
            continue
        travelled = 0.0
        while travelled < length:
            segment = min(remaining, length - travelled)
            if drawing:
                p0 = (
                    round(start[0] + dx * travelled / length),
                    round(start[1] + dy * travelled / length),
                )
                p1 = (
                    round(start[0] + dx * (travelled + segment) / length),
                    round(start[1] + dy * (travelled + segment) / length),
                )
                pygame.draw.line(surface, color, p0, p1, width)
            travelled += segment
            remaining -= segment
            if remaining <= 0:
                drawing = not drawing
                remaining = dash if drawing else gap


def draw_chain_plot(surface, trajectories):
    """Draw the three-stone setup and speed-colored chain-reaction paths."""
    width, height = surface.get_size()
    surface.fill(ICE_COLOR)
    framing_left, framing_right = _view_bounds()
    meters_to_pixels = max(width / (framing_right - framing_left), height / SHEET_H_M)
    visible_width = width / meters_to_pixels
    left_x = (framing_left + framing_right - visible_width) / 2
    top_y = center_line_y + height / (2 * meters_to_pixels)

    def to_px(x, y):
        return (
            round((x - left_x) * meters_to_pixels),
            round((top_y - y) * meters_to_pixels),
        )

    for radius, color in HOUSE_RINGS:
        pygame.draw.circle(
            surface,
            color,
            to_px(center_of_target_house, center_line_y),
            round(radius * meters_to_pixels),
        )
    tee_x, _ = to_px(center_of_target_house, 0)
    pygame.draw.line(surface, (60, 60, 220), (tee_x, 0), (tee_x, height), 1)

    line_width = max(2, round(meters_to_pixels * 0.012))
    stone_radius = max(2, round(STONE_RADIUS_M * meters_to_pixels))
    # With one incoming angle, all incoming tracks coincide. Draw that common
    # path once; use speed colors for every stone that moves after impact.
    pygame.draw.lines(
        surface,
        INK,
        False,
        [to_px(*point) for point in trajectories[0]["pre"]],
        line_width,
    )
    for i in reversed(range(len(trajectories))):
        shot = trajectories[i]
        color = _speed_color(i, len(trajectories))
        for path in shot["post_paths"]:
            if not path:
                continue
            pixel_path = [to_px(*point) for point in path]
            _dashed_path(surface, color, pixel_path, line_width)
            pygame.draw.circle(
                surface, color, pixel_path[-1], max(3, line_width + 2)
            )

    cx, cy = to_px(*trajectories[0]["collision"])
    pygame.draw.circle(surface, INK, (cx, cy), max(2, line_width + 1), 1)

    # Show all three original resting positions, including stones untouched by
    # the slower throws, so the speed-dependent chain is easy to follow.
    for index, resting_position in enumerate(RESTING_STONES, start=1):
        resting_px = to_px(*resting_position)
        pygame.draw.circle(surface, (255, 255, 255), resting_px, stone_radius)
        pygame.draw.circle(surface, INK, resting_px, stone_radius, max(2, line_width))
        label = pygame.font.SysFont(None, max(18, round(height * 0.023))).render(
            str(index), True, INK
        )
        surface.blit(label, (resting_px[0] - label.get_width() // 2, resting_px[1] - stone_radius - label.get_height()))

    font = pygame.font.SysFont(None, max(22, round(height * 0.034)))
    small_font = pygame.font.SysFont(None, max(18, round(height * 0.025)))
    title = font.render("Three-stone chain reaction by throw speed", True, INK)
    subtitle = small_font.render(
        "Clockwise curl    Dashed paths: stones moving after each collision", True, INK
    )
    surface.blit(title, (20, 16))
    surface.blit(subtitle, (20, 16 + title.get_height() + 2))

    legend_lines = [
        f"{shot['speed']:.2f} m/s   {shot['resting_involved']} / 3 resting stones hit"
        for shot in trajectories
    ]
    line_height = small_font.get_linesize()
    legend_width = max(small_font.size(line)[0] for line in legend_lines) + 40
    legend_height = len(legend_lines) * line_height + 20
    legend_rect = pygame.Rect(
        20, height - legend_height - 18, legend_width, legend_height
    )
    panel = pygame.Surface(legend_rect.size, pygame.SRCALPHA)
    panel.fill((255, 255, 255, 220))
    surface.blit(panel, legend_rect.topleft)
    for i, line in enumerate(legend_lines):
        y = legend_rect.y + 10 + i * line_height
        pygame.draw.line(
            surface,
            _speed_color(i, len(trajectories)),
            (legend_rect.x + 10, y + 8),
            (legend_rect.x + 28, y + 8),
            4,
        )
        surface.blit(small_font.render(line, True, INK), (legend_rect.x + 34, y))


def draw_missing_pair_plot(surface, example):
    """Compare paths and ordered event lists for the missing-pair example."""
    width, height = surface.get_size()
    panel_width = min(400, max(350, round(width * 0.29)))
    plot_width = width - panel_width
    plot = surface.subsurface((0, 0, plot_width, height))
    plot.fill(ICE_COLOR)
    slow, fast = example["throws"]
    colors = ((34, 105, 190), (220, 82, 54))

    visible_points = [
        point
        for run in example["throws"]
        for path in run["paths"]
        for point in path
        if point[0] > 35.0
    ]
    visible_points.extend(example["resting_stones"])
    min_x = min(point[0] for point in visible_points) - 0.24
    max_x = max(point[0] for point in visible_points) + 0.24
    min_y = min(point[1] for point in visible_points) - 0.24
    max_y = max(point[1] for point in visible_points) + 0.24
    meters_to_pixels = min(
        plot_width / (max_x - min_x), height / (max_y - min_y)
    )
    visible_width = plot_width / meters_to_pixels
    visible_height = height / meters_to_pixels
    left_x = (min_x + max_x - visible_width) / 2
    top_y = (min_y + max_y + visible_height) / 2

    def to_px(x, y):
        return (
            round((x - left_x) * meters_to_pixels),
            round((top_y - y) * meters_to_pixels),
        )

    for radius, color in HOUSE_RINGS:
        pygame.draw.circle(
            plot,
            color,
            to_px(center_of_target_house, center_line_y),
            round(radius * meters_to_pixels),
        )
    tee_x, _ = to_px(center_of_target_house, 0.0)
    pygame.draw.line(plot, (60, 60, 220), (tee_x, 0), (tee_x, height), 1)

    line_width = max(2, round(meters_to_pixels * 0.009))
    plot_left_world = left_x
    for run_index, run in enumerate(example["throws"]):
        color = colors[run_index]
        for stone_index, path in enumerate(run["paths"]):
            visible_path = [
                point for point in path
                if point[0] >= plot_left_world - 0.5 and point[0] != 0.0
            ]
            pixels = [to_px(*point) for point in visible_path]
            if len(pixels) >= 2:
                if run_index == 0:
                    pygame.draw.lines(plot, color, False, pixels, line_width)
                else:
                    _dashed_path(plot, color, pixels, line_width, dash=9, gap=6)
                pygame.draw.circle(
                    plot, color, pixels[-1], max(3, line_width + 1)
                )

    # Mark the lower-speed (6, 10) contact and circle those stones' starting spots.
    slow_pair_event = next(
        event for event in slow["events"] if event["pair"] == PAIR_EXAMPLE
    )
    contact_a, contact_b = slow_pair_event["positions"]
    contact_a_px, contact_b_px = to_px(*contact_a), to_px(*contact_b)
    highlight = (220, 160, 20)
    pygame.draw.circle(plot, highlight, contact_a_px, max(8, line_width + 6), 3)
    pygame.draw.circle(plot, highlight, contact_b_px, max(8, line_width + 6), 3)
    pygame.draw.line(plot, highlight, contact_a_px, contact_b_px, 2)

    stone_radius = max(3, round(STONE_RADIUS_M * meters_to_pixels))
    label_font = pygame.font.SysFont(None, max(16, round(height * 0.024)))
    for stone_index, position in enumerate(example["resting_stones"]):
        center_px = to_px(*position)
        pygame.draw.circle(plot, (255, 255, 255), center_px, stone_radius)
        pygame.draw.circle(plot, INK, center_px, stone_radius, 2)
        if stone_index in PAIR_EXAMPLE:
            pygame.draw.circle(
                plot, highlight, center_px, stone_radius + 5, max(2, line_width)
            )
        label = label_font.render(str(stone_index), True, INK)
        plot.blit(
            label,
            (center_px[0] - label.get_width() // 2,
             center_px[1] - label.get_height() // 2),
        )

    # Compact shared-path legend over the sheet.
    legend_font = pygame.font.SysFont(None, max(18, round(height * 0.025)))
    pygame.draw.line(plot, colors[0], (18, 24), (48, 24), 4)
    plot.blit(legend_font.render("2.325 m/s, solid", True, INK), (56, 15))
    _dashed_path(plot, colors[1], [(18, 48), (48, 48)], 4, dash=8, gap=5)
    plot.blit(legend_font.render("2.350 m/s, dashed", True, INK), (56, 39))

    panel_x = plot_width
    pygame.draw.rect(surface, (248, 250, 255), (panel_x, 0, panel_width, height))
    pygame.draw.line(surface, (120, 135, 160), (panel_x, 0), (panel_x, height), 2)
    title_font = pygame.font.SysFont(None, max(23, round(height * 0.034)))
    section_font = pygame.font.SysFont(None, max(18, round(height * 0.025)))
    event_font = pygame.font.SysFont(None, max(15, round(height * 0.020)))
    x_text = panel_x + 16
    y_text = 14
    surface.blit(title_font.render("Ordered collisions", True, INK), (x_text, y_text))
    y_text += title_font.get_linesize() + 2
    surface.blit(
        event_font.render("Same board, aim, and clockwise curl", True, INK),
        (x_text, y_text),
    )
    y_text += event_font.get_linesize() + 8
    surface.blit(
        event_font.render("Gold marks pair (6, 10), hit only by the slower shot.", True, (115, 82, 0)),
        (x_text, y_text),
    )
    y_text += event_font.get_linesize() + 12

    line_height = event_font.get_linesize()
    for run_index, run in enumerate(example["throws"]):
        color = colors[run_index]
        heading = f"{run['speed']:.3f} m/s  |  {len(run['sequence'])} collisions"
        surface.blit(section_font.render(heading, True, color), (x_text, y_text))
        y_text += section_font.get_linesize()
        for event_index, pair in enumerate(run["sequence"], start=1):
            if pair == PAIR_EXAMPLE:
                row = pygame.Rect(x_text - 3, y_text, panel_width - 24, line_height)
                pygame.draw.rect(surface, (255, 237, 170), row)
            text = f"{event_index:02d}   ({pair[0]}, {pair[1]})"
            surface.blit(event_font.render(text, True, INK), (x_text + 3, y_text))
            y_text += line_height
        y_text += 8
    return


def _open_window():
    info = pygame.display.Info()
    screen_width = min(1600, info.current_w or 1260)
    screen_height = min(900, info.current_h or 700)
    return pygame.display.set_mode(
        (screen_width, screen_height), pygame.RESIZABLE
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--example",
        choices=("missing-pair", "three-stone-chain"),
        default="missing-pair",
        help="collision setup to display (default: missing-pair)",
    )
    parser.add_argument(
        "--throws",
        type=int,
        default=7,
        help="speed samples for --example three-stone-chain (default: 7)",
    )
    parser.add_argument(
        "--save", type=Path, help="also save the first rendered view to this image path"
    )
    args = parser.parse_args()
    if args.throws < 2:
        parser.error("--throws must be at least 2")

    if args.throws < 2:
        parser.error("--throws must be at least 2")
    if args.example == "missing-pair":
        example = simulate_missing_pair_example()
        draw = lambda target: draw_missing_pair_plot(target, example)
    else:
        trajectories = simulate_three_stone_chain(args.throws)
        draw = lambda target: draw_chain_plot(target, trajectories)

    pygame.init()
    pygame.display.set_caption("Curling collision sequence comparison")
    screen = _open_window()
    draw(screen)
    pygame.display.flip()
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        pygame.image.save(screen, args.save)
        print(f"Saved collision trajectory plot to {args.save}")

    running = True
    clock = pygame.time.Clock()
    while running:
        for event in pygame.event.get():
            if event.type in (pygame.QUIT, pygame.WINDOWCLOSE):
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
            elif event.type == pygame.VIDEORESIZE:
                screen = pygame.display.set_mode(event.size, pygame.RESIZABLE)
                draw(screen)
                pygame.display.flip()
        clock.tick(30)

    pygame.quit()


if __name__ == "__main__":
    main()
