"""Open a Pygame view of default curling throws across a speed/angle grid.

Run from the repository root with::

    venv/bin/python scratch/plot_throw_trajectories.py

Use ``--grid-size`` to change the number of speed and angle samples per axis.
Press Escape or close the window to quit. ``--save`` also saves the first view
to an image file.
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

import pygame
import numpy as np

from constants import (
    SHEET_H_M,
    STONE_INNER_RING_RADIUS_M,
    STONE_RADIUS_M,
    center_line_y,
    center_of_target_house,
    frac_pivot_time,
    g,
    house_button_radius,
    house_outer_circle_radius,
    max_release_angle,
    max_release_speed,
    min_release_angle,
    min_release_speed,
    mu,
    starting_release_point,
)
from physics_boundary import boundary_time
from state import release_y
from user_interface import TURN_COLOURS


ICE_COLOR = (200, 220, 255)
HOUSE_RINGS = (
    (1.83, (60, 100, 220)),
    (1.22, (255, 255, 255)),
    (0.61, (220, 80, 80)),
    (house_button_radius, (255, 255, 255)),
)


def _cell_centers(lower, upper, count):
    """Return evenly spaced sample points at the centers of equal range bins."""
    return lower + (np.arange(count) + 0.5) * ((upper - lower) / count)


def _view_bounds():
    """Frame the house's outer edge between 50% and 90% of the sheet view."""
    view_width = (2 * house_outer_circle_radius) / 0.4
    left = center_of_target_house - house_outer_circle_radius - 0.5 * view_width
    return left, left + view_width


def compute_trajectories(grid_size=3):
    """Return (direction, points) paths for the cell-centered parameter grid."""
    if grid_size < 1:
        raise ValueError("grid_size must be at least 1")

    speeds = _cell_centers(min_release_speed, max_release_speed, grid_size)
    angles = _cell_centers(min_release_angle, max_release_angle, grid_size)
    trajectories = []
    for turn in (1, -1):
        for angle in angles:
            for speed in speeds:
                points = _open_sheet_trajectory(float(angle), float(speed), turn)
                trajectories.append((turn, points))
    return speeds, angles, trajectories


def _open_sheet_trajectory(angle_deg, speed, turn):
    """Sample an unobstructed shot with the engine's motion and boundary math."""
    theta_0 = math.radians(angle_deg)
    start = (starting_release_point, float(release_y(angle_deg)))
    deceleration = mu * g
    stop_time = speed / deceleration
    exit_time = boundary_time(*start, speed, theta_0, turn)
    duration = min(stop_time, exit_time)

    curvature = (
        turn
        / math.sqrt(STONE_RADIUS_M**2 / 2 + STONE_INNER_RING_RADIUS_M**2)
        * frac_pivot_time
    )
    distance = speed * duration - deceleration * duration**2 / 2
    sample_count = min(300, max(80, math.ceil(distance * 8) + 1))
    elapsed = np.linspace(0.0, duration, sample_count)
    travelled = speed * elapsed - deceleration * elapsed**2 / 2
    theta = theta_0 + curvature * travelled
    x = start[0] + (np.sin(theta) - math.sin(theta_0)) / curvature
    y = start[1] + (math.cos(theta_0) - np.cos(theta)) / curvature
    return tuple((float(xi), float(yi)) for xi, yi in zip(x, y))


def draw_plot(surface, trajectories):
    """Draw a full-window sheet view with trajectories and their final positions."""
    width, height = surface.get_size()
    surface.fill(ICE_COLOR)
    framing_left, framing_right = _view_bounds()
    framing_width = framing_right - framing_left
    meters_to_pixels = max(width / framing_width, height / SHEET_H_M)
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
    dot_radius = max(1, round(0.02 * meters_to_pixels))
    stone_radius = STONE_RADIUS_M * meters_to_pixels
    for turn, points in trajectories:
        color = TURN_COLOURS[turn]
        pygame.draw.lines(
            surface,
            color,
            False,
            [to_px(x, y) for x, y in points],
            line_width,
        )

    for turn, points in trajectories:
        color = TURN_COLOURS[turn]
        end_x, end_y = to_px(*points[-1])
        pygame.draw.circle(
            surface,
            color,
            (end_x, end_y),
            round(stone_radius),
            width=1,
        )
        pygame.draw.circle(surface, color, (end_x, end_y), dot_radius)


def _open_maximized_window():
    info = pygame.display.Info()
    screen_width = min(1600, info.current_w or 1260)
    screen_height = min(900, info.current_h or 700)
    screen = pygame.display.set_mode((screen_width, screen_height), pygame.RESIZABLE)
    try:
        from pygame._sdl2.video import Window

        Window.from_display_module().maximize()
        screen = pygame.display.get_surface()
    except (ImportError, RuntimeError, pygame.error):
        pass
    return screen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--grid-size",
        type=int,
        default=3,
        help="number of cell-centered speed and angle samples per axis (default: 3)",
    )
    parser.add_argument(
        "--save",
        type=Path,
        help="also save the first rendered view to this image path",
    )
    args = parser.parse_args()
    if args.grid_size < 1:
        parser.error("--grid-size must be at least 1")

    pygame.init()
    pygame.display.set_caption("Curling throw trajectory grid")
    screen = _open_maximized_window()
    screen.fill(ICE_COLOR)
    pygame.display.flip()

    _, _, trajectories = compute_trajectories(args.grid_size)
    draw_plot(screen, trajectories)
    pygame.display.flip()
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        pygame.image.save(screen, args.save)
        print(f"Saved trajectory plot to {args.save}")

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
                draw_plot(screen, trajectories)
                pygame.display.flip()
        clock.tick(30)

    pygame.quit()


if __name__ == "__main__":
    main()
