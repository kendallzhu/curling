"""Render representative demo states to PNGs without opening a window.

Run with ``venv/bin/python scratch/capture_demo_screenshots.py``. Pass
``--output-dir`` to choose where the screenshots are saved.
"""

import argparse
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pygame

import curling_nn
from constants import ui_sim_index
from possible_throws import (
    IMMEDIATE_MODE,
    VALUE_MODE,
    compute_possible_throw_scores,
    render_possible_throw_surface,
)
from scoring import get_score
from state import Throw, empty_board
from throw_projection import run_throw_projection
from user_interface import PANEL_H, UIState, render_sheet, render_ui
from presets import guard_sheet_states


def _guard_sheet_along_throw(throw):
    path = run_throw_projection(empty_board(1), throw).paths[-1].line_points
    guard_sheet = guard_sheet_states()
    guard_sheet.y[0, :] = [
        min(path, key=lambda point: abs(point[0] - x))[1] for x in guard_sheet.x[0]
    ]
    return guard_sheet


def _cases():
    collision_throw = Throw(angle_deg=0.0, speed=2.13, turn=1, team=0)
    return (
        (
            "open_sheet",
            empty_board(1),
            Throw(angle_deg=0.0, speed=2.13, turn=1, team=0),
        ),
        (
            "house_collision",
            _guard_sheet_along_throw(collision_throw),
            collision_throw,
        ),
        (
            "angled_curl",
            guard_sheet_states(),
            Throw(angle_deg=-1.5, speed=2.2, turn=1, team=0),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "curling-demo-screenshots",
        help="directory to save the PNG screenshots",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    pygame.init()
    size = (1800, 1800 // 2 + PANEL_H)
    for name, sheet_states, throw in _cases():
        team = int(sheet_states.team_with_fewer_stones()[ui_sim_index])
        throw.team = team
        projection = run_throw_projection(sheet_states, throw)
        surface = pygame.Surface(size)
        render_sheet(
            surface,
            sheet_states.get_sheet(ui_sim_index),
            projection=projection,
        )
        ui_state = UIState(
            angle_val=-throw.angle_deg,
            speed_val=throw.speed,
            turn_val=throw.turn,
            throw_projection=projection,
        )
        stones_left = tuple(
            5 - int(sheet_states.num_stones(side)[ui_sim_index]) for side in (0, 1)
        )
        render_ui(
            surface,
            ui_state,
            get_score(sheet_states)[ui_sim_index],
            team,
            hammer_team=1 - int(sheet_states.first_team[ui_sim_index]),
            stones_left=stones_left,
        )
        image_path = args.output_dir / f"{name}.png"
        pygame.image.save(surface, image_path)
        print(
            f"{image_path}: {len(projection.paths)} stone paths, "
            f"{len(projection.collisions)} collision markers"
        )

    heatmap_states = guard_sheet_states()
    heatmap_team = int(
        heatmap_states.team_with_fewer_stones()[ui_sim_index]
    )
    value_network, normalizer = curling_nn.load_v_weights(
        "weights/self_play/back_to_beginning_sgreedy_v5_temp0p1/checkpoints/m_60.npz"
    )
    heatmap_scores = compute_possible_throw_scores(
        heatmap_states, heatmap_team, value_network, normalizer
    )
    for mode, filename in (
        (VALUE_MODE, "possible_throws_value_network.png"),
        (IMMEDIATE_MODE, "possible_throws_immediate_score.png"),
    ):
        image_path = args.output_dir / filename
        surface = render_possible_throw_surface(
            heatmap_scores,
            mode=mode,
            angle_deg=0.0,
            speed=2.25,
            turn=1,
        )
        pygame.image.save(surface, image_path)
        print(f"{image_path}: {mode} throw heatmaps")
    pygame.quit()


if __name__ == "__main__":
    main()
