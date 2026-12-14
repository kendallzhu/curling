"""Reproduce replay throws without starting the Pygame demo.

The former bottom green Throw path passed archived releases through
``bot.perturb_throw`` a second time. ``throw-button`` reproduces that behavior;
``actual-replay`` applies the archived release verbatim. Both use the demo's
0.15-second physics stepping.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

import bot
import scoring
from physics import run_to_next_collision_or_stop, run_until_stopping
from state import SheetStates, Throw, Velocities, add_new_stone


FRAME_SECONDS = 0.15


def load_game(path: Path, game_index: int) -> tuple[dict, dict]:
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata_json"]))
        if game_index < 0 or game_index >= archive["nll"].shape[0]:
            raise ValueError(
                f"game index must be in 0..{archive['nll'].shape[0] - 1}"
            )
        game = {
            name: np.array(archive[name][game_index], copy=True)
            for name in (
                "pre_x",
                "pre_y",
                "pre_velocity_v",
                "pre_velocity_theta",
                "pre_rotation_directions",
                "throws",
            )
        }
        for name in ("first_team", "game_index"):
            game[name] = int(archive[name][game_index])
        game["nll"] = float(archive["nll"][game_index])
        game["final_score"] = float(archive["final_score"][game_index])
        game["model_team"] = int(metadata["model_team"])
    return metadata, game


def recorded_pre_throw_state(game: dict, turn_index: int) -> SheetStates:
    return SheetStates(
        first_team=np.asarray([game["first_team"]], dtype=int),
        x=game["pre_x"][turn_index, :turn_index][None, :],
        y=game["pre_y"][turn_index, :turn_index][None, :],
        velocities=Velocities(
            v=game["pre_velocity_v"][turn_index, :turn_index][None, :],
            theta=game["pre_velocity_theta"][turn_index, :turn_index][None, :],
        ),
        rotation_directions=game["pre_rotation_directions"][turn_index, :turn_index][None, :],
    )


def settle_like_demo(
    sheet_states: SheetStates, *, fast: bool = False
) -> tuple[SheetStates, int]:
    if fast:
        return run_until_stopping(sheet_states=sheet_states), 0
    frames = 0
    while sheet_states.is_any_stone_moving():
        _, sheet_states = run_to_next_collision_or_stop(
            sheet_states=copy.deepcopy(sheet_states), max_frame_time=FRAME_SECONDS
        )
        frames += 1
    return sheet_states, frames


def team_score(sheet_states: SheetStates, model_team: int) -> int:
    scores = scoring.get_score(sheet_states)[0]
    return int(scores[model_team] - scores[1 - model_team])


def simulate(
    path: Path, game_index: int, *, mode: str, seed: int, fast: bool = False
) -> dict:
    metadata, game = load_game(path, game_index)
    max_stones = int(metadata["max_stones"])
    model_team = game["model_team"]
    np.random.seed(seed)
    sheet_states = recorded_pre_throw_state(game, 0)
    rows = []

    for turn_index in range(max_stones):
        if mode == "actual-replay":
            # The fixed replay path restores the saved pre-throw board and
            # applies the sampled release as-is.
            sheet_states = recorded_pre_throw_state(game, turn_index)

        angle_deg, speed, turn, _y_val, _recorded_team = game["throws"][turn_index]
        team = int(sheet_states.team_with_fewer_stones()[0])

        # Replay control values store the opposite slider angle; UIState turns
        # it back into the recorded angle when the green Throw button is used.
        slider_angle = -float(angle_deg)
        selected_throw = Throw(
            angle_deg=-slider_angle,
            speed=float(speed),
            turn=int(turn),
            team=team,
        )
        if mode == "throw-button":
            applied_throw = bot.perturb_throw(selected_throw)
        else:
            applied_throw = selected_throw

        sheet_states = add_new_stone(sheet_states, applied_throw)
        sheet_states, frames = settle_like_demo(sheet_states, fast=fast)
        rows.append(
            {
                "turn": turn_index + 1,
                "stored_angle": float(angle_deg),
                "stored_speed": float(speed),
                "angle_offset": applied_throw.angle_deg - float(angle_deg),
                "speed_offset": applied_throw.speed - float(speed),
                "settle_frames": frames,
                "score": team_score(sheet_states, model_team),
            }
        )

    return {
        "game": game["game_index"],
        "nll": game["nll"],
        "model_team": model_team,
        "recorded_score": int(game["final_score"]),
        "replay_score": team_score(sheet_states, model_team),
        "seed": seed,
        "mode": mode,
        "turns": rows,
    }


def print_result(result: dict) -> None:
    print(
        f"game={result['game']} mode={result['mode']} seed={result['seed']} "
        f"recorded={result['recorded_score']:+d} "
        f"replayed={result['replay_score']:+d} nll={result['nll']:.2f}"
    )
    print("turn stored-angle stored-speed angle-offset speed-offset frames model-score")
    for row in result["turns"]:
        print(
            f"{row['turn']:>4} {row['stored_angle']:>12.3f} "
            f"{row['stored_speed']:>12.3f} {row['angle_offset']:>12.3f} "
            f"{row['speed_offset']:>12.3f} {row['settle_frames']:>6} "
            f"{row['score']:>11d}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--game", type=int, default=0, help="Replay-list index")
    parser.add_argument(
        "--mode",
        choices=("throw-button", "actual-replay"),
        default="throw-button",
        help="Former bottom Throw path or exact archived replay path",
    )
    parser.add_argument("--seed", type=int, default=0, help="Perturbation RNG seed")
    parser.add_argument(
        "--search-seeds",
        type=int,
        default=0,
        help="Try seeds 0..N-1 and stop at a +1 replay with an unperturbed last throw",
    )
    args = parser.parse_args()

    if args.search_seeds:
        for seed in range(args.search_seeds):
            result = simulate(
                args.archive, args.game, mode="throw-button", seed=seed, fast=True
            )
            last = result["turns"][-1]
            if (
                result["replay_score"] == 1
                and last["angle_offset"] == 0
                and last["speed_offset"] == 0
            ):
                exact_result = simulate(
                    args.archive, args.game, mode="throw-button", seed=seed
                )
                exact_last = exact_result["turns"][-1]
                if (
                    exact_result["replay_score"] == 1
                    and exact_last["angle_offset"] == 0
                    and exact_last["speed_offset"] == 0
                ):
                    print_result(exact_result)
                    return
        raise SystemExit(
            f"No +1 replay with an unperturbed last throw found in {args.search_seeds} seeds"
        )

    print_result(simulate(args.archive, args.game, mode=args.mode, seed=args.seed))


if __name__ == "__main__":
    main()
