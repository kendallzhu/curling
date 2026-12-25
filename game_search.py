"""Search self-play games by cumulative value-network surprise and save replays."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

import curling_nn
import physics
import scoring
import sequential_training as seq
import state
from bot import DEFAULT_THROW_PERTURBATIONS, ThrowsGridSearcher, perturb_throws
from self_play_policy import (
    DEFAULT_ROBUST_TOP_FRACTION,
    greedy_throw_policy,
    model_throw_policy,
    safe_greedy_throw_policy,
)


def _score_log_probabilities(model, normalizer, current: state.SheetStates) -> np.ndarray:
    # Self-play training pads SheetStates before feature construction. Match
    # that path here; building features first gives absent tail stones a
    # different distance value and can divide it by a near-zero checkpoint SD.
    padded = curling_nn.pad_sheet_states(current, model.num_stones)
    features = seq.raw_padded_sheet_state_features(padded, model.num_stones)
    logits = model.run(normalizer.normalize(features)[:, :, None])
    # Keep log probabilities as well as exp(log p); unlikely classes can
    # underflow to zero in float64 even though their log probability is finite.
    log_normalizer = np.logaddexp.reduce(logits, axis=1)
    return (logits - log_normalizer[:, None, :]).reshape(-1)


def _policy_for_player(player, checkpoint, searcher, *, rng, max_stones):
    if player == "s-greedy":
        return safe_greedy_throw_policy(
            searcher,
            max_stones=max_stones,
            perturbations=DEFAULT_THROW_PERTURBATIONS,
            robust_top_fraction=DEFAULT_ROBUST_TOP_FRACTION,
            rng=rng,
        )
    if player in {"model", "checkpoint"}:
        model, normalizer = checkpoint
        return model_throw_policy(
            model,
            normalizer,
            searcher,
            max_stones=max_stones,
            perturbations=DEFAULT_THROW_PERTURBATIONS,
            robust_top_fraction=DEFAULT_ROBUST_TOP_FRACTION,
            rng=rng,
        )
    raise ValueError(f"unknown player {player!r}")


def _predictor_for_player(player, model_checkpoint, opponent_checkpoint):
    if player == "model":
        return model_checkpoint
    if player == "checkpoint":
        if opponent_checkpoint is None:
            raise ValueError("--opponent-checkpoint is required for a checkpoint player")
        return opponent_checkpoint
    return None


def play_game_search(
    *,
    model_checkpoint_path: str | Path,
    odd_player: str = "model",
    even_player: str = "s-greedy",
    opponent_checkpoint_path: str | Path | None = None,
    model_team: int = 0,
    num_games: int = 100,
    top_k: int = 5,
    seed: int = 2026,
    grid_size: tuple[int, int] = (10, 10),
    output_path: str | Path = "stats/game_search_replays.npz",
) -> dict[str, Any]:
    """Play complete games and archive the highest cumulative score NLLs.

    Team identity 0/1 is assigned so that ``model_team`` plays the selected
    model parity (odd or even). Each record includes pre-throw states for all
    turns, allowing the normal demo heatmap and trajectory preview to replay
    the game one actual release at a time.
    """
    if model_team not in (0, 1):
        raise ValueError("model_team must be 0 or 1")
    if odd_player not in {"model", "s-greedy", "checkpoint"}:
        raise ValueError("odd_player must be model, s-greedy, or checkpoint")
    if even_player not in {"model", "s-greedy", "checkpoint"}:
        raise ValueError("even_player must be model, s-greedy, or checkpoint")
    if (odd_player == "model") == (even_player == "model"):
        raise ValueError("exactly one of odd_player and even_player must be model")
    if num_games < 1 or top_k < 1:
        raise ValueError("num_games and top_k must be positive")

    model_checkpoint = curling_nn.load_v_weights(model_checkpoint_path)
    opponent_checkpoint = (
        curling_nn.load_v_weights(opponent_checkpoint_path)
        if opponent_checkpoint_path is not None
        else None
    )
    model, normalizer = model_checkpoint
    max_stones = model.num_stones
    if max_stones != 10:
        raise ValueError("game search currently requires a 10-throw value checkpoint")
    if opponent_checkpoint and opponent_checkpoint[0].num_stones != max_stones:
        raise ValueError("opponent checkpoint must use the same number of stones")
    if (odd_player == "checkpoint" or even_player == "checkpoint") and not opponent_checkpoint:
        raise ValueError("--opponent-checkpoint is required for a checkpoint player")

    rng = np.random.default_rng(seed)
    searcher = ThrowsGridSearcher(*grid_size, rng=np.random.default_rng(seed + 1))
    selection_rng = np.random.default_rng(seed + 2)
    odd_policy = _policy_for_player(
        odd_player,
        _predictor_for_player(odd_player, model_checkpoint, opponent_checkpoint),
        searcher,
        rng=selection_rng,
        max_stones=max_stones,
    )
    even_policy = _policy_for_player(
        even_player,
        _predictor_for_player(even_player, model_checkpoint, opponent_checkpoint),
        searcher,
        rng=selection_rng,
        max_stones=max_stones,
    )
    # Training always uses actual-score greedy for the hammer's last stone,
    # regardless of which policy controls that team's earlier turns.
    final_throw_policy = greedy_throw_policy(
        searcher,
        perturbations=DEFAULT_THROW_PERTURBATIONS,
        robust_top_fraction=DEFAULT_ROBUST_TOP_FRACTION,
        rng=selection_rng,
    )

    games: list[dict[str, Any]] = []
    score_values = np.arange(-model.num_stones_per_side, model.num_stones_per_side + 1)
    for game_index in range(num_games):
        # Bind the chosen model team to the parity selected for the model.
        model_is_odd = odd_player == "model"
        first_team = model_team if model_is_odd else 1 - model_team
        current = state.empty_board(1)
        current.first_team[:] = first_team
        pre_x = np.zeros((max_stones, max_stones), dtype=float)
        pre_y = np.zeros_like(pre_x)
        pre_velocity_v = np.zeros_like(pre_x)
        pre_velocity_theta = np.zeros_like(pre_x)
        pre_rotation = np.zeros((max_stones, max_stones), dtype=int)
        throw_values = np.zeros((max_stones, 5), dtype=float)
        stage_log_probabilities: list[np.ndarray] = []
        model_stage_turns: list[int] = []

        for turn_index in range(max_stones):
            count = current.x.shape[1]
            pre_x[turn_index, :count] = current.x[0]
            pre_y[turn_index, :count] = current.y[0]
            pre_velocity_v[turn_index, :count] = current.velocities.v[0]
            pre_velocity_theta[turn_index, :count] = current.velocities.theta[0]
            pre_rotation[turn_index, :count] = current.rotation_directions[0]
            team = int(current.next_team_to_play()[0])
            is_model_turn = team == model_team
            if is_model_turn:
                stage_log_probabilities.append(
                    _score_log_probabilities(model, normalizer, current)
                )
                model_stage_turns.append(turn_index)
            if turn_index == max_stones - 1:
                planned = final_throw_policy(current, team)
            else:
                planned = (odd_policy if turn_index % 2 == 0 else even_policy)(
                    current, team
                )
            actual = perturb_throws(
                planned, DEFAULT_THROW_PERTURBATIONS, rng
            ).get_throw(0)
            throw_values[turn_index] = (
                actual.angle_deg,
                actual.speed,
                actual.turn,
                actual.y_val,
                actual.team,
            )
            current = physics.run_until_stopping(
                sheet_states=state.add_stones_from_throws(
                    current,
                    state.Throws(
                        angle_deg=np.asarray([actual.angle_deg]),
                        speed=np.asarray([actual.speed]),
                        turn=np.asarray([actual.turn]),
                        team=np.asarray([actual.team]),
                    ),
                ),
            )

        final_score = float(scoring.get_net_score_for_team(current, model_team)[0])
        actual_score_index = int(final_score + model.num_stones_per_side)
        actual_log_probability_by_stage = [
            float(log_probabilities[actual_score_index])
            for log_probabilities in stage_log_probabilities
        ]
        actual_probability_by_stage = [
            float(np.exp(log_probability))
            for log_probability in actual_log_probability_by_stage
        ]
        nll = float(-sum(actual_log_probability_by_stage))
        games.append({
            "game_index": game_index,
            "model_team": model_team,
            "first_team": first_team,
            "final_score": final_score,
            "nll": nll,
            "actual_score_probabilities": actual_probability_by_stage,
            "actual_score_log_probabilities": actual_log_probability_by_stage,
            "model_stage_turns": model_stage_turns,
            "score_probabilities": np.exp(np.asarray(stage_log_probabilities)),
            "score_log_probabilities": np.asarray(stage_log_probabilities),
            "score_values": score_values.copy(),
            "pre_x": pre_x,
            "pre_y": pre_y,
            "pre_velocity_v": pre_velocity_v,
            "pre_velocity_theta": pre_velocity_theta,
            "pre_rotation_directions": pre_rotation,
            "throws": throw_values,
        })

    games.sort(key=lambda game: game["nll"], reverse=True)
    selected_games = games[: min(top_k, num_games)]
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stage_stats_path = path.with_name(path.stem + "_all_game_stage_stats.csv")
    with stage_stats_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow((
            "game_index", "model_turn", "predicted_final_score",
            "predicted_probability", "predicted_log_probability", "actual_final_score",
            "probability_of_actual_final_score", "log_probability_of_actual_final_score",
            "game_nll",
        ))
        for game in games:
            for turn_index, log_distribution, log_probability in zip(
                game["model_stage_turns"],
                game["score_log_probabilities"],
                game["actual_score_log_probabilities"],
            ):
                for score_value, predicted_log_probability in zip(
                    game["score_values"], log_distribution
                ):
                    writer.writerow((
                        game["game_index"], turn_index + 1, int(score_value),
                        float(np.exp(predicted_log_probability)),
                        float(predicted_log_probability), game["final_score"],
                        float(np.exp(log_probability)), log_probability, game["nll"],
                    ))
    metadata = {
        "schema_version": 1,
        "model_checkpoint": str(model_checkpoint_path),
        "opponent_checkpoint": str(opponent_checkpoint_path) if opponent_checkpoint_path else None,
        "odd_player": odd_player,
        "even_player": even_player,
        "model_team": model_team,
        "num_games": num_games,
        "top_k": min(top_k, num_games),
        "seed": seed,
        "grid_size": list(grid_size),
        "max_stones": max_stones,
        "final_throw_policy": "greedy",
        "score_values": score_values.tolist(),
        "game_order": "descending_nll",
        "all_game_stage_stats_csv": str(stage_stats_path),
    }
    arrays: dict[str, np.ndarray] = {"metadata_json": np.asarray(json.dumps(metadata))}
    for field in (
        "final_score", "nll", "score_probabilities", "score_log_probabilities", "pre_x", "pre_y",
        "pre_velocity_v", "pre_velocity_theta", "pre_rotation_directions", "throws",
    ):
        arrays[field] = np.stack([game[field] for game in selected_games])
    arrays["first_team"] = np.asarray([game["first_team"] for game in selected_games])
    arrays["game_index"] = np.asarray([game["game_index"] for game in selected_games])
    arrays["model_stage_turns"] = np.asarray([game["model_stage_turns"] for game in selected_games])
    arrays["actual_score_probabilities"] = np.asarray(
        [game["actual_score_probabilities"] for game in selected_games]
    )
    arrays["actual_score_log_probabilities"] = np.asarray(
        [game["actual_score_log_probabilities"] for game in selected_games]
    )
    np.savez_compressed(path, **arrays)
    return {
        "path": path,
        "stage_stats_path": stage_stats_path,
        "metadata": metadata,
        "games": games,
        "selected_games": selected_games,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-checkpoint", type=Path, required=True)
    parser.add_argument("--opponent-checkpoint", type=Path)
    parser.add_argument("--odd-player", choices=("model", "s-greedy", "checkpoint"), default="model")
    parser.add_argument("--even-player", choices=("model", "s-greedy", "checkpoint"), default="s-greedy")
    parser.add_argument("--model-team", type=int, choices=(0, 1), default=0)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--grid-angles", type=int, default=10)
    parser.add_argument("--grid-speeds", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("stats/game_search_replays.npz"))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = play_game_search(
        model_checkpoint_path=args.model_checkpoint,
        opponent_checkpoint_path=args.opponent_checkpoint,
        odd_player=args.odd_player,
        even_player=args.even_player,
        model_team=args.model_team,
        num_games=args.games,
        top_k=args.top_k,
        seed=args.seed,
        grid_size=(args.grid_angles, args.grid_speeds),
        output_path=args.output,
    )
    all_nll = np.asarray([game["nll"] for game in result["games"]])
    log_probability_samples = np.concatenate(
        [game["actual_score_log_probabilities"] for game in result["games"]]
    )
    print(json.dumps({
        "archive": str(result["path"]),
        "all_game_stage_stats": str(result["stage_stats_path"]),
        "games": len(result["games"]),
        "selected": len(result["selected_games"]),
        "nll_mean": float(np.mean(all_nll)),
        "nll_median": float(np.median(all_nll)),
        "nll_std": float(np.std(all_nll)),
        "actual_score_probability_mean": float(np.mean(np.exp(log_probability_samples))),
        "actual_score_probability_median": float(np.median(np.exp(log_probability_samples))),
        "actual_score_log_probability_mean": float(np.mean(log_probability_samples)),
        "actual_score_log_probability_median": float(np.median(log_probability_samples)),
        "top_game_indices": [game["game_index"] for game in result["selected_games"]],
        "top_nll": [game["nll"] for game in result["selected_games"]],
    }, indent=2))


if __name__ == "__main__":
    main()
