"""Evaluation helpers for self-play score models."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, TypedDict, cast

import numpy as np

import dataset
import physics
import scoring
import state
from bot import (
    DEFAULT_THROW_PERTURBATIONS, RobustThrowSelectionBatch, ThrowPerturbations,
    ThrowsGridSearcher, perturb_throws,
)
import sequential_training as seq
from self_play_policy import (
    DEFAULT_ROBUST_TOP_FRACTION, greedy_throw_policy, model_throw_policy,
    safe_greedy_throw_policy,
)

_EVALUATION_SEARCH_STREAMS = {
    "single_odd": 1,
    "single_even": 2,
    "parity_odd": 3,
    "parity_even": 4,
    "head_to_head_team_0": 5,
    "head_to_head_team_1": 6,
}


class EvaluationGame(TypedDict):
    initial_state: state.SheetStates
    model_throws: list[state.Throw]
    greedy_throws: list[state.Throw]
    model_score: float
    greedy_score: float


class EvaluationRecord(TypedDict):
    run: str
    group: str
    model_team: int
    model_turns: tuple[int, ...]
    games: list[EvaluationGame]


class EvaluationSummary(TypedDict):
    run: str
    group: str
    model_team: int
    num_states: int
    average_model_score: float
    average_greedy_score: float
    average_advantage: float
    advantage_standard_error: float
    advantage_ci95_low: float
    advantage_ci95_high: float
    win_rate: float
    tie_rate: float
    loss_rate: float


def _evaluation_search_seed(seed: int, stream: str) -> int:
    """Return a stable grid-search seed for a paired evaluation stream."""
    try:
        stream_id = _EVALUATION_SEARCH_STREAMS[stream]
    except KeyError as error:
        raise ValueError(f"unknown evaluation search stream: {stream}") from error
    return int(np.random.SeedSequence([seed, stream_id]).generate_state(1)[0])


def _evaluate_policy_group(
    initial_states: state.SheetStates,
    model,
    normalizer: dataset.Normalizer | None,
    *,
    model_turns: frozenset[int],
    model_team: int,
    grid_size: tuple[int, int],
    max_stones: int,
    search_seed: int = 0,
) -> np.ndarray:
    """Roll out one half of the paired evaluation from fixed initial states."""
    scores, _ = _rollout_policy_group(
        initial_states,
        model,
        normalizer,
        model_turns=model_turns,
        model_team=model_team,
        grid_size=grid_size,
        max_stones=max_stones,
        record_throws=False,
        search_seed=search_seed,
    )
    return scores


def _rollout_policy_group(
    initial_states: state.SheetStates,
    model,
    normalizer: dataset.Normalizer | None,
    *,
    model_turns: frozenset[int],
    model_team: int,
    grid_size: tuple[int, int],
    max_stones: int,
    record_throws: bool,
    perturbations: ThrowPerturbations = DEFAULT_THROW_PERTURBATIONS,
    robust_top_fraction: float | None = DEFAULT_ROBUST_TOP_FRACTION,
    perturbation_seed: int = 0,
    search_seed: int = 0,
    opponent: str = "greedy",
    recorded_states: list[state.SheetStates] | None = None,
    recorded_aims: list[np.ndarray] | None = None,
    recorded_searches: list[dict[str, Any]] | None = None,
) -> tuple[np.ndarray, list[list[state.Throw]] | None]:
    """Roll out a policy group and optionally retain each game's throws.

    Throw selection matches self-play: robust grid search, then perturbation.
    """
    # Fixed seed gives every policy the same noise draw per game and turn.
    perturbation_rng = np.random.default_rng(perturbation_seed)
    current = initial_states
    searcher = ThrowsGridSearcher(*grid_size, rng=np.random.default_rng(search_seed))
    # Seeds the random tie-break among near-best robust candidates.
    selection_rng = np.random.default_rng([search_seed, 1])
    greedy_policy = greedy_throw_policy(
        searcher, perturbations=perturbations,
        robust_top_fraction=robust_top_fraction, rng=selection_rng,
    )
    if opponent == "safe_greedy":
        greedy_policy = safe_greedy_throw_policy(
            searcher, max_stones=max_stones, perturbations=perturbations,
            robust_top_fraction=robust_top_fraction, rng=selection_rng,
        )
    elif opponent != "greedy":
        raise ValueError(f"opponent must be 'greedy' or 'safe_greedy', got {opponent!r}")
    def record_search(
        prepared: RobustThrowSelectionBatch,
        weighted_scores: np.ndarray,
        chosen: np.ndarray,
    ) -> None:
        assert recorded_searches is not None
        n = prepared.num_sims
        weighted = np.full_like(prepared.scores, np.nan, dtype=float)
        np.put_along_axis(weighted, prepared.top_candidates, weighted_scores, axis=0)
        recorded_searches.append({
            "turn": prepared.sheet_states.x.shape[1],
            "angles": prepared.candidate_throws.angle_deg.reshape(-1, n).T.copy(),
            "speeds": prepared.candidate_throws.speed.reshape(-1, n).T.copy(),
            "curl": prepared.candidate_throws.turn.reshape(-1, n).T.copy(),
            "exact": prepared.scores.T.copy(),
            "weighted": weighted.T,
            "chosen": chosen // n,
        })

    model_policy = None if model is None or normalizer is None else model_throw_policy(
        model, normalizer, searcher, max_stones=max_stones,
        perturbations=perturbations, robust_top_fraction=robust_top_fraction,
        rng=selection_rng,
        on_selection=record_search if recorded_searches is not None else None,
    )
    throw_history = [[] for _ in range(initial_states.x.shape[0])] if record_throws else None
    # The supplied state contains all stones from earlier turns. This also
    # lets parity evaluations start before turn 6 while preserving the existing
    # turn-7-through-10 single-turn comparisons.
    first_turn = initial_states.x.shape[1] + 1
    for turn in range(first_turn, max_stones + 1):
        if recorded_states is not None:
            recorded_states.append(current)
        team = int(current.next_team_to_play()[0])
        if turn in model_turns:
            assert model_policy is not None
            throws = model_policy(current, team)
        else:
            throws = greedy_policy(current, team)
        if recorded_aims is not None:
            recorded_aims.append(np.column_stack((
                throws.angle_deg, throws.speed, throws.turn, throws.y_val, throws.team,
            )))
        throws = perturb_throws(throws, perturbations, perturbation_rng)
        if throw_history is not None:
            for game_index in range(len(throw_history)):
                throw_history[game_index].append(throws.get_throw(game_index))
        current = physics.run_until_stopping(
            sheet_states=state.add_stones_from_throws(current, throws)
        )
        if recorded_searches is not None and turn in model_turns:
            assert model is not None and normalizer is not None
            features = seq.raw_padded_sheet_state_features(current, max_stones)
            output = model.run(normalizer.normalize(features)[:, :, None])
            predicted = model.expected_score(output)
            recorded_searches[-1]["release_score"] = (
                predicted if model_team == 0 else -predicted
            )
    return scoring.get_net_score_for_team(current, model_team), throw_history


def _head_to_head_group(
    start_states: state.SheetStates,
    model,
    normalizer: dataset.Normalizer | None,
    *,
    model_team: int,
    start_turn: int,
    max_stones: int,
    grid_size: tuple[int, int],
    seed: int,
    opponent: str,
    record_throws: bool,
    recorded_states: list[state.SheetStates] | None = None,
    recorded_aims: list[np.ndarray] | None = None,
    recorded_searches: list[dict[str, Any]] | None = None,
) -> tuple[np.ndarray, list[list[state.Throw]] | None]:
    return _rollout_policy_group(
        start_states, model, normalizer,
        model_turns=frozenset(
            turn for turn in range(start_turn + 1, max_stones)
            if model is not None and turn % 2 == 1 - model_team
        ),
        model_team=model_team, grid_size=grid_size, max_stones=max_stones,
        record_throws=record_throws, opponent=opponent,
        search_seed=_evaluation_search_seed(seed, f"head_to_head_team_{model_team}"),
        recorded_states=recorded_states,
        recorded_aims=recorded_aims,
        recorded_searches=recorded_searches,
    )


def evaluate_checkpoints_against_greedy_with_games(
    *,
    checkpoint_paths: dict[str, str | Path],
    num_states: int = 200,
    seed: int = 2026,
    grid_size: tuple[int, int] = (10, 10),
    max_stones: int = 10,
    states: state.SheetStates | None = None,
    parity_states: state.SheetStates | None = None,
) -> list[EvaluationRecord]:
    """Return paired game states, throws, and scores for interactive replay.

    Existing single-turn groups use states through turn 6, and the added
    parity groups use states through turn 5 so they can include turns 6 and 7.
    The same greedy policy controls turn 10 and all turns outside each
    ``model_turns`` set. Each result contains ``num_states // 2`` games.
    """
    if not checkpoint_paths:
        raise ValueError("checkpoint_paths must not be empty")
    if num_states < 2 or num_states % 2:
        raise ValueError("num_states must be a positive even number")
    if states is None:
        states = seq.data_generation.generate_random_sheet_state_for_turn(
            turn=6, num_sims=num_states, rng=np.random.default_rng(seed)
        )
    if states.x.shape[0] != num_states:
        raise ValueError("states must contain num_states rows")
    if parity_states is None:
        parity_states = seq.data_generation.generate_random_sheet_state_for_turn(
            turn=5, num_sims=num_states, rng=np.random.default_rng(seed + 1)
        )
    if parity_states.x.shape[0] != num_states:
        raise ValueError("parity_states must contain num_states rows")
    if parity_states.x.shape[1] != 5:
        raise ValueError("parity_states must represent boards through turn 5")

    midpoint = num_states // 2
    first_half = state.take_sheet_states(states, np.arange(midpoint))
    second_half = state.take_sheet_states(states, np.arange(midpoint, num_states))
    parity_midpoint = num_states // 2
    parity_first_half = state.take_sheet_states(
        parity_states, np.arange(parity_midpoint)
    )
    parity_second_half = state.take_sheet_states(
        parity_states, np.arange(parity_midpoint, num_states)
    )
    groups = (
        ("model_turn_7", frozenset((7,)), 0, first_half, "single_odd"),
        ("model_turn_9", frozenset((9,)), 0, first_half, "single_odd"),
        ("model_turn_8", frozenset((8,)), 1, second_half, "single_even"),
        (
            "model_turns_7_9",
            frozenset((7, 9)),
            0,
            parity_first_half,
            "parity_odd",
        ),
        (
            "model_turns_6_8",
            frozenset((6, 8)),
            1,
            parity_second_half,
            "parity_even",
        ),
    )

    greedy_results: dict[str, tuple[np.ndarray, list[list[state.Throw]]]] = {}
    for baseline_name, model_team, group_states in (
        ("single_odd", 0, first_half),
        ("single_even", 1, second_half),
        ("parity_odd", 0, parity_first_half),
        ("parity_even", 1, parity_second_half),
    ):
        scores, throws = _rollout_policy_group(
            group_states,
            model=None,
            normalizer=None,
            model_turns=frozenset(),
            model_team=model_team,
            grid_size=grid_size,
            max_stones=max_stones,
            record_throws=True,
            search_seed=_evaluation_search_seed(seed, baseline_name),
        )
        if throws is None:
            raise RuntimeError("throw history missing from recorded greedy rollout")
        greedy_results[baseline_name] = (scores, throws)

    records: list[EvaluationRecord] = []
    for run_name, checkpoint_path in checkpoint_paths.items():
        model, normalizer = seq.load_model(checkpoint_path)
        for group_name, model_turns, model_team, group_states, baseline_name in groups:
            model_scores, model_throws = _rollout_policy_group(
                group_states,
                model,
                normalizer,
                model_turns=model_turns,
                model_team=model_team,
                grid_size=grid_size,
                max_stones=max_stones,
                record_throws=True,
                search_seed=_evaluation_search_seed(seed, baseline_name),
            )
            greedy_scores, greedy_throws = greedy_results[baseline_name]
            if model_throws is None:
                raise RuntimeError("throw history missing from recorded model rollout")
            records.append({
                "run": run_name,
                "group": group_name,
                "model_team": model_team,
                "model_turns": tuple(sorted(model_turns)),
                "games": [
                    EvaluationGame(
                        initial_state=state.take_sheet_states(
                            group_states, np.array([game_index])
                        ),
                        model_throws=model_throws[game_index],
                        greedy_throws=greedy_throws[game_index],
                        model_score=float(model_scores[game_index]),
                        greedy_score=float(greedy_scores[game_index]),
                    )
                    for game_index in range(len(model_scores))
                ],
            })
    return records


def summarize_evaluation_games(
    records: list[EvaluationRecord],
) -> list[EvaluationSummary]:
    """Summarize the per-game records returned by the paired replay evaluation."""
    summaries: list[EvaluationSummary] = []
    for record in records:
        games = record["games"]
        model_scores = np.asarray([game["model_score"] for game in games], dtype=float)
        greedy_scores = np.asarray([game["greedy_score"] for game in games], dtype=float)
        differences = model_scores - greedy_scores
        standard_error = float(np.std(differences, ddof=1) / np.sqrt(differences.size))
        average_advantage = float(np.mean(differences))
        summaries.append({
            "run": record["run"],
            "group": record["group"],
            "model_team": record["model_team"],
            "num_states": int(differences.size),
            "average_model_score": float(np.mean(model_scores)),
            "average_greedy_score": float(np.mean(greedy_scores)),
            "average_advantage": average_advantage,
            "advantage_standard_error": standard_error,
            "advantage_ci95_low": average_advantage - 1.96 * standard_error,
            "advantage_ci95_high": average_advantage + 1.96 * standard_error,
            "win_rate": float(np.mean(differences > 0)),
            "tie_rate": float(np.mean(differences == 0)),
            "loss_rate": float(np.mean(differences < 0)),
        })
    return summaries


def save_evaluation_games(
    path: str | Path,
    records: list[EvaluationRecord],
    *,
    parameters: dict[str, object],
) -> None:
    """Save replay records as a compressed, pickle-free NPZ archive."""
    archive: dict[str, np.ndarray] = {}
    record_metadata = []
    for record_index, record in enumerate(records):
        games = record["games"]
        prefix = f"record_{record_index}_"
        record_metadata.append({
            "run": record["run"],
            "group": record["group"],
            "model_team": record["model_team"],
            "model_turns": list(record["model_turns"]),
            "prefix": prefix,
            "num_games": len(games),
        })

        initial_states = [game["initial_state"] for game in games]
        archive[prefix + "first_team"] = np.concatenate(
            [states.first_team for states in initial_states]
        )
        for key, get_array in (
            ("x", lambda states: states.x),
            ("y", lambda states: states.y),
            ("velocity_v", lambda states: states.velocities.v),
            ("velocity_theta", lambda states: states.velocities.theta),
            ("rotation_directions", lambda states: states.rotation_directions),
        ):
            archive[prefix + key] = np.concatenate(
                [get_array(states) for states in initial_states]
            )

        for score_key in ("model_score", "greedy_score"):
            archive[prefix + score_key] = np.asarray(
                [game[score_key] for game in games], dtype=float
            )
        for policy_key in ("model_throws", "greedy_throws"):
            throws = [game[policy_key] for game in games]
            for field in ("angle_deg", "speed", "turn", "y_val", "team"):
                archive[prefix + policy_key + "_" + field] = np.asarray(
                    [[getattr(throw, field) for throw in game_throws] for game_throws in throws]
                )

    metadata = {
        "schema_version": 1,
        "parameters": parameters,
        "records": record_metadata,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    savez_compressed = cast(Any, np.savez_compressed)
    savez_compressed(path, metadata_json=np.asarray(json.dumps(metadata)), **archive)


def load_evaluation_games(path: str | Path) -> list[dict[str, object]]:
    """Load replay records saved by :func:`save_evaluation_games`."""
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata_json"].item()))
        if metadata.get("schema_version") != 1:
            raise ValueError(f"Unsupported self-play evaluation archive: {path}")
        records = []
        for record_meta in metadata["records"]:
            prefix = record_meta["prefix"]
            count = record_meta["num_games"]
            arrays = {
                key: np.array(data[prefix + key], copy=True)
                for key in (
                    "first_team", "x", "y", "velocity_v", "velocity_theta",
                    "rotation_directions", "model_score", "greedy_score",
                )
            }

            throw_fields = {
                policy_key: {
                    name: np.array(data[prefix + policy_key + "_" + name], copy=True)
                    for name in ("angle_deg", "speed", "turn", "y_val", "team")
                }
                for policy_key in ("model_throws", "greedy_throws")
            }

            def load_throws(policy_key: str, game_index: int) -> list[state.RecordedThrow]:
                fields = throw_fields[policy_key]
                return [
                    state.RecordedThrow(
                        angle_deg=float(fields["angle_deg"][game_index, throw_index]),
                        speed=float(fields["speed"][game_index, throw_index]),
                        turn=int(fields["turn"][game_index, throw_index]),
                        y_val=float(fields["y_val"][game_index, throw_index]),
                        team=int(fields["team"][game_index, throw_index]),
                    )
                    for throw_index in range(fields["turn"].shape[1])
                ]

            games = []
            for game_index in range(count):
                games.append({
                    "initial_state": state.SheetStates(
                        first_team=arrays["first_team"][game_index : game_index + 1],
                        x=arrays["x"][game_index : game_index + 1],
                        y=arrays["y"][game_index : game_index + 1],
                        velocities=state.Velocities(
                            v=arrays["velocity_v"][game_index : game_index + 1],
                            theta=arrays["velocity_theta"][game_index : game_index + 1],
                        ),
                        rotation_directions=arrays["rotation_directions"][game_index : game_index + 1],
                    ),
                    "model_throws": load_throws("model_throws", game_index),
                    "greedy_throws": load_throws("greedy_throws", game_index),
                    "model_score": float(arrays["model_score"][game_index]),
                    "greedy_score": float(arrays["greedy_score"][game_index]),
                })
            records.append({
                "run": record_meta["run"],
                "group": record_meta["group"],
                "model_team": record_meta["model_team"],
                "model_turns": tuple(record_meta["model_turns"]),
                "games": games,
            })
    return records


def evaluate_checkpoints_against_greedy(
    *,
    checkpoint_paths: dict[str, str | Path],
    num_states: int = 200,
    seed: int = 2026,
    grid_size: tuple[int, int] = (10, 10),
    max_stones: int = 10,
    states: state.SheetStates | None = None,
) -> list[dict[str, float | int | str]]:
    """Compare checkpoints with all-greedy play on paired fixed states.

    The first half tests the model on turn 7 and on turn 9 in separate runs,
    with team 0 as the model team. The second half tests it on turn 8, with
    team 1 as the model team. Greedy controls every other turn in each model
    rollout. Each result is compared with all-greedy play on the same states.
    """
    if not checkpoint_paths:
        raise ValueError("checkpoint_paths must not be empty")
    if num_states < 2 or num_states % 2:
        raise ValueError("num_states must be a positive even number")
    if states is None:
        states = seq.data_generation.generate_random_sheet_state_for_turn(
            turn=6, num_sims=num_states, rng=np.random.default_rng(seed)
        )
    if states.x.shape[0] != num_states:
        raise ValueError("states must contain num_states rows")

    midpoint = num_states // 2
    first_half = state.take_sheet_states(states, np.arange(midpoint))
    second_half = state.take_sheet_states(states, np.arange(midpoint, num_states))
    greedy_scores = {
        0: _evaluate_policy_group(
            first_half,
            model=None,
            normalizer=None,
            model_turns=frozenset(),
            model_team=0,
            grid_size=grid_size,
            max_stones=max_stones,
            search_seed=_evaluation_search_seed(seed, "single_odd"),
        ),
        1: _evaluate_policy_group(
            second_half,
            model=None,
            normalizer=None,
            model_turns=frozenset(),
            model_team=1,
            grid_size=grid_size,
            max_stones=max_stones,
            search_seed=_evaluation_search_seed(seed, "single_even"),
        ),
    }
    groups = (
        ("model_turn_7", frozenset((7,)), 0, first_half),
        ("model_turn_9", frozenset((9,)), 0, first_half),
        ("model_turn_8", frozenset((8,)), 1, second_half),
    )

    records = []
    for run_name, checkpoint_path in checkpoint_paths.items():
        model, normalizer = seq.load_model(checkpoint_path)
        for group, model_turns, model_team, group_states in groups:
            baseline_stream = "single_odd" if model_team == 0 else "single_even"
            model_scores = _evaluate_policy_group(
                group_states,
                model,
                normalizer,
                model_turns=model_turns,
                model_team=model_team,
                grid_size=grid_size,
                max_stones=max_stones,
                search_seed=_evaluation_search_seed(seed, baseline_stream),
            )
            baseline = greedy_scores[model_team]
            differences = model_scores - baseline
            standard_error = float(
                np.std(differences, ddof=1) / np.sqrt(differences.size)
            )
            average_advantage = float(np.mean(differences))
            records.append({
                "run": run_name,
                "group": group,
                "model_team": model_team,
                "num_states": int(differences.size),
                "average_model_score": float(np.mean(model_scores)),
                "average_greedy_score": float(np.mean(baseline)),
                "average_advantage": average_advantage,
                "advantage_standard_error": standard_error,
                "advantage_ci95_low": average_advantage - 1.96 * standard_error,
                "advantage_ci95_high": average_advantage + 1.96 * standard_error,
                "win_rate": float(np.mean(differences > 0)),
                "tie_rate": float(np.mean(differences == 0)),
                "loss_rate": float(np.mean(differences < 0)),
            })
    return records


class HeadToHeadSummary(TypedDict):
    run: str
    opponent: str
    group: str
    num_games: int
    average_score: float
    standard_error: float
    ci95_low: float
    ci95_high: float
    win_rate: float
    tie_rate: float
    loss_rate: float
    score_counts: dict[int, int]


def _summarize_scores(
    run: str, opponent: str, group: str, scores: np.ndarray, samples: np.ndarray
) -> HeadToHeadSummary:
    standard_error = float(np.std(samples, ddof=1) / np.sqrt(samples.size))
    average_score = float(np.mean(scores))
    score_values, score_frequencies = np.unique(scores, return_counts=True)
    return {
        "run": run,
        "opponent": opponent,
        "group": group,
        "num_games": int(scores.size),
        "average_score": average_score,
        "standard_error": standard_error,
        "ci95_low": average_score - 1.96 * standard_error,
        "ci95_high": average_score + 1.96 * standard_error,
        "win_rate": float(np.mean(scores > 0)),
        "tie_rate": float(np.mean(scores == 0)),
        "loss_rate": float(np.mean(scores < 0)),
        "score_counts": {
            int(value): int(count)
            for value, count in zip(score_values, score_frequencies)
        },
    }


def evaluate_self_play(
    *,
    checkpoint_path: str | Path,
    num_games: int = 100,
    start_turn: int = 0,
    seed: int = 2026,
    grid_size: tuple[int, int] = (10, 10),
    max_stones: int = 10,
) -> list[HeadToHeadSummary]:
    """Evaluate one model in both seats; the final throw is greedy."""
    if num_games < 2:
        raise ValueError("num_games must be at least 2")
    if not 0 <= start_turn < max_stones:
        raise ValueError(f"start_turn must be in [0, {max_stones - 1}]")
    start_states = seq.data_generation.generate_random_sheet_state_for_turn(
        turn=start_turn, num_sims=num_games, rng=np.random.default_rng(seed)
    )
    model, normalizer = seq.load_model(checkpoint_path)
    team0_scores, _ = _rollout_policy_group(
        start_states, model, normalizer,
        model_turns=frozenset(range(start_turn + 1, max_stones)),
        model_team=0, grid_size=grid_size, max_stones=max_stones,
        record_throws=False,
        search_seed=_evaluation_search_seed(seed, "head_to_head_team_0"),
    )
    run = Path(checkpoint_path).stem
    return [
        _summarize_scores(run, "self", group, scores, scores)
        for group, scores in (
            ("model_team_0", team0_scores),
            ("model_team_1", -team0_scores),
        )
    ]


def evaluate_head_to_head(
    *,
    checkpoint_paths: dict[str, str | Path | None],
    num_games: int = 100,
    start_turn: int = 0,
    seed: int = 2026,
    grid_size: tuple[int, int] = (10, 10),
    max_stones: int = 10,
    opponent: str = "greedy",
) -> list[HeadToHeadSummary]:
    """Play model vs greedy on shared start boards, once from each seat.

    `opponent` is 'greedy' or 'safe_greedy' and controls every non-model turn.
    A checkpoint path of None plays `opponent` against itself, as a baseline.
    Scores are net scores from the model team's side. Groups are
    ``model_team_0``, ``model_team_1``, and ``both``. Team 0 throws odd turns.
    The last throw is always greedy, as in training.
    """
    if not checkpoint_paths:
        raise ValueError("checkpoint_paths must not be empty")
    if num_games < 2:
        raise ValueError("num_games must be at least 2")
    if not 0 <= start_turn < max_stones:
        raise ValueError(f"start_turn must be in [0, {max_stones - 1}]")
    start_states = seq.data_generation.generate_random_sheet_state_for_turn(
        turn=start_turn, num_sims=num_games, rng=np.random.default_rng(seed)
    )

    summaries: list[HeadToHeadSummary] = []
    for run_name, checkpoint_path in checkpoint_paths.items():
        if checkpoint_path is None:
            model = normalizer = None
        else:
            model, normalizer = seq.load_model(checkpoint_path)
        scores_by_team = {}
        for model_team in (0, 1):
            scores_by_team[model_team], _ = _head_to_head_group(
                start_states, model, normalizer, model_team=model_team,
                start_turn=start_turn, max_stones=max_stones, grid_size=grid_size,
                seed=seed, opponent=opponent, record_throws=False,
            )
        for group, scores in (
            ("model_team_0", scores_by_team[0]),
            ("model_team_1", scores_by_team[1]),
            ("both", np.concatenate([scores_by_team[0], scores_by_team[1]])),
        ):
            # Both seats share each start board, so 'both' resamples boards, not games.
            samples = (
                (scores_by_team[0] + scores_by_team[1]) / 2 if group == "both" else scores
            )
            summaries.append(
                _summarize_scores(run_name, opponent, group, scores, samples)
            )
    return summaries


def save_head_to_head_replays(
    *,
    checkpoint_path: str | Path,
    output_path: str | Path,
    num_games: int = 50,
    model_team: int = 0,
    seed: int = 2026,
    grid_size: tuple[int, int] = (10, 10),
) -> np.ndarray:
    """Record full games against safe greedy, sorted by model score."""
    if num_games < 2:
        raise ValueError("num_games must be at least 2")
    if model_team not in (0, 1):
        raise ValueError("model_team must be 0 or 1")
    model, normalizer = seq.load_model(checkpoint_path)
    max_stones = model.num_stones
    start_states = seq.data_generation.generate_random_sheet_state_for_turn(
        turn=0, num_sims=num_games, rng=np.random.default_rng(seed)
    )
    recorded_states: list[state.SheetStates] = []
    recorded_aims: list[np.ndarray] = []
    recorded_searches: list[dict[str, Any]] = []
    scores, throws = _head_to_head_group(
        start_states, model, normalizer, model_team=model_team, start_turn=0,
        max_stones=max_stones, grid_size=grid_size, seed=seed,
        opponent="safe_greedy", record_throws=True, recorded_states=recorded_states,
        recorded_aims=recorded_aims, recorded_searches=recorded_searches,
    )
    if (
        throws is None or len(recorded_states) != max_stones
        or len(recorded_aims) != max_stones or not recorded_searches
    ):
        raise RuntimeError("head-to-head replay history is incomplete")

    order = np.argsort(scores, kind="stable")
    arrays: dict[str, np.ndarray] = {
        "first_team": start_states.first_team[order],
        "game_index": order,
        "final_score": scores[order],
        "aimed_throws": np.stack(recorded_aims, axis=1)[order],
        "throws": np.asarray([
            [[t.angle_deg, t.speed, t.turn, t.y_val, t.team] for t in throws[i]]
            for i in order
        ]),
    }
    for field, extract in (
        ("pre_x", lambda s: s.x),
        ("pre_y", lambda s: s.y),
        ("pre_velocity_v", lambda s: s.velocities.v),
        ("pre_velocity_theta", lambda s: s.velocities.theta),
        ("pre_rotation_directions", lambda s: s.rotation_directions),
    ):
        values = np.zeros(
            (num_games, max_stones, max_stones),
            dtype=extract(recorded_states[0]).dtype,
        )
        for turn, states in enumerate(recorded_states):
            values[:, turn, :turn] = extract(states)[order]
        arrays[field] = values
    num_candidates = recorded_searches[0]["exact"].shape[1]
    search_shape = (num_games, max_stones, num_candidates)
    for field in ("angles", "speeds", "curl", "exact", "weighted"):
        values = np.full(search_shape, np.nan)
        for search in recorded_searches:
            values[:, search["turn"], :] = search[field][order]
        arrays["search_" + field] = values
    chosen = np.full((num_games, max_stones), -1, dtype=int)
    release_scores = np.full((num_games, max_stones), np.nan)
    for search in recorded_searches:
        chosen[:, search["turn"]] = search["chosen"][order]
        release_scores[:, search["turn"]] = search["release_score"][order]
    arrays["search_chosen"] = chosen
    arrays["release_score"] = release_scores
    metadata = {
        "schema_version": 1,
        "model_checkpoint": str(checkpoint_path),
        "model_team": model_team,
        "num_games": num_games,
        "max_stones": max_stones,
        "seed": seed,
        "grid_size": list(grid_size),
        "opponent": "safe_greedy",
        "game_order": "ascending_model_score",
        "search_score_perspective": "model team",
        "angle_convention": "release angle; demo displays its negative",
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, metadata_json=np.asarray(json.dumps(metadata)), **arrays)
    details_path = path.with_name(path.stem + "_throw_details.csv")
    with details_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow((
            "replay_index", "game_index", "throw_number", "model_score",
            "aim_angle_deg", "aim_speed_mps", "curl",
            "release_angle_deg", "release_speed_mps",
            "angle_offset_deg", "speed_offset_mps",
            "chosen_exact", "chosen_weighted", "release_exact",
            "best_exact", "best_exact_angle_deg", "best_exact_speed_mps", "best_exact_curl",
            "best_weighted", "best_weighted_angle_deg", "best_weighted_speed_mps",
            "best_weighted_curl",
        ))
        for game_index in range(num_games):
            for turn in np.flatnonzero(chosen[game_index] >= 0):
                selected = chosen[game_index, turn]
                exact = arrays["search_exact"][game_index, turn]
                weighted = arrays["search_weighted"][game_index, turn]
                best_exact = int(np.argmax(exact))
                best_weighted = int(np.nanargmax(weighted))
                angles = arrays["search_angles"][game_index, turn]
                speeds = arrays["search_speeds"][game_index, turn]
                curl = arrays["search_curl"][game_index, turn]
                aim = arrays["aimed_throws"][game_index, turn]
                release = arrays["throws"][game_index, turn]
                writer.writerow((
                    game_index, int(order[game_index]), turn + 1, scores[order[game_index]],
                    aim[0], aim[1], int(aim[2]), release[0], release[1],
                    release[0] - aim[0], release[1] - aim[1],
                    exact[selected], weighted[selected], release_scores[game_index, turn],
                    exact[best_exact], angles[best_exact], speeds[best_exact], int(curl[best_exact]),
                    weighted[best_weighted], angles[best_weighted],
                    speeds[best_weighted], int(curl[best_weighted]),
                ))
    return scores[order]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Record head-to-head replays against safe greedy.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games", type=int, default=50)
    parser.add_argument("--model-team", type=int, choices=(0, 1), default=0)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    scores = save_head_to_head_replays(
        checkpoint_path=args.checkpoint, output_path=args.output,
        num_games=args.games, model_team=args.model_team, seed=args.seed,
    )
    details_path = args.output.with_name(args.output.stem + "_throw_details.csv")
    print(f"Saved {len(scores)} games to {args.output} and details to {details_path}")
    print(f"Model scores: {scores.tolist()}")
