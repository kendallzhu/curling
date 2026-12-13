import numpy as np

import self_play_evaluation
import self_play_training
import sequential_training as seq
import state


def test_load_evaluation_games_preserves_recorded_release_y(tmp_path):
    throw = state.Throw(angle_deg=2.0, speed=2.2, turn=1, team=0)
    record: self_play_evaluation.EvaluationRecord = {
        "run": "old",
        "group": "test",
        "model_team": 0,
        "model_turns": (1,),
        "games": [{
            "initial_state": state.empty_board(1),
            "model_throws": [throw],
            "greedy_throws": [throw],
            "model_score": 0.0,
            "greedy_score": 0.0,
        }],
    }
    path = tmp_path / "games.npz"
    self_play_evaluation.save_evaluation_games(path, [record], parameters={})
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays["record_0_model_throws_y_val"] = np.array([[2.1]])
    np.savez_compressed(path, **arrays)

    records = self_play_evaluation.load_evaluation_games(path)
    games = records[0]["games"]
    assert isinstance(games, list)
    replay_throw = games[0]["model_throws"][0]
    assert isinstance(replay_throw, state.RecordedThrow)
    replayed = state.add_new_stone(state.empty_board(1), replay_throw)
    assert replayed.y[0, 0] == 2.1


def test_greedy_comparison_returns_consistent_metrics_for_real_rollouts(tmp_path):
    model = seq.make_model(
        seed=0,
        max_stones=10,
        num_stones_per_side=5,
        hidden_layer_size=4,
    )
    width = seq.feature_width(10)
    normalizer = seq.dataset.Normalizer(np.zeros(width), np.ones(width))
    checkpoint_path = tmp_path / "model.npz"
    seq.write_model(checkpoint_path, model, normalizer)
    states = seq.data_generation.generate_random_sheet_state_for_turn(
        turn=6, num_sims=4, rng=np.random.default_rng(10)
    )

    summaries = self_play_training.evaluate_checkpoints_against_greedy(
        checkpoint_paths={"candidate": checkpoint_path},
        num_states=4,
        seed=12,
        grid_size=(2, 2),
        states=states,
    )

    expected_metrics = {
        "model_turn_7": (
            0,
            (-1.0, -1.5, 0.5, 0.5, -0.48, 1.48, 0.5, 0.5, 0.0),
        ),
        "model_turn_9": (
            0,
            (-2.0, -1.5, -0.5, 0.5, -1.48, 0.48, 0.0, 0.5, 0.5),
        ),
        "model_turn_8": (
            1,
            (1.5, 1.0, 0.5, 0.5, -0.48, 1.48, 0.5, 0.5, 0.0),
        ),
    }
    metric_names = (
        "average_model_score",
        "average_greedy_score",
        "average_advantage",
        "advantage_standard_error",
        "advantage_ci95_low",
        "advantage_ci95_high",
        "win_rate",
        "tie_rate",
        "loss_rate",
    )
    assert {summary["group"] for summary in summaries} == set(expected_metrics)
    for summary in summaries:
        group = summary["group"]
        assert isinstance(group, str)
        expected_team, expected_values = expected_metrics[group]
        assert summary["num_states"] == 2
        assert summary["model_team"] == expected_team
        actual_values = tuple(summary[name] for name in metric_names)
        assert all(isinstance(value, (int, float)) for value in actual_values)
        np.testing.assert_allclose(
            np.asarray(actual_values, dtype=float),
            expected_values,
            rtol=0.0,
            atol=1e-12,
        )


def test_evaluation_summary_reports_paired_score_differences():
    initial_state = seq.data_generation.generate_random_sheet_state_for_turn(
        turn=0, num_sims=1, rng=np.random.default_rng(0)
    )
    record: self_play_training.EvaluationRecord = {
        "run": "candidate",
        "group": "model_turn_7",
        "model_team": 0,
        "model_turns": (7,),
        "games": [
            {
                "initial_state": initial_state,
                "model_throws": [],
                "greedy_throws": [],
                "model_score": 1.0,
                "greedy_score": 0.0,
            },
            {
                "initial_state": initial_state,
                "model_throws": [],
                "greedy_throws": [],
                "model_score": -1.0,
                "greedy_score": 0.0,
            },
        ],
    }

    summary = self_play_training.summarize_evaluation_games([record])[0]

    assert summary["average_advantage"] == 0.0
    assert summary["advantage_standard_error"] == 1.0
    assert summary["win_rate"] == 0.5
    assert summary["tie_rate"] == 0.0
    assert summary["loss_rate"] == 0.5


def test_head_to_head_plays_full_games_from_both_seats(tmp_path):
    model = seq.make_model(
        seed=0, max_stones=10, num_stones_per_side=5, hidden_layer_size=4
    )
    width = seq.feature_width(10)
    normalizer = seq.dataset.Normalizer(np.zeros(width), np.ones(width))
    checkpoint_path = tmp_path / "model.npz"
    seq.write_model(checkpoint_path, model, normalizer)

    def run():
        return self_play_evaluation.evaluate_head_to_head(
            checkpoint_paths={"candidate": checkpoint_path},
            num_games=2,
            start_turn=0,
            seed=3,
            grid_size=(2, 2),
        )

    summaries = run()

    assert [s["group"] for s in summaries] == ["model_team_0", "model_team_1", "both"]
    assert [s["num_games"] for s in summaries] == [2, 2, 4]
    assert [s["opponent"] for s in summaries] == ["greedy"] * 3
    for summary in summaries:
        total = summary["win_rate"] + summary["tie_rate"] + summary["loss_rate"]
        assert total == 1.0
        assert sum(summary["score_counts"].values()) == summary["num_games"]
    assert run() == summaries


def test_head_to_head_can_play_against_safe_greedy(tmp_path):
    model = seq.make_model(
        seed=0, max_stones=10, num_stones_per_side=5, hidden_layer_size=4
    )
    width = seq.feature_width(10)
    normalizer = seq.dataset.Normalizer(np.zeros(width), np.ones(width))
    checkpoint_path = tmp_path / "model.npz"
    seq.write_model(checkpoint_path, model, normalizer)

    summaries = self_play_evaluation.evaluate_head_to_head(
        checkpoint_paths={"candidate": checkpoint_path},
        num_games=2,
        start_turn=0,
        seed=3,
        grid_size=(2, 2),
        opponent="safe_greedy",
    )

    assert [s["num_games"] for s in summaries] == [2, 2, 4]


def test_head_to_head_baseline_plays_opponent_against_itself():
    summaries = self_play_evaluation.evaluate_head_to_head(
        checkpoint_paths={"greedy vs itself": None},
        num_games=2,
        start_turn=0,
        seed=3,
        grid_size=(2, 2),
    )

    assert [s["group"] for s in summaries] == ["model_team_0", "model_team_1", "both"]
    assert [s["num_games"] for s in summaries] == [2, 2, 4]
    assert {s["run"] for s in summaries} == {"greedy vs itself"}
