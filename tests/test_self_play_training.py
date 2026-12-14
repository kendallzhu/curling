import numpy as np
import pytest
from dataclasses import replace
import json

import self_play_training as sp
import sequential_training as seq

CONFIG = sp.SelfPlayConfig(
    start_turn=8,
    max_stones=10,
    num_stones_per_side=5,
    num_states=2,
    grid_size=(2, 2),
    hidden_layer_size=4,
)
BOARDS_PER_GAME = CONFIG.max_stones - CONFIG.start_turn - 1
ROWS_PER_ITERATION = BOARDS_PER_GAME * CONFIG.num_states


def _untrained_model():
    model = seq.make_model(
        seed=0,
        max_stones=CONFIG.max_stones,
        num_stones_per_side=CONFIG.num_stones_per_side,
        hidden_layer_size=CONFIG.hidden_layer_size,
    )
    width = seq.feature_width(CONFIG.max_stones)
    return model, seq.dataset.Normalizer(np.zeros(width), np.ones(width))


def test_generate_self_play_batch_should_keep_each_model_afterstate():
    model, normalizer = _untrained_model()

    data = sp.generate_self_play_batch(
        model, normalizer, config=CONFIG, rng=np.random.default_rng(0)
    )

    assert data.sheet_states.x.shape == (ROWS_PER_ITERATION, CONFIG.max_stones)
    assert data.final_scores.shape == (ROWS_PER_ITERATION,)
    assert np.all(np.abs(data.final_scores) <= CONFIG.num_stones_per_side)
    np.testing.assert_array_equal(data.num_thrown, [9, 9])
    raw = data.training_data().raw_inputs
    np.testing.assert_array_equal(raw[:, 11:21].sum(axis=1), data.num_thrown)


def test_generate_training_batch_should_return_expected_rows_and_scores():
    config = replace(CONFIG, num_states=10, model_vs_greedy_game_fraction=0)
    model, normalizer = _untrained_model()

    data = sp.generate_training_batch(
        model, normalizer, config=config, rng=np.random.default_rng(2)
    )

    assert data.sheet_states.x.shape == (
        config.num_states * BOARDS_PER_GAME,
        config.max_stones,
    )
    assert data.final_scores.shape == (config.num_states * BOARDS_PER_GAME,)
    assert np.all(np.abs(data.final_scores) <= config.num_stones_per_side)


def test_generate_training_batch_should_batch_all_opponent_groups(monkeypatch):
    config = replace(
        CONFIG,
        num_states=10,
        model_vs_greedy_game_fraction=0.3,
        model_vs_plain_greedy_game_fraction=0.1,
    )
    model, normalizer = _untrained_model()
    group_summary = {}
    expected_rows = []
    real_make_groups = sp._make_training_rollout_groups

    def make_groups_spy(*, config, rng):
        groups = real_make_groups(config=config, rng=rng)
        group_summary["self_play"] = sum(
            group.current.x.shape[0]
            for group in groups
            if group.team0_policy == group.team1_policy == "model"
        )
        group_summary["safe_greedy"] = sum(
            group.current.x.shape[0]
            for group in groups
            if "safe_greedy" in (group.team0_policy, group.team1_policy)
        )
        group_summary["greedy"] = sum(
            group.current.x.shape[0]
            for group in groups
            if "greedy" in (group.team0_policy, group.team1_policy)
            and "safe_greedy" not in (group.team0_policy, group.team1_policy)
        )
        expected_rows.append(sum(
            group.current.x.shape[0]
            for group in groups if group.team0_policy == "model"
        ))
        return groups

    physics_batch_rows = []
    real_physics = sp.physics.run_until_stopping

    def physics_spy(*, sheet_states):
        physics_batch_rows.append(sheet_states.x.shape[0])
        return real_physics(sheet_states=sheet_states)

    monkeypatch.setattr(sp, "_make_training_rollout_groups", make_groups_spy)
    monkeypatch.setattr(sp.physics, "run_until_stopping", physics_spy)

    data = sp.generate_training_batch(
        model, normalizer, config=config, rng=np.random.default_rng(2)
    )

    assert group_summary == {"self_play": 6, "safe_greedy": 3, "greedy": 1}
    assert physics_batch_rows == [80, 80, 10, 80, 80, 10]
    assert data.final_scores.shape == (expected_rows[0],)
    np.testing.assert_array_equal(data.num_thrown, np.full(expected_rows[0], 9))
    assert data.row_selection == "model_afterstates_v1"


@pytest.mark.parametrize("opponent", ["safe_greedy", "greedy"])
def test_model_vs_greedy_keeps_only_model_afterstates_for_both_seats(opponent):
    config = replace(CONFIG, start_turn=6)
    model, normalizer = _untrained_model()

    data = sp.generate_model_vs_greedy_batch(
        model, normalizer, config=config, rng=np.random.default_rng(4),
        num_games=2, opponent=opponent,
    )

    np.testing.assert_array_equal(data.num_thrown, [7, 9, 8])
    assert data.final_scores[0] == data.final_scores[1]
    assert data.row_selection == "model_afterstates_v1"


def test_self_play_keeps_afterstates_for_both_teams():
    config = replace(CONFIG, start_turn=6)
    model, normalizer = _untrained_model()

    data = sp.generate_self_play_batch(
        model, normalizer, config=config, rng=np.random.default_rng(4)
    )

    np.testing.assert_array_equal(data.num_thrown, [7, 7, 8, 8, 9, 9])
    np.testing.assert_array_equal(data.final_scores[:2], data.final_scores[2:4])
    np.testing.assert_array_equal(data.final_scores[:2], data.final_scores[4:6])


@pytest.mark.parametrize("opponent", ["safe", "plain"])
def test_batched_greedy_games_keep_only_model_afterstates(opponent):
    config = replace(
        CONFIG, start_turn=6,
        model_vs_greedy_game_fraction=float(opponent == "safe"),
        model_vs_plain_greedy_game_fraction=float(opponent == "plain"),
    )
    model, normalizer = _untrained_model()

    data = sp.generate_training_batch(
        model, normalizer, config=config, rng=np.random.default_rng(4)
    )

    np.testing.assert_array_equal(data.num_thrown, [7, 9, 8])
    assert data.final_scores[0] == data.final_scores[1]
    assert data.row_selection == "model_afterstates_v1"


def test_model_vs_greedy_can_have_no_model_throws_for_one_seat():
    model, normalizer = _untrained_model()

    data = sp.generate_model_vs_greedy_batch(
        model, normalizer, config=CONFIG, rng=np.random.default_rng(4),
        num_games=2,
    )

    np.testing.assert_array_equal(data.num_thrown, [9])


def test_no_model_throws_raises_clear_error():
    config = replace(CONFIG, start_turn=9, model_vs_greedy_game_fraction=0)
    model, normalizer = _untrained_model()

    with pytest.raises(ValueError, match="No model throws"):
        sp.generate_training_batch(
            model, normalizer, config=config, rng=np.random.default_rng(0)
        )


def test_run_self_play_without_initial_dataset_should_train_on_new_rows_only(tmp_path):
    config = replace(CONFIG, num_iterations=2, training_iterations=1)
    model, normalizer = _untrained_model()
    model_path = tmp_path / "m_0.npz"
    seq.write_model(model_path, model, normalizer)

    results = sp.run_self_play(
        config=config,
        artifact_dir=tmp_path / "data",
        initial_model_path=model_path,
        initial_dataset_path=None,
    )

    assert results[1]["training_rows"] == ROWS_PER_ITERATION
    assert results[2]["training_rows"] >= ROWS_PER_ITERATION
    saved = seq.load_sequential_dataset(tmp_path / "data" / "X_2.npz")
    assert saved.num_thrown is not None
    np.testing.assert_array_equal(
        saved.training_data().raw_inputs[:, 11:21].sum(axis=1), saved.num_thrown
    )
    seq.load_model(tmp_path / "data" / "m_2.npz")
    resumed = sp.run_self_play(
        config=replace(config, num_iterations=3),
        artifact_dir=tmp_path / "data",
        initial_model_path=model_path,
        initial_dataset_path=None,
        resume_from=2,
    )
    assert resumed[3]["training_rows"] >= ROWS_PER_ITERATION


def test_model_vs_safe_greedy_training_and_resume(tmp_path):
    config = replace(
        CONFIG, start_turn=6, num_iterations=1, training_iterations=1,
        model_vs_greedy_game_fraction=1.0,
    )
    model, normalizer = _untrained_model()
    model_path = tmp_path / "initial.npz"
    seq.write_model(model_path, model, normalizer)
    artifact_dir = tmp_path / "data"
    weights_dir = tmp_path / "weights"

    result = sp.run_self_play(
        config=config, artifact_dir=artifact_dir, initial_model_path=model_path,
        initial_dataset_path=None, weights_dir=weights_dir,
    )
    assert result[1]["new_rows"] == 3
    saved = seq.load_sequential_dataset(artifact_dir / "X_1.npz")
    assert saved.row_selection == "model_afterstates_v1"
    metadata = json.loads((weights_dir / "run_config.json").read_text())
    assert metadata["training_data_generation"]["row_selection"] == saved.row_selection

    resumed = sp.run_self_play(
        config=replace(config, num_iterations=2), artifact_dir=artifact_dir,
        initial_model_path=model_path, initial_dataset_path=None,
        weights_dir=weights_dir, resume_from=1,
    )
    assert resumed[2]["new_rows"] == 3


def test_run_self_play_rejects_old_padded_dataset_without_turns(tmp_path):
    config = replace(CONFIG, num_iterations=1, training_iterations=1)
    model, normalizer = _untrained_model()
    model_path = tmp_path / "model.npz"
    seq.write_model(model_path, model, normalizer)
    old_data = seq.SequentialDataset(
        sp._pad_states(seq.data_generation.generate_random_sheet_state_for_turn(
            turn=8, num_sims=1, rng=np.random.default_rng(0)
        ), 10),
        np.array([0]), 10, 5,
    )
    dataset_path = tmp_path / "old.npz"
    seq.write_sequential_dataset(dataset_path, old_data)
    with pytest.raises(ValueError, match="no per-row thrown counts"):
        sp.run_self_play(
            config=config, artifact_dir=tmp_path / "data",
            initial_model_path=model_path, initial_dataset_path=dataset_path,
        )


def test_run_self_play_preserves_initial_sequential_dataset_turn(tmp_path):
    config = replace(CONFIG, num_iterations=1, training_iterations=1, halflife=1e12)
    model, normalizer = _untrained_model()
    model_path = tmp_path / "model.npz"
    seq.write_model(model_path, model, normalizer)
    initial = seq.SequentialDataset(
        seq.data_generation.generate_random_sheet_state_for_turn(
            turn=7, num_sims=1, rng=np.random.default_rng(0)
        ),
        np.array([0]), 10, 5,
        row_selection="model_afterstates_v1",
    )
    initial_path = tmp_path / "initial.npz"
    seq.write_sequential_dataset(initial_path, initial)
    sp.run_self_play(
        config=config, artifact_dir=tmp_path / "data",
        initial_model_path=model_path, initial_dataset_path=initial_path,
    )
    combined = seq.load_sequential_dataset(tmp_path / "data" / "X_1.npz")
    assert 7 in combined.thrown_counts()
    raw = combined.training_data().raw_inputs
    np.testing.assert_array_equal(raw[:, 11:21].sum(axis=1), combined.num_thrown)


def test_run_self_play_rejects_replay_without_model_afterstate_marker(tmp_path):
    config = replace(CONFIG, num_iterations=2, training_iterations=1)
    model, normalizer = _untrained_model()
    model_path = tmp_path / "model.npz"
    seq.write_model(model_path, model, normalizer)
    artifact_dir = tmp_path / "data"
    artifact_dir.mkdir()
    seq.write_model(artifact_dir / "m_1.npz", model, normalizer)
    old_data = seq.SequentialDataset(
        seq.data_generation.generate_random_sheet_state_for_turn(
            turn=8, num_sims=1, rng=np.random.default_rng(0)
        ),
        np.array([0]), 10, 5,
    )
    seq.write_sequential_dataset(artifact_dir / "X_1.npz", old_data)

    with pytest.raises(ValueError, match="does not identify model-after-throw rows"):
        sp.run_self_play(
            config=config, artifact_dir=artifact_dir,
            initial_model_path=model_path, initial_dataset_path=None, resume_from=1,
        )
