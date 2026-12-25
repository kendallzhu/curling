import json
import numpy as np

import data_generation
import sequential_training as production_sequential
from scratch import sequential_training as sequential


def _throws(n, speed=2.0):
    return sequential.state.Throws(
        angle_deg=np.zeros(n), speed=np.full(n, speed),
        turn=np.ones(n, dtype=int),
        team=np.ones(n, dtype=int),
    )


def test_seeded_experiment_setup_should_repeat_states_and_throws():
    first = sequential.make_experiment_setup("turn_based", seed=17)
    second = sequential.make_experiment_setup("turn_based", seed=17)
    first_states = first.random_sheet_states(turn=3, num_sims=4, rng=np.random.default_rng(17))
    second_states = second.random_sheet_states(turn=3, num_sims=4, rng=np.random.default_rng(17))
    np.testing.assert_array_equal(first_states.x, second_states.x)
    first_throws, _ = first.searcher.get_throws_for_num_sims(team=1, sheet_states=first_states)
    second_throws, _ = second.searcher.get_throws_for_num_sims(team=1, sheet_states=second_states)
    np.testing.assert_array_equal(first_throws.speed, second_throws.speed)
    np.testing.assert_array_equal(first_throws.y_val, second_throws.y_val)


def test_production_sequential_grid_search_uses_collision_aware_physics(monkeypatch):
    sheet_states = sequential.state.empty_board(2)
    calls = []
    run_grid = production_sequential.physics_grid.run_grid_until_stopping

    def record_grid_call(states, throws):
        calls.append((states.x.shape[0], throws.angle_deg.size))
        return run_grid(states, throws)

    monkeypatch.setattr(
        production_sequential.physics_grid,
        "run_grid_until_stopping",
        record_grid_call,
    )
    production_sequential.choose_greedy_throws(
        sheet_states,
        production_sequential.ThrowsGridSearcher(2, 2, rng=np.random.default_rng(4)),
        team=0,
    )

    assert calls == [(2, 8)]


def test_state_generator_report_should_list_available_and_removed_versions(capsys):
    sequential.show_state_generator_versions()
    output = capsys.readouterr().out
    assert "legacy_full" in output
    assert "turn_based" in output
    assert "removed" in output


def test_padded_features_should_have_fixed_width_and_one_hot_throw_flags():
    states = data_generation.random_sheet_states(team1=2, team2=1, num_sims=3)
    raw = sequential.raw_padded_sheet_state_features(states, max_stones=6)

    assert sequential.feature_width(6) == sequential.curling_nn.value_feature_width(6)
    assert raw.shape == (3, sequential.feature_width(6))
    np.testing.assert_array_equal(raw[:, 1:4], 0)
    np.testing.assert_array_equal(raw[:, 4:7], 1)
    np.testing.assert_array_equal(raw[:, 13 + 3 : 13 + 6], 0)


def test_sequential_dataset_should_round_trip(tmp_path):
    states = data_generation.random_sheet_states(team1=2, team2=1, num_sims=3)
    original = sequential.SequentialDataset(states, np.array([-1, 0, 1]), 6, 3)
    path = tmp_path / "dataset.npz"
    sequential.write_sequential_dataset(path, original)
    loaded = sequential.load_sequential_dataset(path)

    np.testing.assert_array_equal(loaded.sheet_states.x, states.x)
    np.testing.assert_array_equal(loaded.sheet_states.y, states.y)
    np.testing.assert_array_equal(loaded.final_scores, original.final_scores)
    assert loaded.max_stones == 6


def test_final_dataset_generation_should_use_soft_model_predictions():
    states = data_generation.random_sheet_states(team1=1, team2=0, num_sims=2)
    model = sequential.make_model(seed=0, max_stones=2, num_stones_per_side=1)
    normalizer = sequential.dataset.Normalizer.from_features(
        sequential.raw_padded_sheet_state_features(states, 2)
    )
    data = sequential.generate_final_dataset(
        {1: (model, normalizer)}, k=1, fractions={1: 1.0}, num_rows=2, N=1, seed=0
    )
    assert data.input_features.shape == (2, sequential.feature_width(2))
    assert data.answers.shape == (2, 3)
    np.testing.assert_allclose(data.answers.sum(axis=1), 1.0)


def test_policy_summary_should_report_paired_outcomes():
    comparison = sequential.PolicyComparison(
        initial_states=None,
        model_scores=np.array([1, 0, -1]),
        greedy_scores=np.array([0, 0, -1]),
        model_throws=None,
        greedy_throws=None,
    )
    summary = sequential.policy_summary(comparison)
    assert summary["expected_score_difference"] == 1 / 3
    assert summary["model_win_probability"] == 1 / 3
    assert summary["model_tie_probability"] == 2 / 3
    assert summary["model_loss_probability"] == 0


def test_policy_comparison_should_process_simulations_in_chunks(monkeypatch, tmp_path):
    calls = []

    def fake_compare(i, sheet_states, models, **kwargs):
        calls.append(sheet_states.x.shape[0])
        n = sheet_states.x.shape[0]
        throws = _throws(n)
        return sequential.PolicyComparison(
            initial_states=sheet_states,
            model_scores=np.ones(n),
            greedy_scores=np.zeros(n),
            model_throws=throws,
            greedy_throws=throws,
        )

    monkeypatch.setattr(sequential, "compare_policies", fake_compare)
    result = sequential.print_policy_comparison(
        1,
        artifact_dir=tmp_path,
        models={},
        random_sheet_states=lambda **kwargs: data_generation.random_sheet_states(
            team1=1, team2=0, num_sims=kwargs["num_sims"], rng=kwargs["rng"]
        ),
        greedy_comparison_searcher=object(),
        model_comparison_searcher=object(),
        max_stones=2,
        num_sims=7,
        chunk_size=3,
    )

    assert calls == [3, 3, 1]
    assert result.model_scores.size == 7
    assert (tmp_path / "policy_comparison_1.npz").exists()


def test_model_checkpoints_should_round_trip(tmp_path):
    model = sequential.make_model(seed=0, max_stones=4, num_stones_per_side=2)
    normalizer = sequential.dataset.Normalizer(
        np.zeros(sequential.feature_width(4)), np.ones(sequential.feature_width(4))
    )
    path = tmp_path / "model.npz"
    sequential.write_model(path, model, normalizer)
    with np.load(path) as saved:
        assert int(saved["value_feature_format_version"]) == (
            sequential.curling_nn.VALUE_FEATURE_FORMAT_VERSION
        )
    loaded, loaded_normalizer = sequential.load_model(path)
    for expected, actual in zip(model.linear_layers(), loaded.linear_layers()):
        np.testing.assert_array_equal(expected.weights, actual.weights)
        np.testing.assert_array_equal(expected.bias, actual.bias)
    np.testing.assert_array_equal(loaded_normalizer.feature_means, normalizer.feature_means)


def test_sequential_model_loader_should_discover_checkpoints(tmp_path):
    for i in (8, 9):
        model = sequential.make_model(seed=i, max_stones=10, num_stones_per_side=5)
        normalizer = sequential.dataset.Normalizer(
            np.zeros(sequential.feature_width(10)),
            np.ones(sequential.feature_width(10)),
        )
        sequential.write_model(tmp_path / f"m_{i}.npz", model, normalizer)

    models = sequential.load_sequential_models(tmp_path)

    assert set(models) == {8, 9}


def test_default_throw_searcher_should_combine_grid_and_random_candidates():
    states = data_generation.random_sheet_states(team1=1, team2=0, num_sims=2)
    searcher = sequential.make_default_throw_searcher(seed=0)
    throws, tiled_states = searcher.get_throws_for_num_sims(team=1, sheet_states=states)
    assert throws.angle_deg.size == 560 * states.x.shape[0]
    assert tiled_states.x.shape[0] == throws.angle_deg.size


def test_dataset_generation_should_report_diagnostic_checkpoints(tmp_path):
    checkpoints = []

    def callback(data, train_size):
        checkpoints.append((data.final_scores.size, train_size))

    sequential.generate_dataset(
        1,
        num_rows=4,
        N=1,
        seed=0,
        batch_size=2,
        shard_dir=tmp_path,
        diagnostic_callback=callback,
        diagnostic_train_sizes=(1, 2),
        diagnostic_evaluation_size=1,
    )

    assert checkpoints == [(2, 1), (3, 2)]


def test_diagnostic_jsonl_should_report_training_dataset_size(tmp_path):
    states = data_generation.random_sheet_states(team1=1, team2=0, num_sims=2)
    generated = sequential.SequentialDataset(states, np.array([-1, 1]), 2, 1)

    record = sequential.train_diagnostic_model(
        generated,
        train_size=1,
        evaluation_size=1,
        model_index=1,
        output_dir=tmp_path,
        num_bootstrap_samples=1,
    )

    assert record["training_dataset_size"] == 1
    lines = (tmp_path / "m_1_stats.jsonl").read_text().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["training_dataset_size"] == 1
