from typing import Any

import numpy as np
import pytest

import curling_nn
import data_generation
import dataset
import sequential_training
import state


def test_value_weights_should_round_trip(tmp_path):
    num_stones = 8
    num_stones_per_side = 5
    neural_network = curling_nn.ValueNetwork(
        seed=1,
        num_stones=num_stones,
        hidden_layer_size=8,
        num_stones_per_side=num_stones_per_side,
    )
    feature_dim = 1 + 6 * num_stones
    normalizer = dataset.Normalizer(
        feature_means=np.arange(feature_dim, dtype=float),
        feature_stdevs=np.linspace(0.5, 1.5, feature_dim),
    )
    path = tmp_path / "v_weights.npz"
    curling_nn.write_v_weights(path, neural_network, normalizer)
    with np.load(path) as data:
        assert int(data["value_feature_format_version"]) == (
            curling_nn.VALUE_FEATURE_FORMAT_VERSION
        )
    loaded_nn, loaded_norm = curling_nn.load_v_weights(path)

    assert loaded_nn.num_stones == num_stones
    assert loaded_nn.hidden_layer_size == 8
    assert loaded_nn.num_stones_per_side == num_stones_per_side
    for original, loaded in zip(
        neural_network.linear_layers(), loaded_nn.linear_layers()
    ):
        np.testing.assert_allclose(original.weights, loaded.weights)
        np.testing.assert_allclose(original.bias, loaded.bias)
    np.testing.assert_allclose(loaded_norm.feature_means, normalizer.feature_means)
    np.testing.assert_allclose(loaded_norm.feature_stdevs, normalizer.feature_stdevs)


def test_value_weights_should_reject_legacy_feature_width(tmp_path):
    path = tmp_path / "legacy_weights.npz"
    np.savez(
        path,
        num_stones=9,
        hidden_layer_size=8,
        num_stones_per_side=5,
        w0=np.zeros((8, 46)),
    )

    with pytest.raises(ValueError, match="incompatible value checkpoint"):
        curling_nn.load_v_weights(path)


@pytest.mark.parametrize("version", [None, 1, 3])
def test_value_weights_should_reject_incompatible_feature_versions(tmp_path, version):
    neural_network = curling_nn.ValueNetwork(seed=0, num_stones=2)
    normalizer = dataset.Normalizer(
        feature_means=np.zeros(curling_nn.value_feature_width(2)),
        feature_stdevs=np.ones(curling_nn.value_feature_width(2)),
    )
    path = tmp_path / "v_weights.npz"
    curling_nn.write_v_weights(path, neural_network, normalizer)
    with np.load(path) as data:
        arrays: dict[str, Any] = {
            name: np.array(data[name], copy=True) for name in data.files
        }

    if version is None:
        arrays.pop("value_feature_format_version")
    else:
        arrays["value_feature_format_version"] = np.asarray(version)
    np.savez(path, **arrays)
    for load in (curling_nn.load_v_weights, sequential_training.load_model):
        with pytest.raises(ValueError, match="feature format version"):
            load(path)


def test_value_network_should_accept_padded_features():
    sheet_states = data_generation.random_sheet_states(team1=5, team2=4, num_sims=3)
    raw = curling_nn.ValueInputFeatures.raw_of_sheet_states(sheet_states, 10)
    normalizer = dataset.Normalizer.from_features(raw)
    features = curling_nn.ValueInputFeatures.create_of_sheet_states(
        sheet_states, normalizer, 10
    )
    np.testing.assert_allclose(features, normalizer.normalize(raw))

    neural_network = curling_nn.ValueNetwork(
        seed=0,
        num_stones=10,
        hidden_layer_size=8,
    )
    assert neural_network.num_stones_per_side == 5
    assert features.shape == (3, 61)
    assert neural_network.linear_layers()[0].weights.shape[1] == 61
    nn_output = neural_network.run(features[:, :, None])
    assert nn_output.shape[0] == 3
    assert nn_output.shape[1] == 11
    expected = neural_network.expected_score(nn_output)
    assert expected.shape == (3,)


def test_padded_value_features_should_support_variable_board_turns():
    boards = [
        data_generation.generate_random_sheet_state_for_turn(
            turn=turn, num_sims=1, rng=np.random.default_rng(turn)
        )
        for turn in (7, 8, 9)
    ]
    features = [curling_nn.raw_padded_sheet_state_features(board, 10) for board in boards]

    assert [feature.shape for feature in features] == [(1, 61)] * 3
    np.testing.assert_array_equal(features[0][0, 1:4], [0, 0, 0])
    np.testing.assert_array_equal(features[0][0, 11:18], np.ones(7))
    np.testing.assert_array_equal(features[0][0, 18:21], np.zeros(3))


def test_padded_boards_use_per_row_throw_counts_even_for_knocked_out_stones():
    board = state.SheetStates(
        first_team=np.zeros(2, dtype=int),
        x=np.array([[38., 0., 0., 0.], [38., 0., 0., 0.]]),
        y=np.array([[2.5, 0., 0., 0.], [2.5, 0., 0., 0.]]),
        velocities=state.Velocities(np.zeros((2, 4)), np.zeros((2, 4))),
        rotation_directions=np.zeros((2, 4), dtype=int),
    )
    raw = curling_nn.raw_padded_sheet_state_features(board, 4, np.array([2, 1]))
    np.testing.assert_array_equal(raw[:, 5:9], [[1, 1, 0, 0], [1, 0, 0, 0]])
    np.testing.assert_array_equal(raw[:, 1:5], [[0, 0, 1, 1], [0, 1, 1, 1]])
    assert raw[0, 18] > 0
    assert raw[1, 18] == 0
    np.testing.assert_array_equal(raw[:, 21:25], [[1, 0, 0, 0], [1, 0, 0, 0]])


def test_score_match_dataset_should_encode_one_hot_answers_over_possible_scores():
    sheet_states = data_generation.random_sheet_states(
        team1=1, team2=0, num_sims=2, rng=np.random.default_rng(0)
    )

    data = curling_nn.ValueInputFeatures.create_score_match_dataset_from_sheet_states(
        sheet_states,
        final_scores=np.array([-1, 1]),
        num_stones_per_side=1,
        max_stones=2,
    )

    np.testing.assert_array_equal(data.answers, [[1, 0, 0], [0, 0, 1]])


def test_parameter_report_should_print_layer_shapes_and_total_count(capsys):
    neural_network = curling_nn.ValueNetwork(
        seed=0,
        num_stones=8,
        hidden_layer_size=8,
        num_stones_per_side=5,
    )

    parameter_count = curling_nn.print_trainable_parameter_info(neural_network)

    assert parameter_count == 643
    output = capsys.readouterr().out
    assert "linear layer 0: weights (8, 49), bias (8, 1)" in output
    assert "linear layer 3: weights (11, 8), bias (11, 1)" in output
    assert "total trainable parameters: 643" in output
