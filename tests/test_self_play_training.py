import numpy as np
from dataclasses import replace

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
BOARDS_PER_GAME = CONFIG.max_stones - CONFIG.start_turn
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


def test_generate_self_play_batch_should_create_one_row_per_pre_final_throw_board():
    model, normalizer = _untrained_model()

    data = sp.generate_self_play_batch(
        model, normalizer, config=CONFIG, rng=np.random.default_rng(0)
    )

    assert data.sheet_states.x.shape == (ROWS_PER_ITERATION, CONFIG.max_stones)
    assert data.final_scores.shape == (ROWS_PER_ITERATION,)
    assert np.all(np.abs(data.final_scores) <= CONFIG.num_stones_per_side)


def test_generate_training_batch_should_return_expected_rows_and_scores():
    config = replace(CONFIG, num_states=10)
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
    # Eight exact candidates per state, one selected for eight perturbations,
    # then one chosen-throw rollout; all groups share each simulation stage.
    assert physics_batch_rows == [80, 80, 10, 80, 80, 10]
    assert data.final_scores.shape == (config.num_states * BOARDS_PER_GAME,)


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
