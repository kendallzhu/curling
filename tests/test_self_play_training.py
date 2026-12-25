import numpy as np
import pytest
from dataclasses import replace
import json
from pathlib import Path

import self_play_training as sp
import self_play_notebook
import sequential_training as seq
import create_fresh_network
from bot import DEFAULT_THROW_PERTURBATIONS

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


def test_random_self_play_uses_model_independent_throws_and_greedy_final(monkeypatch):
    config = replace(
        CONFIG, start_turn=6, num_states=4, model_vs_greedy_game_fraction=0,
        epsilon=1.0,
    )
    random_teams = []
    scored_policies = []
    original_random = sp.RandomThrows.get_throws
    original_scores = sp._policy_outcome_scores

    def random_spy(self, team):
        throws = original_random(self, team)
        random_teams.append((team, len(throws.angle_deg)))
        return throws

    def score_spy(*, policy, **kwargs):
        scored_policies.append(policy)
        return original_scores(policy=policy, **kwargs)

    monkeypatch.setattr(sp.RandomThrows, "get_throws", random_spy)
    monkeypatch.setattr(sp, "_policy_outcome_scores", score_spy)
    data = sp.generate_training_batch(
        None, None, config=config, rng=np.random.default_rng(42)
    )

    assert random_teams == [(0, 4), (1, 4), (0, 4)]
    assert scored_policies == ["greedy", "greedy"]
    np.testing.assert_array_equal(data.num_thrown, [7] * 4 + [8] * 4 + [9] * 4)


def test_random_model_vs_safe_greedy_still_uses_safe_opponent(monkeypatch):
    config = replace(
        CONFIG, start_turn=6, model_vs_greedy_game_fraction=1,
        epsilon=1.0,
    )
    scored_policies = []
    original_scores = sp._policy_outcome_scores

    def score_spy(*, policy, **kwargs):
        scored_policies.append(policy)
        return original_scores(policy=policy, **kwargs)

    monkeypatch.setattr(sp, "_policy_outcome_scores", score_spy)
    data = sp.generate_training_batch(
        None, None, config=config, rng=np.random.default_rng(42)
    )

    assert "model" not in scored_policies
    assert "safe_greedy" in scored_policies
    assert scored_policies.count("greedy") == 4
    np.testing.assert_array_equal(data.num_thrown, [7, 9, 8])


def test_epsilon_mixes_independent_random_and_model_throws(monkeypatch):
    config = replace(
        CONFIG, num_states=20, model_vs_greedy_game_fraction=0, epsilon=0.5,
    )
    model, normalizer = _untrained_model()
    masks = []
    model_state_counts = []
    original_mask = sp._random_mask
    original_scores = sp._policy_outcome_scores

    def mask_spy(num_games, epsilon, rng):
        mask = original_mask(num_games, epsilon, rng)
        if epsilon:
            masks.append(mask.copy())
        return mask

    def score_spy(*, policy, candidate_states, **kwargs):
        if policy == "model":
            model_state_counts.append(candidate_states.x.shape[0])
        return original_scores(policy=policy, candidate_states=candidate_states, **kwargs)

    monkeypatch.setattr(sp, "_random_mask", mask_spy)
    monkeypatch.setattr(sp, "_policy_outcome_scores", score_spy)
    data = sp.generate_training_batch(
        model, normalizer, config=config, rng=np.random.default_rng(42)
    )

    assert len(masks) == 1
    assert 0 < masks[0].sum() < config.num_states
    assert model_state_counts == [8 * int((~masks[0]).sum())] * 2
    assert data.final_scores.size == config.num_states
    with pytest.raises(ValueError, match="epsilon"):
        replace(config, epsilon=1.1)


def test_random_self_play_run_and_resume(tmp_path, monkeypatch):
    config = replace(
        CONFIG, start_turn=6, num_iterations=1, training_iterations=1,
        model_vs_greedy_game_fraction=0, epsilon=1.0, epsilon_halflife=5,
        halflife=1, earlier_halflife_final=5, last_afterstate_halflife=10,
    )
    model, normalizer = _untrained_model()
    initial = tmp_path / "initial.npz"
    seq.write_model(initial, model, normalizer)
    data_dir = tmp_path / "data"
    weights_dir = tmp_path / "weights"
    seen_epsilons = []
    seen_halflives = []
    original_generate = sp.generate_training_batch
    original_retain = sp.retain_and_combine

    def generate(model, normalizer, *, config, rng):
        seen_epsilons.append(config.epsilon)
        return original_generate(model, normalizer, config=config, rng=rng)

    def evaluate(path):
        return self_play_notebook.evaluate_checkpoint_against_safe_greedy(
            path, config=config, games_per_seat=2
        )

    def retain(previous, new_data, *, halflife, **kwargs):
        seen_halflives.append(halflife)
        return original_retain(previous, new_data, halflife=halflife, **kwargs)

    monkeypatch.setattr(sp, "generate_training_batch", generate)
    monkeypatch.setattr(sp, "retain_and_combine", retain)
    result = sp.run_self_play(
        config=config, artifact_dir=data_dir, initial_model_path=initial,
        initial_dataset_path=None, weights_dir=weights_dir, checkpoint_evaluator=evaluate,
    )
    assert result[1]["new_rows"] == 6
    assert result[1]["epsilon"] == 1.0
    assert config.epsilon_for_iteration(6) == 0.5
    assert config.epsilon_for_iteration(50) == pytest.approx(2 ** -9.8)
    assert config.halflife_for_iteration(1) == 1
    assert config.halflife_for_iteration(6) == 3
    assert config.halflife_for_iteration(50) == pytest.approx(1 + 4 * (1 - 2 ** -9.8))
    metadata = json.loads((weights_dir / "run_config.json").read_text())
    assert metadata["config"]["epsilon"] == 1.0
    assert metadata["config"]["epsilon_halflife"] == 5
    assert metadata["config"]["earlier_halflife_final"] == 5
    assert metadata["config"]["last_afterstate_halflife"] == 10
    assert seq.load_sequential_dataset(data_dir / "X_1.npz").row_selection == "model_afterstates_v1"
    resumed = sp.run_self_play(
        config=replace(config, num_iterations=2), artifact_dir=data_dir,
        initial_model_path=initial, initial_dataset_path=None, weights_dir=weights_dir,
        resume_from=1, checkpoint_evaluator=evaluate,
    )
    assert resumed[2]["new_rows"] == 6
    assert resumed[2]["epsilon"] == pytest.approx(2 ** -0.2)
    assert resumed[2]["replay_halflife"] == pytest.approx(1 + 4 * (1 - 2 ** -0.2))
    assert seen_epsilons == pytest.approx([1.0, 2 ** -0.2])
    assert seen_halflives == pytest.approx([1 + 4 * (1 - 2 ** -0.2)])


def test_configured_notebook_training_smoke(tmp_path, monkeypatch):
    notebook_path = Path(__file__).resolve().parents[1] / "self_play_training.ipynb"
    notebook = json.loads(notebook_path.read_text())
    sources = ["".join(cell["source"]) for cell in notebook["cells"]]
    monkeypatch.setattr(create_fresh_network, "repo_root", tmp_path)
    monkeypatch.setattr(
        seq, "training_run_weights_dir",
        lambda category, run_name: tmp_path / "weights" / category / run_name,
    )
    namespace = {
        "repo_root": tmp_path,
        "self_play_notebook": self_play_notebook,
        "self_play": sp,
        "DEFAULT_THROW_PERTURBATIONS": DEFAULT_THROW_PERTURBATIONS,
        "create_fresh_network": create_fresh_network.create_fresh_network,
    }
    exec(next(source for source in sources if "# Shared experiment settings" in source), namespace)
    config = namespace["config"]

    exec(next(source for source in sources if "initial_model_path = setup.initial_model_path" in source), namespace)
    namespace["config"] = replace(
        config, start_turn=8, num_states=2, num_iterations=1, grid_size=(2, 2),
        training_iterations=1,
    )
    namespace["evaluation_games_per_seat"] = 2
    exec(next(source for source in sources if "results = self_play.run_self_play(" in source), namespace)
    assert namespace["results"][1]["new_rows"] == 2
    assert (namespace["setup"].self_play_weights_dir / "checkpoints" / "m_1.npz").is_file()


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

    grid_batch_shapes = []
    real_grid = sp.physics_grid.run_grid_until_stopping

    def grid_spy(sheet_states, grid_throws, **kwargs):
        grid_batch_shapes.append(
            (sheet_states.x.shape[0], grid_throws.angle_deg.size)
        )
        return real_grid(sheet_states, grid_throws, **kwargs)

    physics_batch_rows = []
    real_physics = sp.physics.run_until_stopping

    def physics_spy(*, sheet_states):
        physics_batch_rows.append(sheet_states.x.shape[0])
        return real_physics(sheet_states=sheet_states)

    monkeypatch.setattr(sp, "_make_training_rollout_groups", make_groups_spy)
    monkeypatch.setattr(sp.physics_grid, "run_grid_until_stopping", grid_spy)
    monkeypatch.setattr(sp.physics, "run_until_stopping", physics_spy)

    data = sp.generate_training_batch(
        model, normalizer, config=config, rng=np.random.default_rng(2)
    )

    assert group_summary == {"self_play": 6, "safe_greedy": 3, "greedy": 1}
    assert grid_batch_shapes == [
        (6, 8), (2, 8), (1, 8), (1, 8),
        (6, 8), (2, 8), (1, 8), (1, 8),
    ]
    assert 90 in physics_batch_rows
    assert data.final_scores.shape == (expected_rows[0],)
    np.testing.assert_array_equal(data.num_thrown, np.full(expected_rows[0], 9))
    assert data.row_selection == "model_afterstates_v1"


@pytest.mark.parametrize("batched", [False, True])
def test_training_labels_weight_all_final_release_outcomes(monkeypatch, batched):
    config = replace(
        CONFIG, start_turn=6, num_states=2, model_vs_greedy_game_fraction=0,
    )
    model, normalizer = _untrained_model()
    final_distributions = []
    real_distribution = sp._final_score_distribution

    def capture(outcomes, config):
        scores = sp.scoring.get_net_score_for_team(outcomes, 0).reshape(
            -1, len(config.perturbations.probabilities)
        )
        values = np.arange(-config.num_stones_per_side, config.num_stones_per_side + 1)
        expected = np.stack([
            sum(
                weight * (row == value)
                for weight, row in zip(config.perturbations.probabilities, scores.T)
            )
            for value in values
        ], axis=1)
        result = real_distribution(outcomes, config)
        np.testing.assert_allclose(result, expected)
        final_distributions.append(expected)
        return result

    monkeypatch.setattr(sp, "_final_score_distribution", capture)
    generate = sp.generate_training_batch if batched else sp.generate_self_play_batch
    data = generate(model, normalizer, config=config, rng=np.random.default_rng(42))

    expected = np.tile(final_distributions[0], (BOARDS_PER_GAME + 2, 1))
    np.testing.assert_allclose(data.score_probabilities, expected)
    np.testing.assert_allclose(data.training_data().answers, expected)
    np.testing.assert_allclose(
        data.final_scores,
        expected @ np.arange(-config.num_stones_per_side, config.num_stones_per_side + 1),
    )


def test_final_outcome_request_preserves_game_and_perturbation_order(monkeypatch):
    states = seq.data_generation.generate_random_sheet_state_for_turn(
        turn=9, num_sims=2, rng=np.random.default_rng(1)
    )
    throws = sp.state.Throws(
        angle_deg=np.array([1.0, 2.0]), speed=np.array([3.0, 4.0]),
        turn=np.array([-1, 1]), team=np.array([0, 1]),
    )
    perturbations = sp.ThrowPerturbations(
        angle_offsets_deg=(0.2, 0.0, -0.2),
        speed_offsets=(0.0, 0.0, 0.1),
        probabilities=(0.2, 0.3, 0.5),
    )
    repeated, releases = sp._final_outcome_request(states, throws, perturbations)
    np.testing.assert_array_equal(repeated.first_team, states.first_team[[0, 0, 0, 1, 1, 1]])
    np.testing.assert_allclose(releases.angle_deg, [1.2, 1, 0.8, 2.2, 2, 1.8])
    np.testing.assert_allclose(releases.speed, [3, 3, 3.1, 4, 4, 4.1])
    np.testing.assert_array_equal(releases.team, [0, 0, 0, 1, 1, 1])
    monkeypatch.setattr(
        sp.scoring, "get_net_score_for_team",
        lambda outcomes, team: np.array([-1, 1, -1, 0, 1, 1]),
    )
    distribution = sp._final_score_distribution(
        repeated, replace(CONFIG, perturbations=perturbations)
    )
    expected = np.zeros((2, 11))
    expected[0, 4], expected[0, 6] = 0.7, 0.3
    expected[1, 5], expected[1, 6] = 0.2, 0.8
    np.testing.assert_allclose(distribution, expected)


def test_weighted_targets_survive_replay_and_dataset_round_trip(tmp_path):
    states = sp._pad_states(
        seq.data_generation.generate_random_sheet_state_for_turn(
            turn=9, num_sims=1, rng=np.random.default_rng(1)
        ),
        CONFIG.max_stones,
    )
    targets = np.zeros((1, 11))
    targets[0, 4], targets[0, 6] = 0.25, 0.75
    new = seq.SequentialDataset(
        states, np.array([0.5]), 10, 5, np.array([9]), "model_afterstates_v1", targets
    )
    old = seq.SequentialDataset(
        states, np.array([-2]), 10, 5, np.array([9]), "model_afterstates_v1"
    )
    combined = sp.retain_and_combine(
        old, new, halflife=1, rng=np.random.default_rng(0),
        retain_late_afterstates=True,
    )
    path = tmp_path / "replay.npz"
    seq.write_sequential_dataset(path, combined)
    loaded = seq.load_sequential_dataset(path)
    expected = np.vstack([targets, np.eye(11)[3]])
    np.testing.assert_array_equal(loaded.training_data().answers, expected)
    np.testing.assert_array_equal(loaded.final_scores, [0.5, -2])
    with pytest.raises(ValueError, match="fractional"):
        seq.SequentialDataset(states, np.array([0.5]), 10, 5).training_data()
    with pytest.raises(ValueError, match="probabilities"):
        seq.SequentialDataset(states, np.array([0.5]), 10, 5, score_probabilities=targets * 0.5).training_data()
    boundary = np.eye(11)[[10]]
    seq.SequentialDataset(
        states, np.array([5.0 + 1e-15]), 10, 5, score_probabilities=boundary
    ).training_data()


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


def test_zero_halflife_disables_replay_mixing():
    config = replace(CONFIG, halflife=0)
    model, normalizer = _untrained_model()
    new_data = sp.generate_training_batch(
        model, normalizer, config=config, rng=np.random.default_rng(2)
    )
    previous = sp.generate_training_batch(
        model, normalizer, config=config, rng=np.random.default_rng(3)
    )

    assert config.retention_probability() == 0
    assert sp.retain_and_combine(
        previous, new_data, halflife=0, rng=np.random.default_rng(4)
    ) is new_data
    with pytest.raises(ValueError, match="non-negative"):
        replace(config, halflife=-1)


def test_replay_retains_late_afterstates_and_samples_earlier_rows():
    states = sp._pad_states(
        seq.data_generation.generate_random_sheet_state_for_turn(
            turn=9, num_sims=4, rng=np.random.default_rng(1)
        ),
        CONFIG.max_stones,
    )
    previous = seq.SequentialDataset(
        states, np.array([-2, -1, 1, 2]), 10, 5,
        np.array([6, 7, 8, 9]), "model_afterstates_v1",
    )
    new = seq.SequentialDataset(
        seq.state.take_sheet_states(states, np.array([0])),
        np.array([0]), 10, 5, np.array([7]), "model_afterstates_v1",
    )

    combined = sp.retain_and_combine(
        previous, new, halflife=0, rng=np.random.default_rng(2),
        retain_late_afterstates=True,
    )
    np.testing.assert_array_equal(combined.thrown_counts(), [7, 8, 9])
    np.testing.assert_array_equal(combined.final_scores, [0, 1, 2])

    seed = 4
    expected_early = np.random.default_rng(seed).random(4)[:2] < 0.5
    combined = sp.retain_and_combine(
        previous, new, halflife=1, rng=np.random.default_rng(seed),
        retain_late_afterstates=True,
    )
    np.testing.assert_array_equal(
        combined.final_scores,
        np.concatenate([[0], previous.final_scores[:2][expected_early], [1, 2]]),
    )


def test_replay_uses_longer_halflife_only_after_penultimate_throw():
    states = sp._pad_states(
        seq.data_generation.generate_random_sheet_state_for_turn(
            turn=9, num_sims=3, rng=np.random.default_rng(1)
        ),
        CONFIG.max_stones,
    )
    previous = seq.SequentialDataset(
        states, np.array([1, 2, 3]), 10, 5,
        np.array([7, 8, 9]), "model_afterstates_v1",
    )
    new = seq.SequentialDataset(
        seq.state.take_sheet_states(states, np.array([0])),
        np.array([0]), 10, 5, np.array([1]), "model_afterstates_v1",
    )

    combined = sp.retain_and_combine(
        previous, new, halflife=1, last_afterstate_halflife=10,
        rng=np.random.default_rng(42),
    )
    np.testing.assert_array_equal(combined.thrown_counts(), [1, 8, 9])
    np.testing.assert_array_equal(combined.final_scores, [0, 2, 3])


def test_late_retention_requires_safe_greedy_opponent():
    with pytest.raises(ValueError, match="all games against safe greedy"):
        replace(CONFIG, retain_late_afterstates=True)


def test_late_retention_rejects_unverified_previous_data(tmp_path):
    config = replace(
        CONFIG, model_vs_greedy_game_fraction=1, retain_late_afterstates=True,
    )
    with pytest.raises(ValueError, match="without an initial dataset"):
        sp.run_self_play(
            config=config, artifact_dir=tmp_path, initial_model_path=tmp_path / "m.npz",
            initial_dataset_path=tmp_path / "data.npz",
        )
    with pytest.raises(ValueError, match="run started with late retention"):
        sp.run_self_play(
            config=config, artifact_dir=tmp_path, initial_model_path=tmp_path / "m.npz",
            initial_dataset_path=None, resume_from=1,
        )


def test_late_retention_survives_resume_and_reports_counts(tmp_path, capsys):
    config = replace(
        CONFIG, start_turn=6, num_iterations=2, training_iterations=1,
        model_vs_greedy_game_fraction=1.0, halflife=0,
        retain_late_afterstates=True,
    )
    model, normalizer = _untrained_model()
    initial = tmp_path / "initial.npz"
    seq.write_model(initial, model, normalizer)
    artifact_dir = tmp_path / "data"

    result = sp.run_self_play(
        config=config, artifact_dir=artifact_dir, initial_model_path=initial,
        initial_dataset_path=None,
    )

    assert result[1]["training_rows"] == 3
    assert result[2]["training_rows"] == 5
    assert "rows 5 (3 new, 2 replay; 4 late total) | updates 1" in capsys.readouterr().out
    saved = seq.load_sequential_dataset(artifact_dir / "X_2.npz")
    assert np.count_nonzero(saved.thrown_counts() >= 8) == 4

    result = sp.run_self_play(
        config=replace(config, num_iterations=3), artifact_dir=artifact_dir,
        initial_model_path=initial, initial_dataset_path=None, resume_from=2,
    )
    assert result[3]["training_rows"] == 7
    saved = seq.load_sequential_dataset(artifact_dir / "X_3.npz")
    assert np.count_nonzero(saved.thrown_counts() >= 8) == 6


def test_train_from_weights_can_freeze_checkpoint_normalizer():
    config = replace(CONFIG, training_iterations=1, freeze_normalizer=True)
    model, normalizer = _untrained_model()
    original_means = normalizer.feature_means.copy()
    original_stdevs = normalizer.feature_stdevs.copy()
    states = seq.data_generation.generate_random_sheet_state_for_turn(
        turn=1, num_sims=ROWS_PER_ITERATION, rng=np.random.default_rng(9)
    )
    data = seq.SequentialDataset(
        states,
        np.zeros(ROWS_PER_ITERATION, dtype=int),
        CONFIG.max_stones,
        CONFIG.num_stones_per_side,
        row_selection="model_afterstates_v1",
    )

    _, saved_normalizer, _ = sp.train_from_weights(
        model, normalizer, data, config=config, seed=0
    )

    assert saved_normalizer is normalizer
    np.testing.assert_array_equal(saved_normalizer.feature_means, original_means)
    np.testing.assert_array_equal(saved_normalizer.feature_stdevs, original_stdevs)


def test_train_from_weights_supports_constant_learning_rate(monkeypatch):
    config = replace(
        CONFIG,
        training_iterations=2,
        learning_rate=0.05,
        learning_rate_schedule="constant",
    )
    model, normalizer = _untrained_model()
    states = seq.data_generation.generate_random_sheet_state_for_turn(
        turn=1, num_sims=ROWS_PER_ITERATION, rng=np.random.default_rng(9)
    )
    data = seq.SequentialDataset(
        states,
        np.zeros(ROWS_PER_ITERATION, dtype=int),
        CONFIG.max_stones,
        CONFIG.num_stones_per_side,
        row_selection="model_afterstates_v1",
    )
    rates = []
    original_train_batched = model.train_batched

    def record_rate(batch, loss, learning_rate, regularization):
        rates.append(learning_rate)
        return original_train_batched(batch, loss, learning_rate, regularization)

    monkeypatch.setattr(model, "train_batched", record_rate)
    sp.train_from_weights(model, normalizer, data, config=config, seed=0)

    assert rates
    assert all(rate == config.learning_rate for rate in rates)


def test_checkpoint_progress_evaluates_saved_model_against_safe_greedy(tmp_path, capsys):
    config = replace(CONFIG, num_iterations=1, training_iterations=1)
    model, normalizer = _untrained_model()
    model_path = tmp_path / "initial.npz"
    seq.write_model(model_path, model, normalizer)

    sp.run_self_play(
        config=config, artifact_dir=tmp_path / "data",
        initial_model_path=model_path, initial_dataset_path=None,
        checkpoint_evaluator=lambda path: self_play_notebook.evaluate_checkpoint_against_safe_greedy(
            path, config=config, games_per_seat=2,
        ),
    )

    output = capsys.readouterr().out
    assert "Checkpoint 1/1 saved" in output
    assert "s-greedy " in output
    assert "points/game (4 games)" in output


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
