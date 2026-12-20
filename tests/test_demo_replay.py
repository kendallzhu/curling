import csv

import numpy as np
import pygame
import pytest

import demo
from bot import DEFAULT_THROW_PERTURBATIONS
import scoring
import self_play_evaluation
import sequential_training as seq
import user_interface
from state import Throw, add_new_stone, empty_board

STONES_PER_SIDE = demo.STONES_PER_SIDE


@pytest.mark.parametrize("model_team", [0, 1])
def test_head_to_head_replays_match_evaluation_and_recorded_final_score(tmp_path, model_team):
    model = seq.make_model(
        seed=0, max_stones=10, num_stones_per_side=5, hidden_layer_size=4
    )
    width = seq.feature_width(10)
    normalizer = seq.dataset.Normalizer(np.zeros(width), np.ones(width))
    checkpoint = tmp_path / "model.npz"
    seq.write_model(checkpoint, model, normalizer)
    archive = tmp_path / "replays.npz"

    scores = self_play_evaluation.save_head_to_head_replays(
        checkpoint_path=checkpoint, output_path=archive, num_games=2,
        model_team=model_team, seed=3, grid_size=(2, 2),
    )
    summaries = self_play_evaluation.evaluate_head_to_head(
        checkpoint_paths={"candidate": checkpoint}, num_games=2, seed=3,
        grid_size=(2, 2), opponent="safe_greedy",
    )
    assert float(scores.mean()) == summaries[model_team]["average_score"]
    assert np.all(scores[:-1] <= scores[1:])
    values, counts = np.unique(scores, return_counts=True)
    assert dict(zip(values.astype(int), counts)) == summaries[model_team]["score_counts"]

    for index, score in enumerate(scores):
        metadata, game = demo._load_replay(archive, index)
        assert metadata["max_stones"] == 10
        assert game["model_team"] == model_team
        assert "nll" not in game
        assert game["final_score"] == score
        assert game["aimed_throws"].shape == (10, 5)
        for turn in np.flatnonzero(game["search_chosen"] >= 0):
            selected = game["search_chosen"][turn]
            aim = game["aimed_throws"][turn]
            release = game["throws"][turn]
            np.testing.assert_allclose(
                aim[:3],
                [game["search_angles"][turn, selected],
                 game["search_speeds"][turn, selected],
                 game["search_curl"][turn, selected]],
            )
            offsets = list(zip(
                DEFAULT_THROW_PERTURBATIONS.angle_offsets_deg,
                DEFAULT_THROW_PERTURBATIONS.speed_offsets,
            ))
            assert any(np.allclose(release[:2] - aim[:2], offset) for offset in offsets)
            assert np.isfinite(game["search_weighted"][turn, selected])
            assert np.isfinite(game["release_score"][turn])
            if np.allclose(release[:2], aim[:2]):
                np.testing.assert_allclose(
                    game["release_score"][turn], game["search_exact"][turn, selected]
                )
        before = demo._replay_state(game, 9)
        final = add_new_stone(before, demo._replay_throw(game, 9))
        final = seq.cached_physics.run_until_stopping(sheet_states=final)
        assert scoring.get_net_score_for_team(final, model_team)[0] == score

    with (tmp_path / "replays_throw_details.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2 * (5 if model_team == 0 else 4)
    assert {int(row["replay_index"]) for row in rows} == {0, 1}
    for row in rows:
        _, game = demo._load_replay(archive, int(row["replay_index"]))
        turn = int(row["throw_number"]) - 1
        assert float(row["aim_speed_mps"]) == game["aimed_throws"][turn, 1]
        assert float(row["release_speed_mps"]) == game["throws"][turn, 1]

    with np.load(archive, allow_pickle=False) as data:
        legacy_arrays = {key: data[key] for key in data.files}
    legacy_arrays["nll"] = np.array([3.5, 2.0])
    legacy_archive = tmp_path / "legacy.npz"
    np.savez_compressed(legacy_archive, **legacy_arrays)
    assert demo._load_replay(legacy_archive, 0)[1]["nll"] == 3.5


def test_replay_undo_button_restores_previous_throw_count_and_controls():
    screen = pygame.Surface((1260, 710))
    before = empty_board(1)
    for turn_index in range(9):
        before = add_new_stone(
            before,
            Throw(angle_deg=0.0, speed=0.0, turn=1, team=turn_index % 2),
        )

    final_throw = Throw(angle_deg=1.0, speed=2.4, turn=-1, team=1)
    after = add_new_stone(before, final_throw)
    ui_state = user_interface.UIState()
    ui_state.undo_history.append((before, final_throw))
    event = pygame.event.Event(
        pygame.MOUSEBUTTONDOWN,
        pos=user_interface.get_undo_button_rect(screen).center,
        button=1,
    )

    restored = demo._handle_replay_undo(event, screen, ui_state)

    assert restored == before
    assert after.x.shape[1] == 10
    assert restored.x.shape[1] == 9
    assert tuple(
        STONES_PER_SIDE - int(restored.num_stones(team)[0]) for team in (0, 1)
    ) == (0, 1)
    assert ui_state.undo_history == []
    assert ui_state.angle_val == -final_throw.angle_deg
    assert ui_state.speed_val == final_throw.speed
    assert ui_state.turn_val == final_throw.turn


def test_replay_undo_handler_ignores_click_outside_undo_button():
    screen = pygame.Surface((1260, 710))
    ui_state = user_interface.UIState()
    before = empty_board(1)
    throw = Throw(angle_deg=0.0, speed=2.0, turn=1, team=0)
    ui_state.undo_history.append((before, throw))
    event = pygame.event.Event(
        pygame.MOUSEBUTTONDOWN, pos=(100, 100), button=1
    )

    assert demo._handle_replay_undo(event, screen, ui_state) is None
    assert len(ui_state.undo_history) == 1


def test_replay_fast_forwards_only_after_moving_stone_is_offscreen():
    screen = pygame.Surface((1260, 710))
    visible = add_new_stone(
        empty_board(1), Throw(angle_deg=0.0, speed=2.1, turn=1, team=0)
    )

    still_visible, fast_forwarded = demo._fast_forward_replay_if_offscreen(
        visible, screen
    )

    assert still_visible == visible
    assert not fast_forwarded

    visible.x[0, 0] = 46.0
    settled, fast_forwarded = demo._fast_forward_replay_if_offscreen(
        visible, screen
    )

    assert fast_forwarded
    assert not settled.is_any_stone_moving()
