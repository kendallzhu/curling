import csv
import runpy
import sys
import time

import numpy as np
import pygame
import pytest

import demo
from bot import DEFAULT_THROW_PERTURBATIONS
from constants import STONE_RADIUS_M
import scoring
import self_play_evaluation
import sequential_training as seq
import user_interface
from state import Throw, add_new_stone, empty_board
from throw_projection import ProjectedPath, ThrowProjection

STONES_PER_SIDE = demo.STONES_PER_SIDE


def test_new_demo_board_separates_overlapping_stones(monkeypatch):
    states = add_new_stone(
        empty_board(1), Throw(angle_deg=0, speed=0, turn=0, team=0)
    )
    states = add_new_stone(
        states, Throw(angle_deg=0, speed=0, turn=0, team=1)
    )
    states.x[0] = [39.6, 39.65]
    states.y[0] = [2.5, 2.5]
    monkeypatch.setattr(
        demo, "generate_random_sheet_state_for_turn", lambda **kwargs: states
    )

    board = demo._new_nn_start_state(np.random.default_rng(1))

    distance = np.hypot(
        board.x[0, 0] - board.x[0, 1], board.y[0, 0] - board.y[0, 1]
    )
    assert distance >= 2 * STONE_RADIUS_M


def test_background_projection_worker_runs_real_physics():
    task = demo._BackgroundTask(demo._run_demo_throw_projection)
    try:
        task.submit(empty_board(1), Throw(angle_deg=0, speed=2.1, turn=1, team=0))
        deadline = time.monotonic() + 30
        result = None
        while result is None and time.monotonic() < deadline:
            result = task.poll()
            if result is None:
                time.sleep(0.02)
        assert result is not None
        assert result.paths
        plain = pygame.Surface((1260, 710))
        projected = pygame.Surface((1260, 710))
        user_interface.render_sheet(plain, empty_board(1).get_sheet(0))
        user_interface.render_sheet(
            projected, empty_board(1).get_sheet(0), projection=result
        )
        assert np.any(
            pygame.surfarray.array3d(plain) != pygame.surfarray.array3d(projected)
        )
    finally:
        task.process.terminate()
        task.process.join()
        task.connection.close()


def test_background_suggestion_worker_runs_real_search():
    model = seq.make_model(
        seed=0, max_stones=10, num_stones_per_side=5, hidden_layer_size=4
    )
    width = seq.feature_width(10)
    normalizer = seq.dataset.Normalizer(np.zeros(width), np.ones(width))
    task = demo._BackgroundTask(demo._run_bot_suggestions)
    try:
        task.submit(empty_board(1), 0, model, normalizer, heatmap_grid_size=None)
        deadline = time.monotonic() + 60
        result = None
        while result is None and time.monotonic() < deadline:
            result = task.poll()
            if result is None:
                time.sleep(0.02)
        assert result is not None
        assert result[0].team == 0
        assert result[7].team == 0
    finally:
        task.process.terminate()
        task.process.join()
        task.connection.close()


@pytest.mark.parametrize("small", [False, True])
@pytest.mark.parametrize("nn_available", [False, True])
def test_empty_renders_while_search_runs_and_discards_old_result(
    monkeypatch, small, nn_available
):
    import data_generation
    import possible_throws
    import pygame._sdl2.video

    frames = []
    submissions = []
    window_events = []
    frame = 0
    old_throw = Throw(angle_deg=1.0, speed=2.1, turn=1, team=1)
    new_throw = Throw(angle_deg=2.0, speed=2.2, turn=1, team=0)
    old_nn_throw = Throw(angle_deg=3.0, speed=2.3, turn=-1, team=1)
    new_nn_throw = Throw(angle_deg=4.0, speed=2.4, turn=-1, team=0)

    class Connection:
        def __init__(self):
            self.name = None
            self.requests = 0

        def send(self, request):
            self.requests += 1
            self.request = request
            submissions.append((self.name, frame, request[0][0].x.shape[1]))

        def recv(self):
            if self.name != "_run_bot_suggestions":
                throw = self.request[0][1]
                return True, ThrowProjection(
                    paths=(ProjectedPath(
                        team=throw.team,
                        line_points=((11.0, 2.5), (throw.angle_deg, throw.speed)),
                    ),),
                    collisions=(),
                )
            throw = old_throw if self.requests == 1 else new_throw
            nn_throw = old_nn_throw if self.requests == 1 else new_nn_throw
            return True, (
                throw, 0, 0, nn_throw if nn_available else None,
                None, None, None, throw, None,
            )

        def close(self):
            pass

    class Process:
        def __init__(self, *, target, args, daemon):
            connection, function = args
            connection.name = function.__name__

        def start(self):
            pass

        def is_alive(self):
            return True

    class Context:
        def Pipe(self):
            connection = Connection()
            return connection, connection

        def Process(self, **kwargs):
            return Process(**kwargs)

    class Thread:
        def __init__(self, *, target, args, daemon):
            self.target = target
            self.args = args

        def start(self):
            self.target(*self.args)

    class PossibleWindow:
        scores = None

        def __init__(self):
            window_events.append("companion created")

        def set_scores(self, scores):
            self.scores = scores

        def owns_event(self, event):
            return False

        def repeat_arrow_if_due(self, *args, **kwargs):
            return None

        def present(self, **kwargs):
            window_events.append("companion presented")

    class MainWindow:
        @staticmethod
        def from_display_module():
            return MainWindow()

        def maximize(self):
            window_events.append("maximized")

    def get_events():
        nonlocal frame
        frame += 1
        if frame == 2:
            return [pygame.event.Event(
                pygame.MOUSEBUTTONDOWN,
                pos=user_interface.get_preset_button_rects()[0].center,
                button=1,
            )]
        if frame == 8:
            return [pygame.event.Event(pygame.QUIT)]
        return []

    def render_controls(surface, ui, *args, **kwargs):
        ui.auto_throw = True
        frames[-1].extend((ui.bot_throw, ui.to_next_throw(0)))

    def render_sheet(surface, state, *, projection):
        frames.append([len(state.stones), projection])

    initial = add_new_stone(
        empty_board(1), Throw(angle_deg=0, speed=0, turn=1, team=0)
    )
    monkeypatch.setattr(demo.multiprocessing, "get_context", lambda _: Context())
    monkeypatch.setattr(demo.threading, "Thread", Thread)
    monkeypatch.setattr(pygame._sdl2.video, "Window", MainWindow)
    monkeypatch.setattr(possible_throws, "PossibleThrowsWindow", PossibleWindow)
    monkeypatch.setattr(data_generation, "generate_random_sheet_state_for_turn", lambda **_: initial)
    monkeypatch.setattr(demo.curling_nn, "load_v_weights", lambda _: (None, None))
    monkeypatch.setattr(pygame, "init", lambda: pygame.font.init())
    monkeypatch.setattr(pygame, "quit", lambda: None)
    monkeypatch.setattr(pygame.display, "set_mode", lambda size, flags: pygame.Surface(size))
    monkeypatch.setattr(pygame.display, "flip", lambda: window_events.append("main presented"))
    monkeypatch.setattr(pygame.event, "get", get_events)
    monkeypatch.setattr(pygame.time, "wait", lambda _: None)
    monkeypatch.setattr(user_interface, "render_sheet", render_sheet)
    monkeypatch.setattr(user_interface, "render_ui", render_controls)
    monkeypatch.setattr(sys, "argv", ["demo.py", *(["--small"] if small else [])])

    with pytest.raises(SystemExit):
        runpy.run_module("demo", run_name="__main__")

    assert [entry[0] for entry in frames] == [1, 0, 0, 0, 0, 0, 0]
    assert old_throw not in [entry[2] for entry in frames]
    assert frames[-1][2] == new_throw
    assert old_nn_throw not in [entry[3] for entry in frames]
    selected_throw = new_nn_throw if nn_available else new_throw
    assert frames[-1][3] == selected_throw
    assert frames[-1][1].paths[0].line_points[-1] == (
        selected_throw.angle_deg, selected_throw.speed
    )
    assert [item[2] for item in submissions if item[0] == "_run_bot_suggestions"] == [1, 0]
    assert window_events[:3] == ["companion created", "main presented", "companion presented"]
    assert window_events.count("maximized") == (0 if small else 1)
    if not small:
        assert window_events[3] == "maximized"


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
