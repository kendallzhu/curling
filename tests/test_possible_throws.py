import copy

import numpy as np
import pytest

import possible_throws
from constants import NOT_IN_PLAY_X, SHEET_H_M, SHEET_W_M, STONE_RADIUS_M
from state import (
    Throw, Throws, add_new_stone, add_stones_from_throws, empty_board,
    tile_sheet_states,
)
from throw_projection import minimum_distance_to_physics_segment, run_throw_projection


class _FakeValueNetwork:
    num_stones = 5

    @staticmethod
    def run(features):
        return features

    @staticmethod
    def expected_score(output):
        return output[:, 0, 0]


def test_heatmap_scores_are_batched_and_use_throwing_team_perspective(monkeypatch):
    simulated_throws = []

    def capture_throws(sheet_states, throws):
        simulated_throws.append(throws)
        return sheet_states

    monkeypatch.setattr(possible_throws, "add_stones_from_throws", capture_throws)
    monkeypatch.setattr(
        possible_throws,
        "_simulate_candidates_with_trajectories",
        lambda states: (states, _empty_trajectory_cache(len(states.x))),
    )
    monkeypatch.setattr(
        possible_throws.scoring,
        "get_net_score_for_team",
        lambda sheet_states, team: np.arange(sheet_states.x.shape[0]),
    )
    monkeypatch.setattr(
        possible_throws.curling_nn.ValueInputFeatures,
        "create_of_sheet_states",
        staticmethod(
            lambda sheet_states, normalizer, max_stones: np.arange(
                sheet_states.x.shape[0]
            )[:, None]
        ),
    )

    result = possible_throws.compute_possible_throw_scores(
        empty_board(1),
        team=1,
        value_network=_FakeValueNetwork(),
        normalizer=None,
        grid_size=3,
    )

    assert result.angles_deg.tolist() == [-4.0, 0.0, 4.0]
    assert result.speeds.tolist() == [2.0, 2.25, 2.5]
    assert result.immediate_scores.shape == (2, 3, 3)
    assert result.immediate_scores.ravel().tolist() == list(range(18))
    assert result.expected_final_scores.ravel().tolist() == [
        -value for value in range(18)
    ]
    assert simulated_throws[0].angle_deg.tolist() == [
        4.0, 4.0, 4.0, 0.0, 0.0, 0.0, -4.0, -4.0, -4.0,
        4.0, 4.0, 4.0, 0.0, 0.0, 0.0, -4.0, -4.0, -4.0,
    ]


def test_batched_simulation_saves_motion_parameters_for_projection_and_lookup():
    throws = Throws(
        angle_deg=np.array([0.0]),
        speed=np.array([2.2]),
        turn=np.array([1]),
        team=np.array([0]),
    )
    initial_states = add_stones_from_throws(
        tile_sheet_states(empty_board(1), 1), throws
    )
    release_point = (float(initial_states.x[0, 0]), float(initial_states.y[0, 0]))

    settled, trajectories = possible_throws._simulate_candidates_with_trajectories(
        initial_states
    )
    projection = trajectories.projection_for(0)

    assert not settled.is_any_stone_moving()
    assert len(trajectories.candidate_indices) > 0
    assert len(trajectories.chord_candidate_indices) > 0
    assert len(projection.paths) == 1
    assert projection.paths[0].line_points[0] == release_point


@pytest.mark.parametrize(
    ("start", "theta", "expected_end"),
    [
        ((44.9, 2.5), 0.0, (SHEET_W_M + STONE_RADIUS_M, 2.5)),
        ((30.0, 4.9), np.pi / 2, (30.0, SHEET_H_M + STONE_RADIUS_M)),
    ],
)
def test_off_board_trajectory_ends_at_exit_not_sentinel(start, theta, expected_end):
    states = add_new_stone(
        empty_board(1), Throw(angle_deg=0, speed=2.0, turn=0, team=0)
    )
    states.x[0, 0], states.y[0, 0] = start
    states.velocities.theta[0, 0] = theta

    settled, trajectories = possible_throws._simulate_candidates_with_trajectories(
        copy.deepcopy(states)
    )
    assert settled.x[0, 0] == NOT_IN_PLAY_X
    cached_path = trajectories.projection_for(0).paths[0].line_points
    np.testing.assert_allclose(cached_path[-1], expected_end, atol=1e-6)
    np.testing.assert_allclose(trajectories.chord_ends[-1], expected_end, atol=1e-6)
    assert all(point[0] >= start[0] - 1e-6 for point in cached_path)

    projection = run_throw_projection(
        states, Throw(angle_deg=0, speed=2.0, turn=0, team=1)
    )
    exiting_path = next(path for path in projection.paths if path.team == 0)
    np.testing.assert_allclose(exiting_path.line_points[-1], expected_end, atol=1e-6)


def test_clicking_each_heatmap_selects_its_curl_direction():
    scores = possible_throws.PossibleThrowScores(
        angles_deg=np.array([-4.0, 0.0, 4.0]),
        speeds=np.array([2.0, 2.25, 2.5]),
        immediate_scores=np.zeros((2, 3, 3)),
        expected_final_scores=np.zeros((2, 3, 3)),
        throwing_team=0,
    )

    selections = []
    for direction_index in (0, 1):
        _, plot = possible_throws._panel_layout(direction_index)
        selections.append(
            possible_throws.select_throw_at(scores, plot.center)
        )

    assert selections == [(0.0, 2.25, -1), (0.0, 2.25, 1)]


def test_mode_toggle_handles_mouse_events_using_window_focus():
    import pygame
    from types import SimpleNamespace

    view = possible_throws.PossibleThrowsWindow.__new__(
        possible_throws.PossibleThrowsWindow
    )
    view.window = SimpleNamespace(id=7)
    view.focused = False
    view.mode = possible_throws.VALUE_MODE
    view.scores = None
    view._render_key = None
    view.pointer_inside = False
    view.held_arrow_key = None
    view.next_arrow_repeat_at = None
    view.space_down = False
    enter_event = pygame.event.Event(pygame.WINDOWENTER, window=view.window)
    button_event = pygame.event.Event(
        pygame.MOUSEBUTTONDOWN, pos=(600, 30), button=1
    )

    assert view.owns_event(enter_event)
    assert view.owns_event(button_event)
    view.handle_event(button_event)

    assert view.mode == possible_throws.IMMEDIATE_MODE

    view.scores = possible_throws.PossibleThrowScores(
        angles_deg=np.array([-4.0, 0.0, 4.0]),
        speeds=np.array([2.0, 2.25, 2.5]),
        immediate_scores=np.zeros((2, 3, 3)),
        expected_final_scores=np.zeros((2, 3, 3)),
        throwing_team=0,
    )
    _, plot = possible_throws._panel_layout(1)
    heatmap_click = pygame.event.Event(
        pygame.MOUSEBUTTONDOWN, pos=plot.center, button=1
    )

    assert view.handle_event(heatmap_click) == (0.0, 2.25, 1)

    focus_event = pygame.event.Event(pygame.WINDOWFOCUSGAINED, window=view.window)
    assert view.owns_event(focus_event)
    arrow_event = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UP)
    assert view.handle_event(arrow_event, (-4.0, 2.0, 1)) == (0.0, 2.0, 1)
    space_event = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)
    assert view.handle_event(space_event, (0.0, 2.0, 1)) == (0.0, 2.0, -1)
    view.space_down = True
    focus_lost_event = pygame.event.Event(
        pygame.WINDOWFOCUSLOST, window=view.window
    )
    assert view.owns_event(focus_lost_event)
    assert not view.space_down


def test_arrow_keys_move_one_grid_cell_and_stop_at_grid_edges():
    import pygame

    scores = possible_throws.PossibleThrowScores(
        angles_deg=np.linspace(-4.0, 4.0, 21),
        speeds=np.linspace(2.0, 2.5, 21),
        immediate_scores=np.zeros((2, 21, 21)),
        expected_final_scores=np.zeros((2, 21, 21)),
        throwing_team=0,
    )
    start = (0.0, 2.25, 1)

    right = possible_throws.step_throw_on_grid(scores, *start, pygame.K_RIGHT)
    left = possible_throws.step_throw_on_grid(scores, *start, pygame.K_LEFT)
    up = possible_throws.step_throw_on_grid(scores, *start, pygame.K_UP)
    down = possible_throws.step_throw_on_grid(scores, *start, pygame.K_DOWN)
    upper_edge = possible_throws.step_throw_on_grid(
        scores, 4.0, 2.5, 1, pygame.K_UP
    )
    lower_edge = possible_throws.step_throw_on_grid(
        scores, -4.0, 2.0, -1, pygame.K_LEFT
    )

    np.testing.assert_allclose(right[:2], (0.0, 2.275))
    np.testing.assert_allclose(left[:2], (0.0, 2.225))
    np.testing.assert_allclose(up[:2], (0.4, 2.25))
    np.testing.assert_allclose(down[:2], (-0.4, 2.25))
    assert right[2] == left[2] == up[2] == down[2] == 1
    assert upper_edge == (4.0, 2.5, 1)
    assert lower_edge == (-4.0, 2.0, -1)


def test_arrow_hold_repeats_after_50ms_even_when_board_has_focus():
    import pygame

    view = possible_throws.PossibleThrowsWindow.__new__(
        possible_throws.PossibleThrowsWindow
    )
    view.focused = False
    view.scores = possible_throws.PossibleThrowScores(
        angles_deg=np.linspace(-4.0, 4.0, 21),
        speeds=np.linspace(2.0, 2.5, 21),
        immediate_scores=np.zeros((2, 21, 21)),
        expected_final_scores=np.zeros((2, 21, 21)),
        throwing_team=0,
    )
    view.held_arrow_key = None
    view.next_arrow_repeat_at = None
    view.space_down = False
    start = (0.0, 2.25, 1)

    first = view.handle_navigation_key(pygame.K_RIGHT, start, now=10.0)
    early = view.repeat_arrow_if_due(first, now=10.049)
    second = view.repeat_arrow_if_due(first, now=10.05)
    view.release_navigation_key(pygame.K_RIGHT)
    stopped = view.repeat_arrow_if_due(second, now=11.0)

    np.testing.assert_allclose(first[:2], (0.0, 2.275))
    assert early is None
    np.testing.assert_allclose(second[:2], (0.0, 2.3))
    assert stopped is None


def test_board_point_selection_uses_normalized_distance_to_previous_throw(monkeypatch):
    candidate_indices = np.array([5, 6, 14, 15], dtype=np.int32)
    starts = np.array([[11.0, 2.0], [11.0, 2.0], [11.0, 2.0], [11.0, 2.0]])
    ends = np.array([[40.0, 2.0], [40.0, 2.0], [40.0, 2.0], [40.0, 2.0]])
    cache = possible_throws.CandidateTrajectoryCache(
        candidate_indices=np.array([6], dtype=np.int32),
        stone_indices=np.array([0], dtype=np.int16),
        step_indices=np.array([0], dtype=np.int16),
        starts=np.array([[11.0, 2.0]]),
        speeds=np.array([2.0]),
        thetas=np.array([0.0]),
        rotation_directions=np.array([0], dtype=np.int8),
        durations=np.array([1.0]),
        ends=np.array([[12.9, 2.0]]),
        chord_candidate_indices=candidate_indices,
        chord_starts=starts,
        chord_ends=ends,
        stone_teams=np.zeros((18, 1), dtype=np.int8),
        collisions=tuple(() for _ in range(18)),
    )
    scores = possible_throws.PossibleThrowScores(
        angles_deg=np.array([-4.0, 0.0, 4.0]),
        speeds=np.array([2.0, 2.25, 2.5]),
        immediate_scores=np.zeros((2, 3, 3)),
        expected_final_scores=np.zeros((2, 3, 3)),
        throwing_team=0,
        trajectories=cache,
    )

    monkeypatch.setattr(
        possible_throws.physics,
        "run_to_next_collision_or_stop_with_events",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("unexpected physics run")),
    )
    selected = possible_throws.select_best_throw_for_point(
        empty_board(1), scores, (30.0, 2.0), previous_angle=0.0, previous_speed=2.0
    )

    assert (selected.angle_deg, selected.speed, selected.turn) == (-4.0, 2.0, -1)
    selected_index = possible_throws.select_best_throw_index_for_point(
        empty_board(1), scores, (30.0, 2.0), previous_angle=0.0, previous_speed=2.0
    )
    projection = scores.trajectories.projection_for(selected_index)
    assert selected_index == 6
    assert len(projection.paths) == 1
    assert projection.paths[0].team == 0


def test_point_to_stone_path_distance_uses_segment_interior():
    distance = minimum_distance_to_physics_segment(
        target=(0.05, 0.5),
        start=(0.0, 0.0),
        end=(0.1, 0.0),
        speed=1.0,
        theta=0.0,
        rotation_direction=0,
        duration=0.1,
    )

    assert np.isclose(distance, 0.5)


def _empty_trajectory_cache(candidate_count):
    return possible_throws.CandidateTrajectoryCache(
        candidate_indices=np.empty(0, dtype=np.int32),
        stone_indices=np.empty(0, dtype=np.int16),
        step_indices=np.empty(0, dtype=np.int16),
        starts=np.empty((0, 2)),
        speeds=np.empty(0),
        thetas=np.empty(0),
        rotation_directions=np.empty(0, dtype=np.int8),
        durations=np.empty(0),
        ends=np.empty((0, 2)),
        chord_candidate_indices=np.empty(0, dtype=np.int32),
        chord_starts=np.empty((0, 2)),
        chord_ends=np.empty((0, 2)),
        stone_teams=np.zeros((candidate_count, 0), dtype=np.int8),
        collisions=tuple(() for _ in range(candidate_count)),
    )


def test_heatmap_color_uses_full_red_yellow_range_even_on_one_side_of_zero():
    red = possible_throws.RED_COLOR
    yellow = possible_throws.YELLOW_COLOR

    # When yellow throws, even an all-positive range spans red-favorable to
    # yellow-favorable outcomes; reverse the score direction when red throws.
    assert possible_throws._score_color(2, 2, 5, throwing_team=1) == red
    assert possible_throws._score_color(5, 2, 5, throwing_team=1) == yellow
    assert possible_throws._score_color(-5, -5, -2, throwing_team=0) == yellow
    assert possible_throws._score_color(-2, -5, -2, throwing_team=0) == red


def test_current_throw_dot_only_appears_on_selected_curl_map():
    import pygame

    pygame.font.init()
    scores = possible_throws.PossibleThrowScores(
        angles_deg=np.array([-4.0, 0.0, 4.0]),
        speeds=np.array([2.0, 2.25, 2.5]),
        immediate_scores=np.zeros((2, 3, 3)),
        expected_final_scores=np.zeros((2, 3, 3)),
        throwing_team=0,
    )

    for selected_turn, selected_panel, other_panel in ((-1, 0, 1), (1, 1, 0)):
        surface = possible_throws.render_possible_throw_surface(
            scores, angle_deg=0.0, speed=2.25, turn=selected_turn
        )
        _, selected_plot = possible_throws._panel_layout(selected_panel)
        _, other_plot = possible_throws._panel_layout(other_panel)
        marker_offset = (
            round((selected_plot.width - 1) / 2),
            round((selected_plot.height - 1) / 2),
        )
        selected_marker = (
            selected_plot.left + marker_offset[0],
            selected_plot.bottom - 1 - marker_offset[1],
        )
        other_marker = (
            other_plot.left + marker_offset[0],
            other_plot.bottom - 1 - marker_offset[1],
        )

        assert surface.get_at(selected_marker)[:3] == (255, 255, 255)
        assert surface.get_at(other_marker)[:3] != (255, 255, 255)


def test_possible_throw_surface_renders_both_score_modes():
    import pygame

    pygame.font.init()
    scores = possible_throws.PossibleThrowScores(
        angles_deg=np.array([-4.0, 0.0, 4.0]),
        speeds=np.array([2.0, 2.25, 2.5]),
        immediate_scores=np.ones((2, 3, 3)),
        expected_final_scores=-np.ones((2, 3, 3)),
        throwing_team=1,
    )

    value_surface = possible_throws.render_possible_throw_surface(scores)
    immediate_surface = possible_throws.render_possible_throw_surface(
        scores, mode=possible_throws.IMMEDIATE_MODE
    )

    assert value_surface.get_size() == possible_throws.WINDOW_SIZE
    assert immediate_surface.get_size() == possible_throws.WINDOW_SIZE


def test_curl_direction_headers_use_blue_and_red():
    import pygame

    pygame.font.init()
    surface = possible_throws.render_possible_throw_surface(None)
    pixels = pygame.surfarray.array3d(surface)
    for panel_index, color in (
        (0, possible_throws.COUNTERCLOCKWISE_COLOR),
        (1, possible_throws.RED_COLOR),
    ):
        panel, _ = possible_throws._panel_layout(panel_index)
        header_pixels = pixels[
            panel.x + 10 : panel.x + 250,
            panel.y + 8 : panel.y + 42,
        ]
        assert np.any(np.all(header_pixels == color, axis=2))
