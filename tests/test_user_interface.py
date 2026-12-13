import numpy as np
import pygame

import bot
import user_interface
from presets import guard_sheet_states
from state import Throw, empty_board


def test_screen_clicks_map_to_both_sheet_halves_in_meters():
    screen = pygame.Surface((1200, 700))

    top_half = user_interface.screen_to_sheet_coordinates(screen, (600, 175))
    bottom_half = user_interface.screen_to_sheet_coordinates(screen, (600, 525))

    np.testing.assert_allclose(top_half, (11.25, 3.28125))
    np.testing.assert_allclose(bottom_half, (33.75, 3.28125))
    assert user_interface.screen_to_sheet_coordinates(screen, (600, 650)) is None


def test_score_probability_bars_use_the_winning_team_color():
    red, yellow = user_interface.TEAM_0_COLOR, user_interface.TEAM_1_COLOR
    tied = user_interface.TIED_SCORE_COLOR

    assert user_interface._score_probability_bar_color(1, 0) == red
    assert user_interface._score_probability_bar_color(-1, 0) == yellow
    assert user_interface._score_probability_bar_color(1, 1) == yellow
    assert user_interface._score_probability_bar_color(-1, 1) == red
    assert user_interface._score_probability_bar_color(0, 0) == tied
    assert user_interface._score_probability_bar_color(0, 1) == tied


def test_turn_control_defaults_to_curl_and_toggles_directions():
    pygame.font.init()
    screen = pygame.Surface((1200, 600))
    ui_state = user_interface.UIState()
    states = empty_board(1)
    score = (0, 0)
    turn_rect = user_interface.draw_panel(
        screen, ui_state.angle_val, ui_state.speed_val,
        ui_state.turn_val, score,
    )[-1]
    event = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=turn_rect.center)

    assert ui_state.to_next_throw(0).turn == 1
    for expected in (-1, 1):
        ui_state, states = user_interface.handle_mouse_input(
            event, screen, ui_state, score, states
        )
        assert ui_state.to_next_throw(0).turn == expected


def test_angle_control_changes_release_position():
    pygame.font.init()
    screen = pygame.Surface((1200, 600))
    ui_state = user_interface.UIState()
    states = empty_board(1)
    score = (0, 0)
    _, _, _, _, (x, y, width), _, _ = user_interface.draw_panel(
        screen, ui_state.angle_val, ui_state.speed_val, ui_state.turn_val, score,
    )
    event = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(x + 3 * width // 4, y))

    ui_state, _ = user_interface.handle_mouse_input(
        event, screen, ui_state, score, states
    )

    assert ui_state.angle_val == 2.0
    assert np.isclose(ui_state.to_next_throw(0).y_val, 2.5 - 9 * np.tan(np.deg2rad(2)))


def test_spin_button_edge_does_not_drag_angle_slider():
    pygame.font.init()
    screen = pygame.Surface((1200, 600))
    ui_state = user_interface.UIState(angle_val=-4.0)
    score = (0, 0)
    turn_rect = user_interface.draw_panel(
        screen, ui_state.angle_val, ui_state.speed_val, ui_state.turn_val, score,
    )[-1]
    event = pygame.event.Event(
        pygame.MOUSEBUTTONDOWN, pos=(turn_rect.right - 1, turn_rect.centery)
    )

    ui_state, _ = user_interface.handle_mouse_input(
        event, screen, ui_state, score, empty_board(1)
    )

    assert ui_state.turn_val == -1
    assert not ui_state.dragging_angle


def test_apply_throw_should_retain_perturbation_offset_and_chance(monkeypatch):
    throw = Throw(angle_deg=0.0, speed=2.0, turn=0, team=0)
    released_throw = Throw(angle_deg=0.2, speed=2.0, turn=0, team=0)
    monkeypatch.setattr(user_interface, "perturb_throw", lambda _: released_throw)
    ui_state = user_interface.UIState()

    states = user_interface._apply_throw(ui_state, empty_board(1), throw)

    assert states.num_stones(0)[0] == 1
    assert states.y[0, 0] == released_throw.y_val
    assert ui_state.last_perturbation_offset_deg == 0.2
    assert ui_state.last_perturbation_probability == expected_probability(0.2)


def test_undo_restores_sheet_and_released_throw_parameters(monkeypatch):
    pygame.font.init()
    screen = pygame.Surface((1200, 600))
    before_throw = guard_sheet_states()
    selected_throw = Throw(angle_deg=0.0, speed=2.1, turn=1, team=0)
    released_throw = Throw(angle_deg=0.2, speed=2.1, turn=-1, team=0)
    monkeypatch.setattr(user_interface, "perturb_throw", lambda _: released_throw)
    ui_state = user_interface.UIState()
    after_throw = user_interface._apply_throw(
        ui_state, before_throw, selected_throw
    )
    after_throw.x[0, 0] += 1.0

    undo_rect = user_interface.get_undo_button_rect(screen)
    undo_event = pygame.event.Event(
        pygame.MOUSEBUTTONDOWN, pos=undo_rect.center, button=1
    )
    ui_state, restored = user_interface.handle_mouse_input(
        undo_event, screen, ui_state, (0, 0), after_throw
    )

    assert restored == before_throw
    assert ui_state.angle_val == -released_throw.angle_deg
    assert ui_state.speed_val == released_throw.speed
    assert ui_state.turn_val == released_throw.turn
    assert ui_state.undo_history == []
    assert ui_state.bot_suggestions_stale


def test_bot_buttons_select_parameters_without_throwing_by_default():
    pygame.font.init()
    screen = pygame.Surface((1200, 600))
    score = (0, 0)
    states = empty_board(1)
    proposals = (
        Throw(angle_deg=-1.0, speed=2.1, turn=1, team=0),
        Throw(angle_deg=0.5, speed=2.2, turn=-1, team=0),
        Throw(angle_deg=1.5, speed=2.3, turn=1, team=0),
    )
    ui_state = user_interface.UIState(
        bot_throw=proposals[0],
        bot_throw_safe=proposals[1],
        bot_throw_v=proposals[2],
    )
    assert not ui_state.auto_throw

    rectangles = user_interface.draw_panel(
        screen,
        ui_state.angle_val,
        ui_state.speed_val,
        ui_state.turn_val,
        score,
        ui_state.bot_throw,
        ui_state.bot_throw_v,
        bot_throw_safe=ui_state.bot_throw_safe,
    )
    for button_index, proposal in zip((1, 2, 3), proposals):
        event = pygame.event.Event(
            pygame.MOUSEBUTTONDOWN, pos=rectangles[button_index].center, button=1
        )
        ui_state, states = user_interface.handle_mouse_input(
            event, screen, ui_state, score, states
        )
        selected = ui_state.to_next_throw(0)
        assert (selected.angle_deg, selected.speed, selected.turn) == (
            proposal.angle_deg,
            proposal.speed,
            proposal.turn,
        )
        assert ui_state.angle_val == -proposal.angle_deg
        assert states.x.shape[1] == 0
        assert ui_state.undo_history == []


def test_auto_throw_toggle_restores_one_click_bot_throw(monkeypatch):
    pygame.font.init()
    screen = pygame.Surface((1200, 600))
    score = (0, 0)
    proposal = Throw(angle_deg=1.0, speed=2.2, turn=-1, team=0)
    ui_state = user_interface.UIState(bot_throw_v=proposal)
    states = empty_board(1)
    monkeypatch.setattr(user_interface, "perturb_throw", lambda _: proposal)

    toggle_event = pygame.event.Event(
        pygame.MOUSEBUTTONDOWN,
        pos=user_interface.get_auto_throw_button_rect(screen).center,
        button=1,
    )
    ui_state, states = user_interface.handle_mouse_input(
        toggle_event, screen, ui_state, score, states
    )
    assert ui_state.auto_throw

    bot_nn_rect = user_interface.draw_panel(
        screen, ui_state.angle_val, ui_state.speed_val, ui_state.turn_val, score,
        bot_throw_v=ui_state.bot_throw_v,
    )[3]
    throw_event = pygame.event.Event(
        pygame.MOUSEBUTTONDOWN, pos=bot_nn_rect.center, button=1
    )
    ui_state, states = user_interface.handle_mouse_input(
        throw_event, screen, ui_state, score, states
    )

    assert states.num_stones(0)[0] == 1
    assert len(ui_state.undo_history) == 1
    assert ui_state.angle_val == -proposal.angle_deg


def expected_probability(angle_offset, speed_offset=0.0):
    return bot.DEFAULT_THROW_PERTURBATIONS.probability_of(angle_offset, speed_offset)


def test_apply_throw_should_retain_speed_perturbation_chance(monkeypatch):
    throw = Throw(angle_deg=0.0, speed=2.2, turn=0, team=0)
    released_throw = Throw(angle_deg=0.0, speed=2.22, turn=0, team=0)
    monkeypatch.setattr(user_interface, "perturb_throw", lambda _: released_throw)
    ui_state = user_interface.UIState()

    user_interface._apply_throw(ui_state, empty_board(1), throw)

    assert ui_state.last_perturbation_offset_deg == 0.0
    assert np.isclose(ui_state.last_perturbation_speed_offset, 0.02)
    assert ui_state.last_perturbation_probability == expected_probability(0.0, 0.02)


def test_apply_throw_should_retain_no_perturbation_chance(monkeypatch):
    throw = Throw(angle_deg=0.0, speed=2.0, turn=0, team=0)
    monkeypatch.setattr(user_interface, "perturb_throw", lambda _: throw)
    ui_state = user_interface.UIState()

    user_interface._apply_throw(ui_state, empty_board(1), throw)

    assert ui_state.last_perturbation_offset_deg == 0.0
    assert ui_state.last_perturbation_probability == expected_probability(0.0)
