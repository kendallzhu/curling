import numpy as np
import pygame

import bot
import user_interface
from state import Throw, empty_board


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
    assert np.isclose(ui_state.to_next_throw(0).y_val, 2.5 + 9 * np.tan(np.deg2rad(2)))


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
