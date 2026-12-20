import pygame

import demo
import user_interface
from state import Throw, add_new_stone, empty_board

STONES_PER_SIDE = demo.STONES_PER_SIDE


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
