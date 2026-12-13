import pygame
import time
import sys
import numpy as np
import constants
import bot
import copy
import curling_nn
import threading

from physics import run_to_next_collision_or_stop
from scoring import get_score
from data_generation import generate_random_sheet_state_for_turn
from presets import (
    demo_collisions_sheet_states,
    guard_sheet_states,
)
from state import empty_board, take_sheet_states
from self_play_policy import DEFAULT_ROBUST_TOP_FRACTION, safe_greedy_throw_policy
from throw_projection import run_throw_projection
from possible_throws import (
    PossibleThrowsWindow,
    compute_possible_throw_scores,
    select_best_throw_index_for_point,
    throw_for_candidate,
)

STONES_PER_SIDE = 5
from user_interface import (
    render_sheet,
    render_ui,
    handle_mouse_input,
    get_new_nn_board_button_rect,
    get_preset_button_rects,
    PANEL_H,
    screen_to_sheet_coordinates,
    UIState,
)


def _should_quit(event) -> bool:
    return event.type in (pygame.QUIT, pygame.WINDOWCLOSE) or (
        event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
    )


def _quit_demo() -> None:
    pygame.quit()
    sys.exit(0)


def _run_bot_suggestions(sheet_states, team, v_network, v_normalizer):
    bot_throw, bot_exact_score, bot_weighted_score = bot.get_throw_grid_search(
        sheet_states, team
    )
    safe_greedy_policy = safe_greedy_throw_policy(
        bot.ThrowsGridSearcher(num_angles=20, num_speeds=20),
        max_stones=2 * STONES_PER_SIDE,
        perturbations=bot.DEFAULT_THROW_PERTURBATIONS,
        robust_top_fraction=DEFAULT_ROBUST_TOP_FRACTION,
    )
    bot_throw_safe = safe_greedy_policy(sheet_states, team).get_throw(0)
    bot_throw_v, bot_v_exact_score, bot_v_weighted_score = None, None, None
    bot_v_score_probabilities = None
    stones_on_board = int(sheet_states.num_stones(0)[0] + sheet_states.num_stones(1)[0])
    is_last_throw = stones_on_board >= v_network.num_stones - 1
    if not is_last_throw:  # model is not trained on the final throw
        try:
            bot_throw_v, bot_v_exact_score, bot_v_weighted_score = bot.get_throw_v_argmax(
                sheet_states,
                team,
                neural_network=v_network,
                normalizer=v_normalizer,
            )
        except Exception as exc:  # noqa: BLE001 - keep the demo usable without NN
            print(f"Bot NN throw search failed: {exc}")
        else:
            try:
                bot_v_score_probabilities = bot.predict_score_distribution_after_throw(
                    sheet_states,
                    bot_throw_v,
                    neural_network=v_network,
                    normalizer=v_normalizer,
                )
            except Exception as exc:  # noqa: BLE001 - report missing forecast
                print(f"Bot NN score forecast failed: {exc}")
    try:
        possible_throw_scores = compute_possible_throw_scores(
            sheet_states,
            team,
            v_network,
            v_normalizer,
        )
    except Exception as exc:  # noqa: BLE001 - keep the demo usable without heatmaps
        print(f"Possible-throw heatmap calculation failed: {exc}")
        possible_throw_scores = None
    return (
        bot_throw,
        bot_exact_score,
        bot_weighted_score,
        bot_throw_v,
        bot_v_exact_score,
        bot_v_weighted_score,
        bot_v_score_probabilities,
        bot_throw_safe,
        possible_throw_scores,
    )


def _compute_bot_suggestions_interruptibly(
    sheet_states, team, v_network, v_normalizer
):
    """Run bot search off the UI thread so quit events are still handled."""
    result = {}
    error = {}
    pending_events = []

    def worker():
        try:
            result["value"] = _run_bot_suggestions(
                sheet_states, team, v_network, v_normalizer
            )
        except Exception as exc:  # noqa: BLE001 - surface to main thread
            error["exc"] = exc

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    while thread.is_alive():
        for event in pygame.event.get():
            if _should_quit(event):
                _quit_demo()
            pending_events.append(event)
        pygame.event.pump()
        pygame.time.wait(50)
    for event in pending_events:
        pygame.event.post(event)
    if error:
        raise error["exc"]
    return result["value"]



class LagTracker:
    def __init__(self):
        self.last_print_time = time.time()
        self.total_lag = 0.0
        self.frame_count = 0
        self.total_intended_frame_time = 0.0
        self.print_interval_seconds = 5.0

    def add_lag(self, *, lag_ms: float, intended_frame_time_ms: int) -> None:
        self.total_lag += lag_ms
        self.frame_count += 1
        self.total_intended_frame_time += intended_frame_time_ms

    def maybe_print(self) -> None:
        current_time = time.time()
        if current_time - self.last_print_time < self.print_interval_seconds:
            return
        if self.frame_count > 0:
            avg_lag = self.total_lag / self.frame_count
            avg_intended_frame_time = self.total_intended_frame_time / self.frame_count
            print(
                f"Average lag: {avg_lag:.2f} ms over {self.frame_count} frames (average intended frame time: {avg_intended_frame_time:.2f} ms)"
            )
        self.last_print_time = current_time
        self.total_lag = 0.0
        self.frame_count = 0
        self.total_intended_frame_time = 0.0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Curling simulator demo")
    parser.add_argument(
        "--small",
        action="store_true",
        help="Use a smaller window that fits a standard laptop display",
    )
    args = parser.parse_args()

    pygame.init()
    monitor_size_multiplier = 0.7 if args.small else 1.8
    window_width = 1800 * monitor_size_multiplier
    window_height = window_width / 2 + PANEL_H
    screen = pygame.display.set_mode((window_width, window_height), pygame.RESIZABLE)
    possible_throws_window = PossibleThrowsWindow()
    start_state_seeds = np.random.SeedSequence()

    def new_nn_start_state():
        seed = start_state_seeds.spawn(1)[0]
        return generate_random_sheet_state_for_turn(
            turn=constants.demo_start_turn, rng=np.random.default_rng(seed)
        )

    previous_sheet_states = new_nn_start_state()  # guard_sheet_states()  # empty_board(1)
    timestep = 0.1

    ui_state = UIState()
    v_network, v_normalizer = curling_nn.load_v_weights(
        "weights/self_play/back_to_beginning_sgreedy_v5_temp0p1/checkpoints/m_60.npz"
    )

    next_team_to_play = int(
        previous_sheet_states.team_with_fewer_stones()[constants.ui_sim_index]
    )

    ui_state.bot_throw = None
    ui_state.bot_throw_safe = None
    ui_state.bot_throw_v = None
    ui_state.bot_v_score_probabilities = None
    ui_state.bot_v_score_team = None
    ui_state.bot_suggestions_stale = False

    lag_tracker = LagTracker()
    has_state_changed = True
    projection_source_sheet = None
    projection_throw_signature = None

    while True:
        start_time = time.time()
        score = get_score(previous_sheet_states)[0]
        next_sheet_states = previous_sheet_states

        for event in pygame.event.get():
            if _should_quit(event):
                _quit_demo()
            if event.type == pygame.WINDOWFOCUSLOST:
                possible_throws_window.cancel_arrow_repeat()
            if event.type == pygame.KEYUP:
                possible_throws_window.release_navigation_key(event.key)
                continue
            if event.type == pygame.KEYDOWN and event.key in (
                pygame.K_LEFT,
                pygame.K_RIGHT,
                pygame.K_UP,
                pygame.K_DOWN,
                pygame.K_SPACE,
            ):
                selection = possible_throws_window.handle_navigation_key(
                    event.key,
                    (
                        ui_state.angle_val,
                        ui_state.speed_val,
                        ui_state.turn_val,
                    ),
                    now=time.monotonic(),
                )
                if selection is not None:
                    (
                        ui_state.angle_val,
                        ui_state.speed_val,
                        ui_state.turn_val,
                    ) = selection
                    ui_state.throw_projection = None
                continue
            if possible_throws_window.owns_event(event):
                selection = possible_throws_window.handle_event(
                    event,
                    (
                        ui_state.angle_val,
                        ui_state.speed_val,
                        ui_state.turn_val,
                    ),
                )
                if selection is not None:
                    (
                        ui_state.angle_val,
                        ui_state.speed_val,
                        ui_state.turn_val,
                    ) = selection
                    ui_state.throw_projection = None
                continue
            if (
                event.type == pygame.MOUSEBUTTONDOWN
                and getattr(event, "button", 1) == 1
                and possible_throws_window.scores is not None
                and not next_sheet_states.is_any_stone_moving()
            ):
                preset_controls = (
                    *get_preset_button_rects(),
                    get_new_nn_board_button_rect(),
                )
                if not any(rect.collidepoint(event.pos) for rect in preset_controls):
                    board_point = screen_to_sheet_coordinates(screen, event.pos)
                    if board_point is not None:
                        board_for_selection = take_sheet_states(
                            next_sheet_states,
                            np.array([constants.ui_sim_index]),
                        )
                        try:
                            selected_index = select_best_throw_index_for_point(
                                board_for_selection,
                                possible_throws_window.scores,
                                board_point,
                                ui_state.angle_val,
                                ui_state.speed_val,
                            )
                            selected_throw = throw_for_candidate(
                                possible_throws_window.scores, selected_index
                            )
                        except Exception as exc:  # noqa: BLE001 - keep the demo usable
                            print(f"Board-point throw selection failed: {exc}")
                        else:
                            ui_state.angle_val = -selected_throw.angle_deg
                            ui_state.speed_val = selected_throw.speed
                            ui_state.turn_val = selected_throw.turn
                            ui_state.throw_projection = (
                                possible_throws_window.scores.trajectories
                                .projection_for(selected_index)
                            )
                            projection_source_sheet = copy.deepcopy(
                                board_for_selection
                            )
                            projection_throw_signature = (
                                selected_throw.angle_deg,
                                selected_throw.speed,
                                selected_throw.turn,
                                selected_throw.y_val,
                                selected_throw.team,
                            )
                            continue
            ui_state, next_sheet_states = handle_mouse_input(
                event,
                screen,
                ui_state,
                score,
                previous_sheet_states,
                preset_states=(demo_collisions_sheet_states,),
                reset_state_factory=new_nn_start_state,
            )
            if (
                next_sheet_states.is_any_stone_moving()
                and not previous_sheet_states.is_any_stone_moving()
            ):
                possible_throws_window.set_scores(None)
                break

        repeated_selection = possible_throws_window.repeat_arrow_if_due(
            (ui_state.angle_val, ui_state.speed_val, ui_state.turn_val),
            now=time.monotonic(),
        )
        if repeated_selection is not None:
            (
                ui_state.angle_val,
                ui_state.speed_val,
                ui_state.turn_val,
            ) = repeated_selection
            ui_state.throw_projection = None

        if next_sheet_states.is_any_stone_moving():
            ui_state.throw_projection = None
        elif ui_state.dragging_angle or ui_state.dragging_speed:
            ui_state.throw_projection = None
        else:
            next_team_to_play = int(
                next_sheet_states.team_with_fewer_stones()[constants.ui_sim_index]
            )
            projection_sheet = take_sheet_states(
                next_sheet_states, np.array([constants.ui_sim_index])
            )
            throw = ui_state.to_next_throw(next_team_to_play)
            throw_signature = (
                throw.angle_deg,
                throw.speed,
                throw.turn,
                throw.y_val,
                throw.team,
            )
            board_is_unchanged = (
                projection_source_sheet is not None
                and projection_sheet == projection_source_sheet
            )
            if (
                ui_state.throw_projection is None
                or throw_signature != projection_throw_signature
                or not board_is_unchanged
            ):
                ui_state.throw_projection = run_throw_projection(
                    projection_sheet, throw
                )
                projection_source_sheet = copy.deepcopy(projection_sheet)
                projection_throw_signature = throw_signature

        render_sheet(
            screen,
            next_sheet_states.get_sheet(constants.ui_sim_index),
            projection=ui_state.throw_projection,
        )
        render_ui(
            screen,
            ui_state,
            score,
            next_team_to_play,
            hammer_team=1 - int(previous_sheet_states.first_team[constants.ui_sim_index]),
            stones_left=tuple(
                STONES_PER_SIDE
                - int(previous_sheet_states.num_stones(team)[constants.ui_sim_index])
                for team in (0, 1)
            ),
        )
        if (
            has_state_changed or ui_state.bot_suggestions_stale
        ) and not next_sheet_states.is_any_stone_moving():
            ui_state.bot_suggestions_stale = False
            next_team_to_play = int(
                next_sheet_states.team_with_fewer_stones()[constants.ui_sim_index]
            )
            possible_throws_window.set_scores(None)
            possible_throws_window.present(
                angle_deg=ui_state.angle_val,
                speed=ui_state.speed_val,
                turn=ui_state.turn_val,
            )
            pygame.display.flip()
            (
                bot_throw,
                bot_exact_score,
                bot_weighted_score,
                bot_throw_v,
                bot_v_exact_score,
                bot_v_weighted_score,
                bot_v_score_probabilities,
                bot_throw_safe,
                possible_throw_scores,
            ) = _compute_bot_suggestions_interruptibly(
                next_sheet_states,
                next_team_to_play,
                v_network,
                v_normalizer,
            )
            print("Bot chosen throw:", bot_throw)
            print(
                f"Bot exact score: {bot_exact_score}, weighted average score: {bot_weighted_score}"
            )
            ui_state.bot_throw = bot_throw
            ui_state.bot_throw_safe = bot_throw_safe

            print("Bot V chosen throw:", bot_throw_v)
            if bot_v_exact_score is not None:
                print(
                    f"Bot V exact score: {bot_v_exact_score}, weighted average score: {bot_v_weighted_score}"
                )
            ui_state.bot_throw_v = bot_throw_v
            ui_state.bot_v_score_probabilities = bot_v_score_probabilities
            ui_state.bot_v_score_team = (
                bot_throw_v.team
                if bot_throw_v is not None and bot_v_score_probabilities is not None
                else None
            )
            possible_throws_window.set_scores(possible_throw_scores)

        pygame.display.flip()
        possible_throws_window.present(
            angle_deg=ui_state.angle_val,
            speed=ui_state.speed_val,
            turn=ui_state.turn_val,
        )

        max_frame_time = 0.15
        actual_timesteps, next_sheet_states = run_to_next_collision_or_stop(
            sheet_states=copy.deepcopy(next_sheet_states), max_frame_time=max_frame_time
        )
        has_state_changed = not (previous_sheet_states == next_sheet_states)
        previous_sheet_states = next_sheet_states

        # Waiting code below
        actual_timesteps = np.where(
            actual_timesteps == np.inf, max_frame_time, actual_timesteps
        )
        end_time = time.time()
        actual_time_ms = (end_time - start_time) * 1000
        speedup = 5
        intended_frame_time = (
            int(actual_timesteps[constants.ui_sim_index].item() * 1000) // speedup
        )
        if actual_time_ms > intended_frame_time:
            lag_tracker.add_lag(
                lag_ms=actual_time_ms - intended_frame_time,
                intended_frame_time_ms=intended_frame_time,
            )
        # lag_tracker.maybe_print()
        wait_time = max(0, intended_frame_time - actual_time_ms)
        pygame.time.wait(int(wait_time))

    pygame.quit()
