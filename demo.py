import pygame
import time
import sys
import numpy as np
import constants
import bot
import copy
import curling_nn
import multiprocessing
import queue
import threading
import traceback
import json
from numba import set_num_threads
from pygame._sdl2.video import Window

from physics import run_to_next_collision_or_stop, run_until_stopping
from scoring import get_score
from data_generation import generate_random_sheet_state_for_turn
from presets import (
    demo_collisions_sheet_states,
    guard_sheet_states,
)
from state import add_new_stone, empty_board, take_sheet_states, Throw, SheetStates, Velocities
from self_play_policy import DEFAULT_ROBUST_TOP_FRACTION, safe_greedy_throw_policy
from throw_projection import run_throw_projection
from possible_throws import (
    GRID_SIZE as DEFAULT_HEATMAP_GRID_SIZE,
    PossibleThrowsWindow,
    compute_possible_throw_scores,
    select_best_throw_index_for_point,
    throw_for_candidate,
)

STONES_PER_SIDE = 5
DEMO_MAX_FRAME_TIME = 0.15
DEMO_SPEEDUP = 5
from user_interface import (
    render_sheet,
    render_ui,
    handle_mouse_input,
    get_new_nn_board_button_rect,
    get_preset_button_rects,
    get_undo_button_rect,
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


def _new_nn_start_state(rng):
    states = generate_random_sheet_state_for_turn(
        turn=constants.demo_start_turn, rng=rng
    )
    return run_until_stopping(sheet_states=states)


def _load_replay(path, game_index):
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata_json"]))
        num_games = int(archive["final_score"].shape[0])
        if game_index < 0 or game_index >= num_games:
            raise ValueError(f"replay game index must be in 0..{num_games - 1}")
        game = {name: np.array(archive[name][game_index], copy=True) for name in (
            "pre_x", "pre_y", "pre_velocity_v", "pre_velocity_theta",
            "pre_rotation_directions", "throws",
        )}
        for name in (
            "aimed_throws", "search_angles", "search_speeds", "search_curl",
            "search_exact", "search_weighted", "search_chosen", "release_score",
        ):
            if name in archive:
                game[name] = np.array(archive[name][game_index], copy=True)
        game["first_team"] = int(archive["first_team"][game_index])
        if "nll" in archive:
            game["nll"] = float(archive["nll"][game_index])
        game["final_score"] = float(archive["final_score"][game_index])
        game["game_index"] = int(archive["game_index"][game_index])
        game["model_team"] = int(metadata["model_team"])
    return metadata, game


def _replay_state(game, turn_index):
    return SheetStates(
        first_team=np.asarray([game["first_team"]], dtype=int),
        x=game["pre_x"][turn_index, :turn_index][None, :],
        y=game["pre_y"][turn_index, :turn_index][None, :],
        velocities=Velocities(
            v=game["pre_velocity_v"][turn_index, :turn_index][None, :],
            theta=game["pre_velocity_theta"][turn_index, :turn_index][None, :],
        ),
        rotation_directions=game["pre_rotation_directions"][turn_index, :turn_index][None, :],
    )


def _replay_throw(game, turn_index):
    angle_deg, speed, turn, _y_val, team = game["throws"][turn_index]
    return Throw(float(angle_deg), float(speed), int(turn), int(team))


def _print_replay_search(game, turn_index):
    if "search_chosen" not in game or game["search_chosen"][turn_index] < 0:
        return
    chosen = game["search_chosen"][turn_index]
    exact = game["search_exact"][turn_index]
    weighted = game["search_weighted"][turn_index]
    aim = game["aimed_throws"][turn_index]
    released = game["throws"][turn_index]
    best_exact = int(np.argmax(exact))
    best_weighted = int(np.nanargmax(weighted))
    release_score = (
        f", released {game['release_score'][turn_index]:+.4f}"
        if "release_score" in game else ""
    )

    def candidate(index):
        return (
            f"angle {-game['search_angles'][turn_index, index]:+.3f}°, "
            f"speed {game['search_speeds'][turn_index, index]:.4f} m/s, "
            f"curl {int(game['search_curl'][turn_index, index]):+d}"
        )

    print(
        f"Replay throw {turn_index + 1} (model team {game['model_team']}): "
        f"aim {candidate(chosen)}; release angle {-released[0]:+.3f}°, "
        f"speed {released[1]:.4f} m/s; "
        f"release offset angle {-(released[0] - aim[0]):+.3f}°, "
        f"speed {released[1] - aim[1]:+.4f} m/s\n"
        f"  Chosen: exact {exact[chosen]:+.4f}, weighted {weighted[chosen]:+.4f}"
        f"{release_score}\n"
        f"  Best exact: {exact[best_exact]:+.4f}, {candidate(best_exact)}\n"
        f"  Best weighted: {weighted[best_weighted]:+.4f}, {candidate(best_weighted)}"
    )


def _undo_replay_turn(ui_state):
    if not ui_state.undo_history:
        return None
    restored, undone_throw = ui_state.undo_history.pop()
    ui_state.angle_val = -undone_throw.angle_deg
    ui_state.speed_val = undone_throw.speed
    ui_state.turn_val = undone_throw.turn
    ui_state.bot_throw = None
    ui_state.bot_throw_safe = None
    ui_state.bot_throw_v = None
    ui_state.bot_v_score_probabilities = None
    ui_state.bot_v_score_team = None
    ui_state.bot_suggestions_stale = True
    ui_state.last_perturbation_offset_deg = None
    ui_state.last_perturbation_speed_offset = 0.0
    ui_state.last_perturbation_probability = None
    ui_state.throw_projection = None
    return restored


def _handle_replay_undo(event, screen, ui_state):
    if (
        event.type != pygame.MOUSEBUTTONDOWN
        or getattr(event, "button", 1) != 1
        or not ui_state.undo_history
        or not get_undo_button_rect(screen).collidepoint(event.pos)
    ):
        return None
    return _undo_replay_turn(ui_state)


def _replay_speed_button(surface, multiplier):
    rect = pygame.Rect(
        surface.get_width() - 285,
        surface.get_height() - PANEL_H + 20,
        70,
        40,
    )
    pygame.draw.rect(surface, (67, 74, 84), rect, border_radius=6)
    font = pygame.font.SysFont(None, 22)
    label = font.render(f"{multiplier}×", True, (245, 247, 250))
    surface.blit(label, label.get_rect(center=rect.center))
    return rect


def _advance_replay_frame(sheet_states, sim_seconds):
    """Advance through collisions until one replay frame's time budget is used."""
    remaining = float(sim_seconds)
    elapsed = 0.0
    current = copy.deepcopy(sheet_states)
    for _ in range(10000):
        if remaining <= 1e-12 or not current.is_any_stone_moving():
            break
        step_times, advanced = run_to_next_collision_or_stop(
            sheet_states=copy.deepcopy(current), max_frame_time=remaining
        )
        step_seconds = float(step_times[constants.ui_sim_index, 0])
        if not np.isfinite(step_seconds):
            step_seconds = remaining
        step_seconds = min(max(step_seconds, 0.0), remaining)
        if step_seconds <= 1e-12 and advanced == current:
            break
        current = advanced
        elapsed += step_seconds
        remaining -= step_seconds
    elapsed_by_sim = np.full((len(current.x), 1), elapsed, dtype=float)
    return elapsed_by_sim, current


def _has_visible_moving_stones(sheet_states, surface):
    sw, sh = surface.get_size()
    half_h = sh // 2
    half_w = constants.SHEET_W_M / 2
    scale = min(sw / half_w, half_h / constants.SHEET_H_M)
    ox = (sw - int(half_w * scale)) // 2
    visible_bottom = sh - PANEL_H
    x = sheet_states.x[constants.ui_sim_index]
    y = sheet_states.y[constants.ui_sim_index]
    speed = sheet_states.velocities.v[constants.ui_sim_index]
    for stone_index in np.flatnonzero(speed > 0):
        x_position = float(x[stone_index])
        y_position = float(y[stone_index])
        if 0 <= x_position <= half_w:
            x_offset, screen_oy = 0.0, 0
        elif half_w <= x_position <= constants.SHEET_W_M:
            x_offset, screen_oy = half_w, half_h
        else:
            continue
        screen_x = int((x_position - x_offset) * scale) + ox
        screen_y = int(y_position * scale) + screen_oy
        if 0 <= screen_x < sw and 0 <= screen_y < visible_bottom:
            return True
    return False


def _fast_forward_replay_if_offscreen(sheet_states, surface):
    if (
        not sheet_states.is_any_stone_moving()
        or _has_visible_moving_stones(sheet_states, surface)
    ):
        return sheet_states, False
    return run_until_stopping(sheet_states=copy.deepcopy(sheet_states)), True


def _run_bot_suggestions(
    sheet_states, team, v_network, v_normalizer, *, heatmap_grid_size: int | None
):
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
    if heatmap_grid_size is None:
        possible_throw_scores = None
    else:
        try:
            possible_throw_scores = compute_possible_throw_scores(
                sheet_states,
                team,
                v_network,
                v_normalizer,
                grid_size=heatmap_grid_size,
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


def _run_demo_throw_projection(sheet_states, throw):
    set_num_threads(1)
    return run_throw_projection(sheet_states, throw)


def _background_worker(connection, function):
    while True:
        try:
            args, kwargs = connection.recv()
        except EOFError:
            return
        try:
            result = function(*args, **kwargs)
        except Exception:  # noqa: BLE001 - report the worker traceback to the UI
            connection.send((False, traceback.format_exc()))
        else:
            connection.send((True, result))


class _BackgroundTask:
    def __init__(self, function):
        context = multiprocessing.get_context("spawn")
        self.connection, child_connection = context.Pipe()
        self.process = context.Process(
            target=_background_worker, args=(child_connection, function), daemon=True
        )
        self.process.start()
        child_connection.close()
        self.results = queue.SimpleQueue()
        self.busy = False

    def submit(self, *args, **kwargs):
        if self.busy:
            raise RuntimeError("background task is already running")
        self.busy = True
        threading.Thread(
            target=self._exchange, args=(args, kwargs), daemon=True
        ).start()

    def _exchange(self, args, kwargs):
        try:
            self.connection.send((args, kwargs))
            self.results.put(self.connection.recv())
        except Exception:  # noqa: BLE001 - report communication errors to the UI
            self.results.put((False, traceback.format_exc()))

    def poll(self):
        if not self.busy:
            return None
        try:
            success, result = self.results.get_nowait()
        except queue.Empty:
            if not self.process.is_alive():
                raise RuntimeError("background worker exited unexpectedly")
            return None
        self.busy = False
        if not success:
            raise RuntimeError(f"background worker failed:\n{result}")
        return result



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
    parser.add_argument(
        "--replay",
        type=str,
        help="Open a replay archive and step through its actual throws",
    )
    parser.add_argument(
        "--replay-game",
        type=int,
        default=0,
        help="Zero-based index in the replay archive",
    )
    args = parser.parse_args()

    replay_metadata = replay_game = None
    if args.replay:
        replay_metadata, replay_game = _load_replay(args.replay, args.replay_game)

    pygame.init()
    monitor_size_multiplier = 0.7 if args.small else 1.8
    window_width = 1800 * monitor_size_multiplier
    window_height = window_width / 2 + PANEL_H
    screen = pygame.display.set_mode((window_width, window_height), pygame.RESIZABLE)
    possible_throws_window = PossibleThrowsWindow()
    start_state_seeds = np.random.SeedSequence()

    def new_nn_start_state():
        seed = start_state_seeds.spawn(1)[0]
        return _new_nn_start_state(np.random.default_rng(seed))

    previous_sheet_states = (
        _replay_state(replay_game, 0) if replay_game is not None else new_nn_start_state()
    )
    timestep = 0.1

    ui_state = UIState()
    checkpoint_path = (
        replay_metadata["model_checkpoint"]
        if replay_metadata is not None
        else "weights/self_play/2026-12-20_selfplay_2k_adaptive_replay_v1/checkpoints/m_50.npz"
    )
    v_network, v_normalizer = curling_nn.load_v_weights(checkpoint_path)
    if replay_metadata is not None:
        nll_text = f" · NLL {replay_game['nll']:.2f}" if "nll" in replay_game else ""
        pygame.display.set_caption(
            f"Curling replay · game {replay_game['game_index']} · "
            f"recorded model score {replay_game['final_score']:+.0f}{nll_text}"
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
    replay_controls_turn = -1
    replay_max_stones = int(replay_metadata["max_stones"]) if replay_metadata else 0
    replay_speed_multiplier = 5
    suggestion_task = _BackgroundTask(_run_bot_suggestions)
    projection_task = _BackgroundTask(_run_demo_throw_projection)
    board_revision = 0
    suggestion_revision = None
    completed_suggestion_revision = None
    projection_request = None
    maximize_on_first_frame = not args.small

    while True:
        start_time = time.time()
        score = get_score(previous_sheet_states)[0]
        next_sheet_states = previous_sheet_states
        replay_throw_rect = pygame.Rect(
            20, screen.get_height() - PANEL_H + 20, 95, 40
        )

        for event in pygame.event.get():
            if _should_quit(event):
                _quit_demo()
            if replay_game is not None:
                restored = _handle_replay_undo(event, screen, ui_state)
                if restored is not None:
                    next_sheet_states = restored
                    possible_throws_window.set_scores(None)
                    has_state_changed = True
                    break
            if (
                replay_game is not None
                and event.type == pygame.MOUSEBUTTONDOWN
                and getattr(event, "button", 1) == 1
                and pygame.Rect(
                    screen.get_width() - 285,
                    screen.get_height() - PANEL_H + 20,
                    70,
                    40,
                ).collidepoint(event.pos)
            ):
                replay_speed_multiplier = 5 if replay_speed_multiplier == 1 else 1
                ui_state.bot_suggestions_stale = True
                possible_throws_window.set_scores(None)
                continue
            if (
                replay_game is not None
                and event.type == pygame.MOUSEBUTTONDOWN
                and getattr(event, "button", 1) == 1
                and replay_throw_rect.collidepoint(event.pos)
                and not next_sheet_states.is_any_stone_moving()
            ):
                turn_index = int(next_sheet_states.x.shape[1])
                if turn_index < replay_max_stones:
                    # Start from the recorded board and apply the sampled
                    # release without perturbing it a second time.
                    next_sheet_states = _replay_state(replay_game, turn_index)
                    actual_throw = _replay_throw(replay_game, turn_index)
                    ui_state.undo_history.append(
                        (copy.deepcopy(next_sheet_states), actual_throw)
                    )
                    next_sheet_states = add_new_stone(
                        next_sheet_states, actual_throw
                    )
                    ui_state.last_perturbation_offset_deg = None
                    ui_state.last_perturbation_speed_offset = 0.0
                    ui_state.last_perturbation_probability = None
                    possible_throws_window.set_scores(None)
                    ui_state.throw_projection = None
                    has_state_changed = True
                break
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
            before_event = next_sheet_states
            ui_state, next_sheet_states = handle_mouse_input(
                event,
                screen,
                ui_state,
                score,
                next_sheet_states,
                preset_states=(demo_collisions_sheet_states,),
                reset_state_factory=new_nn_start_state,
            )
            if not (next_sheet_states == before_event) or ui_state.bot_suggestions_stale:
                ui_state.bot_suggestions_stale = True
                ui_state.bot_throw = None
                ui_state.bot_throw_safe = None
                ui_state.bot_throw_v = None
                ui_state.bot_v_score_probabilities = None
                ui_state.bot_v_score_team = None
                possible_throws_window.set_scores(None)
            if (
                next_sheet_states.is_any_stone_moving()
                and not previous_sheet_states.is_any_stone_moving()
            ):
                possible_throws_window.set_scores(None)
                break

        if replay_game is not None:
            next_sheet_states, fast_forwarded = _fast_forward_replay_if_offscreen(
                next_sheet_states, screen
            )
            if fast_forwarded:
                has_state_changed = True

        if replay_game is not None:
            replay_turn = min(int(next_sheet_states.x.shape[1]), replay_max_stones)
            if replay_turn != replay_controls_turn:
                if replay_turn < replay_max_stones:
                    actual_throw = _replay_throw(replay_game, replay_turn)
                    ui_state.angle_val = -actual_throw.angle_deg
                    ui_state.speed_val = actual_throw.speed
                    ui_state.turn_val = actual_throw.turn
                    _print_replay_search(replay_game, replay_turn)
                replay_controls_turn = replay_turn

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

        if (
            has_state_changed
            or ui_state.bot_suggestions_stale
            or not (next_sheet_states == previous_sheet_states)
        ):
            board_revision += 1
            ui_state.bot_suggestions_stale = False
            ui_state.bot_throw = None
            ui_state.bot_throw_safe = None
            ui_state.bot_throw_v = None
            ui_state.bot_v_score_probabilities = None
            ui_state.bot_v_score_team = None
            possible_throws_window.set_scores(None)

        next_team_to_play = int(
            next_sheet_states.team_with_fewer_stones()[constants.ui_sim_index]
        )
        projection_sheet = None
        throw = None
        if next_sheet_states.is_any_stone_moving():
            ui_state.throw_projection = None
        elif ui_state.dragging_angle or ui_state.dragging_speed:
            ui_state.throw_projection = None
        else:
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
                ui_state.throw_projection = None

        render_sheet(
            screen,
            next_sheet_states.get_sheet(constants.ui_sim_index),
            projection=ui_state.throw_projection,
        )
        displayed_score = get_score(next_sheet_states)[0]
        render_ui(
            screen,
            ui_state,
            displayed_score,
            next_team_to_play,
            hammer_team=1 - int(next_sheet_states.first_team[constants.ui_sim_index]),
            stones_left=tuple(
                STONES_PER_SIDE
                - int(next_sheet_states.num_stones(team)[constants.ui_sim_index])
                for team in (0, 1)
            ),
        )
        if replay_game is not None:
            _replay_speed_button(screen, replay_speed_multiplier)
        pygame.display.flip()
        possible_throws_window.present(
            angle_deg=ui_state.angle_val,
            speed=ui_state.speed_val,
            turn=ui_state.turn_val,
        )
        if maximize_on_first_frame:
            Window.from_display_module().maximize()
            maximize_on_first_frame = False

        projection_result = projection_task.poll()
        if projection_result is not None and projection_sheet is not None:
            requested_sheet, requested_signature = projection_request
            if requested_sheet == projection_sheet and requested_signature == throw_signature:
                ui_state.throw_projection = projection_result
                projection_source_sheet = requested_sheet
                projection_throw_signature = requested_signature
        if (
            projection_sheet is not None
            and ui_state.throw_projection is None
            and not projection_task.busy
        ):
            projection_request = (copy.deepcopy(projection_sheet), throw_signature)
            projection_task.submit(projection_request[0], throw)

        suggestion_result = suggestion_task.poll()
        if (
            suggestion_result is not None
            and suggestion_revision == board_revision
            and not next_sheet_states.is_any_stone_moving()
        ):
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
            ) = suggestion_result
            completed_suggestion_revision = board_revision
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
            ui_state.select_throw(bot_throw_v if bot_throw_v is not None else bot_throw)
            possible_throws_window.set_scores(possible_throw_scores)

        if (
            not next_sheet_states.is_any_stone_moving()
            and completed_suggestion_revision != board_revision
            and not suggestion_task.busy
        ):
            suggestion_revision = board_revision
            suggestion_task.submit(
                copy.deepcopy(next_sheet_states),
                next_team_to_play,
                v_network,
                v_normalizer,
                heatmap_grid_size=(
                    None
                    if replay_game is not None and replay_speed_multiplier == 5
                    else DEFAULT_HEATMAP_GRID_SIZE
                ),
            )

        max_frame_time = DEMO_MAX_FRAME_TIME
        rendered_sheet_states = next_sheet_states
        frame_sim_multiplier = (
            replay_speed_multiplier if replay_game is not None else 1
        )
        sim_frame_budget = max_frame_time * frame_sim_multiplier
        if (
            replay_game is not None
            and frame_sim_multiplier > 1
            and next_sheet_states.is_any_stone_moving()
        ):
            actual_timesteps, next_sheet_states = _advance_replay_frame(
                next_sheet_states, sim_frame_budget
            )
        elif next_sheet_states.is_any_stone_moving():
            actual_timesteps, next_sheet_states = run_to_next_collision_or_stop(
                sheet_states=copy.deepcopy(next_sheet_states),
                max_frame_time=sim_frame_budget,
            )
        else:
            actual_timesteps = np.full((next_sheet_states.x.shape[0], 1), np.inf)
        has_state_changed = not (rendered_sheet_states == next_sheet_states)
        previous_sheet_states = next_sheet_states

        # Waiting code below
        actual_timesteps = np.where(
            actual_timesteps == np.inf, sim_frame_budget, actual_timesteps
        )
        end_time = time.time()
        actual_time_ms = (end_time - start_time) * 1000
        if replay_game is not None:
            intended_frame_time = int(DEMO_MAX_FRAME_TIME * 1000) // DEMO_SPEEDUP
        else:
            intended_frame_time = (
                int(actual_timesteps[constants.ui_sim_index].item() * 1000)
                // DEMO_SPEEDUP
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
