import copy
import math
import numpy as np
import pygame
from dataclasses import dataclass, field

from constants import (
    starting_release_point,
    center_of_target_house,
    house_button_radius,
    ui_sim_index,
    demo_start_turn,
    SHEET_W_M,
    SHEET_H_M,
    NOT_IN_PLAY_X,
    STONE_RADIUS_M,
    ROTATION_RATE,
    min_release_angle,
    max_release_angle,
    min_release_speed,
    max_release_speed,
)
from state import (
    Throw,
    StoneState,
    SheetState,
    SheetStates,
    empty_board,
    add_new_stone,
)
from bot import DEFAULT_THROW_PERTURBATIONS, perturb_throw

PANEL_H = 80  # pixels of control panel below the sheet
SLIDER_BAR_HEIGHT = 10
SLIDER_BAR_OFFSET = 5
KNOB_CLICK_RADIUS = 12
TEAM_0_COLOR = (200, 50, 50) # Red
TEAM_1_COLOR = (200, 200, 20) # Yellow
TIED_SCORE_COLOR = (190, 185, 110)


def _score_probability_bar_color(score_value, throwing_team):
    if score_value == 0:
        return TIED_SCORE_COLOR
    winning_team = throwing_team if score_value > 0 else 1 - throwing_team
    return TEAM_0_COLOR if winning_team == 0 else TEAM_1_COLOR

TURN_LABELS = {1: "Clockwise", -1: "Counter", 0: "No Spin"}
TURN_COLOURS = {1: (160, 80, 80), -1: (80, 80, 160), 0: (80, 80, 80)}


def _draw_dashed_path(surface, points, color, *, dash_length=12, gap_length=8):
    drawing_dash = True
    pattern_remaining = dash_length
    for first, second in zip(points, points[1:]):
        x1, y1 = first
        x2, y2 = second
        dx, dy = x2 - x1, y2 - y1
        segment_length = math.hypot(dx, dy)
        if segment_length <= 0:
            continue
        travelled = 0.0
        while travelled < segment_length:
            step = min(pattern_remaining, segment_length - travelled)
            if drawing_dash and step > 0:
                start_t = travelled / segment_length
                end_t = (travelled + step) / segment_length
                pygame.draw.line(
                    surface,
                    color,
                    (round(x1 + start_t * dx), round(y1 + start_t * dy)),
                    (round(x1 + end_t * dx), round(y1 + end_t * dy)),
                    2,
                )
            travelled += step
            pattern_remaining -= step
            if pattern_remaining <= 1e-9:
                drawing_dash = not drawing_dash
                pattern_remaining = dash_length if drawing_dash else gap_length


def normalize(value, min, max):
    return (value - min) / (max - min)


def denormalize(normalized, min, max):
    return min + normalized * (max - min)


@dataclass
class UIState:
    angle_val: float = 0.0
    speed_val: float = 2.13
    turn_val: int = 1
    dragging_angle: bool = False
    dragging_speed: bool = False
    bot_throw: Throw | None = None
    bot_throw_safe: Throw | None = None
    bot_throw_v: Throw | None = None
    bot_v_score_probabilities: np.ndarray | None = None
    bot_v_score_team: int | None = None
    bot_suggestions_stale: bool = False
    auto_throw: bool = False
    last_perturbation_offset_deg: float | None = None
    last_perturbation_speed_offset: float = 0.0
    last_perturbation_probability: float | None = None
    throw_projection: object | None = None
    undo_history: list[tuple[SheetStates, Throw]] = field(default_factory=list)

    def to_next_throw(self, team: int) -> Throw:
        return Throw(
            angle_deg=-self.angle_val,
            speed=self.speed_val,
            turn=self.turn_val,
            team=team,
        )

    def select_throw(self, throw: Throw) -> None:
        self.angle_val = -throw.angle_deg
        self.speed_val = throw.speed
        self.turn_val = throw.turn
        self.last_perturbation_offset_deg = None
        self.last_perturbation_speed_offset = 0.0
        self.last_perturbation_probability = None


def render_sheet(surface: pygame.Surface, state: SheetState, projection=None) -> None:
    sw, sh = surface.get_size()
    half_h = sh // 2
    scale = min(sw / (SHEET_W_M / 2), half_h / SHEET_H_M)

    def draw_half(x_offset_m: float, screen_oy: int) -> None:
        ox = (sw - int((SHEET_W_M / 2) * scale)) // 2
        oy = screen_oy
        mid_y = oy + int(SHEET_H_M * scale) // 2
        half_w = SHEET_W_M / 2

        def to_px(x_m, y_m):
            return int((x_m - x_offset_m) * scale) + ox, int(y_m * scale) + oy

        # Sheet
        pygame.draw.rect(
            surface,
            (200, 220, 255),
            (ox, oy, int(half_w * scale), int(SHEET_H_M * scale)),
        )

        # Hog lines
        for x_m in (10.0, 35.0):
            if x_offset_m <= x_m <= x_offset_m + half_w:
                x_px = ox + int((x_m - x_offset_m) * scale)
                pygame.draw.line(
                    surface,
                    (220, 60, 60),
                    (x_px, oy),
                    (x_px, oy + int(SHEET_H_M * scale)),
                    2,
                )

        # Houses
        for tee_x in (5.0, center_of_target_house):
            if x_offset_m <= tee_x <= x_offset_m + half_w:
                tee_px = ox + int((tee_x - x_offset_m) * scale)
                for radius_m, colour in [
                    (1.83, (60, 100, 220)),
                    (1.22, (255, 255, 255)),
                    (0.61, (220, 80, 80)),
                    (house_button_radius, (255, 255, 255)),
                ]:
                    pygame.draw.circle(
                        surface, colour, (tee_px, mid_y), int(radius_m * scale)
                    )
                pygame.draw.line(
                    surface,
                    (60, 60, 220),
                    (tee_px, oy),
                    (tee_px, oy + int(SHEET_H_M * scale)),
                    1,
                )

        if projection is not None:
            sheet_rect = pygame.Rect(
                ox, oy, int(half_w * scale), int(SHEET_H_M * scale)
            )
            previous_clip = surface.get_clip()
            surface.set_clip(sheet_rect)

            def clip_segment_to_half(first, second):
                x1, y1 = first
                x2, y2 = second
                dx = x2 - x1
                if dx == 0:
                    if x_offset_m <= x1 <= x_offset_m + half_w:
                        return first, second
                    return None
                t1 = (x_offset_m - x1) / dx
                t2 = (x_offset_m + half_w - x1) / dx
                start_t = max(0.0, min(t1, t2))
                end_t = min(1.0, max(t1, t2))
                if start_t > end_t:
                    return None
                return (
                    (x1 + start_t * dx, y1 + start_t * (y2 - y1)),
                    (x1 + end_t * dx, y1 + end_t * (y2 - y1)),
                )

            for path in projection.paths:
                line_color = TEAM_0_COLOR if path.team == 0 else TEAM_1_COLOR
                _draw_dashed_path(
                    surface,
                    [to_px(*point) for point in path.line_points],
                    line_color,
                )

            surface.set_clip(previous_clip)

        # Stones
        r = max(2, int(STONE_RADIUS_M * scale))
        for stone in state.stones:
            x, y, d, team = stone.x, stone.y, stone.rotation_direction, stone.team
            if x == NOT_IN_PLAY_X:
                continue
            assert team == 0 or team == 1
            color = TEAM_0_COLOR if team == 0 else TEAM_1_COLOR
            if x_offset_m <= x <= x_offset_m + half_w:
                cx, cy = to_px(float(x), float(y))
                pygame.draw.circle(surface, color, (cx, cy), r)
                pygame.draw.circle(surface, (80, 80, 80), (cx, cy), r, max(1, r // 3))

                angle = d * ROTATION_RATE * x
                hx2 = cx + int(math.cos(angle) * r * 1)
                hy2 = cy + int(math.sin(angle) * r * 1)
                hx1 = cx - int(math.cos(angle) * r * 0.3)
                hy1 = cy - int(math.sin(angle) * r * 0.3)
                pygame.draw.line(
                    surface, (60, 60, 60), (hx1, hy1), (hx2, hy2), max(2, r // 3)
                )

        if projection is not None:
            sheet_rect = pygame.Rect(
                ox, oy, int(half_w * scale), int(SHEET_H_M * scale)
            )
            previous_clip = surface.get_clip()
            surface.set_clip(sheet_rect)
            for collision in projection.collisions:
                clipped_centers = clip_segment_to_half(
                    collision.first_center, collision.second_center
                )
                if clipped_centers is not None:
                    first_px = to_px(*clipped_centers[0])
                    second_px = to_px(*clipped_centers[1])
                    pygame.draw.line(
                        surface, (245, 245, 245), first_px, second_px, 5
                    )
                    pygame.draw.line(
                        surface, (25, 25, 25), first_px, second_px, 3
                    )
                x_m, y_m = collision.contact_point
                if x_offset_m <= x_m <= x_offset_m + half_w:
                    contact_px = to_px(x_m, y_m)
                    arm = max(3, int(scale * 0.07))
                    for color, width in (((245, 245, 245), 5), ((15, 15, 15), 3)):
                        pygame.draw.line(
                            surface,
                            color,
                            (contact_px[0] - arm, contact_px[1] - arm),
                            (contact_px[0] + arm, contact_px[1] + arm),
                            width,
                        )
                        pygame.draw.line(
                            surface,
                            color,
                            (contact_px[0] - arm, contact_px[1] + arm),
                            (contact_px[0] + arm, contact_px[1] - arm),
                            width,
                        )
            surface.set_clip(previous_clip)

    surface.fill((160, 180, 210))
    draw_half(0.0, 0)
    draw_half(SHEET_W_M / 2, half_h)


def screen_to_sheet_coordinates(surface, position):
    """Map a visible point on either rendered sheet half into sheet meters."""
    sw, sh = surface.get_size()
    mx, my = position
    if my >= sh - PANEL_H:
        return None
    half_h = sh // 2
    scale = min(sw / (SHEET_W_M / 2), half_h / SHEET_H_M)
    half_width_px = int((SHEET_W_M / 2) * scale)
    sheet_height_px = int(SHEET_H_M * scale)
    ox = (sw - half_width_px) // 2

    for x_offset_m, oy in ((0.0, 0), (SHEET_W_M / 2, half_h)):
        sheet_rect = pygame.Rect(ox, oy, half_width_px, sheet_height_px)
        if sheet_rect.collidepoint(position):
            return (
                x_offset_m + (mx - ox) / scale,
                (my - oy) / scale,
            )
    return None


def render_add_stone_preview(
    surface,
    throw: Throw,
    perturbation_offset_deg: float | None = None,
    perturbation_probability: float | None = None,
    perturbation_speed_offset: float = 0.0,
):
    color = TEAM_0_COLOR if throw.team == 0 else TEAM_1_COLOR
    sw, sh = surface.get_size()
    half_h = sh // 2
    scale = min(sw / (SHEET_W_M / 2), half_h / SHEET_H_M)
    ox = (sw - int((SHEET_W_M / 2) * scale)) // 2
    oy = 0

    def to_px(x_m, y_m):
        return int(x_m * scale) + ox, int(y_m * scale) + oy

    x, y = to_px(starting_release_point, throw.y_val)
    angle_rad = math.radians(throw.angle_deg)
    length = throw.speed * 1  # reduced scale
    dx = length * math.cos(angle_rad)
    dy = length * math.sin(angle_rad)
    end_x = x + int(dx * scale)
    end_y = y + int(dy * scale)

    # Draw arrow shaft
    pygame.draw.line(surface, color, (x, y), (end_x, end_y), 3)

    # Draw arrow head
    head_length = 0.15
    head_width = 0.1
    back_x = end_x - int(head_length * math.cos(angle_rad) * scale)
    back_y = end_y - int(head_length * math.sin(angle_rad) * scale)
    perp_x = int(head_width * (-math.sin(angle_rad)) * scale)
    perp_y = int(head_width * math.cos(angle_rad) * scale)
    left_x = back_x + perp_x
    left_y = back_y + perp_y
    right_x = back_x - perp_x
    right_y = back_y - perp_y
    pygame.draw.line(surface, color, (end_x, end_y), (left_x, left_y), 3)
    pygame.draw.line(surface, color, (end_x, end_y), (right_x, right_y), 3)

    if perturbation_probability is not None:
        if perturbation_offset_deg == 0.0 and perturbation_speed_offset == 0.0:
            label = f"No perturbation ({perturbation_probability:.0%})"
        else:
            label = (
                f"Perturbed {perturbation_offset_deg:+.1f}°, "
                f"{perturbation_speed_offset:+.2f} m/s "
                f"({perturbation_probability:.0%})"
            )
        label_font = pygame.font.SysFont(None, 22)
        label_surface = label_font.render(label, True, (245, 245, 245))
        label_rect = label_surface.get_rect(midleft=(end_x + 10, end_y))
        label_rect.clamp_ip(surface.get_rect())
        pygame.draw.rect(
            surface, (40, 40, 40), label_rect.inflate(8, 6), border_radius=3
        )
        surface.blit(label_surface, label_rect)

    # Curl indicator
    if throw.turn != 0:
        curl_angle = angle_rad + (math.pi / 2 if throw.turn == 1 else -math.pi / 2)
        curl_length = 0.3
        curl_dx = curl_length * math.cos(curl_angle)
        curl_dy = curl_length * math.sin(curl_angle)
        curl_end_x = end_x + int(curl_dx * scale)
        curl_end_y = end_y + int(curl_dy * scale)
        pygame.draw.line(surface, color, (end_x, end_y), (curl_end_x, curl_end_y), 2)
        # Small head for curl arrow
        curl_head_length = 0.1
        curl_back_x = curl_end_x - int(curl_head_length * math.cos(curl_angle) * scale)
        curl_back_y = curl_end_y - int(curl_head_length * math.sin(curl_angle) * scale)
        curl_perp_x = int(0.05 * (-math.sin(curl_angle)) * scale)
        curl_perp_y = int(0.05 * math.cos(curl_angle) * scale)
        curl_left_x = curl_back_x + curl_perp_x
        curl_left_y = curl_back_y + curl_perp_y
        curl_right_x = curl_back_x - curl_perp_x
        curl_right_y = curl_back_y - curl_perp_y
        pygame.draw.line(
            surface, color, (curl_end_x, curl_end_y), (curl_left_x, curl_left_y), 2
        )
        pygame.draw.line(
            surface, color, (curl_end_x, curl_end_y), (curl_right_x, curl_right_y), 2
        )


def get_preset_button_rects():
    x0 = 20
    y0 = 20
    empty_rect = pygame.Rect(x0, y0, 80, 40)
    physics_demo_rect = pygame.Rect(x0 + 90, y0, 125, 40)
    return empty_rect, physics_demo_rect


def get_new_nn_board_button_rect():
    return pygame.Rect(245, 20, 175, 40)


def get_undo_button_rect(surface):
    return pygame.Rect(815, surface.get_height() - PANEL_H + 20, 75, 40)


def get_auto_throw_button_rect(surface):
    return pygame.Rect(895, surface.get_height() - PANEL_H + 20, 75, 40)


def draw_undo_button(surface, enabled: bool) -> None:
    rect = get_undo_button_rect(surface)
    color = (145, 75, 75) if enabled else (75, 75, 75)
    text_color = (255, 255, 255) if enabled else (155, 155, 155)
    pygame.draw.rect(surface, color, rect, border_radius=6)
    font = pygame.font.SysFont(None, 24)
    surface.blit(font.render("Undo", True, text_color), (rect.x + 18, rect.y + 10))


def draw_auto_throw_button(surface, enabled: bool) -> None:
    rect = get_auto_throw_button_rect(surface)
    color = (70, 145, 75) if enabled else (75, 75, 75)
    pygame.draw.rect(surface, color, rect, border_radius=6)
    font = pygame.font.SysFont(None, 17)
    label = "Auto ON" if enabled else "Auto OFF"
    text = font.render(label, True, (255, 255, 255))
    surface.blit(text, text.get_rect(center=rect.center))


def render_preset_buttons(surface):
    empty_rect, physics_demo_rect = get_preset_button_rects()
    new_nn_board_rect = get_new_nn_board_button_rect()
    font = pygame.font.SysFont(None, 24)

    pygame.draw.rect(surface, (80, 160, 80), empty_rect, border_radius=6)
    surface.blit(
        font.render("empty", True, (255, 255, 255)),
        (empty_rect.x + 8, empty_rect.y + 10),
    )

    pygame.draw.rect(surface, (80, 80, 160), physics_demo_rect, border_radius=6)
    surface.blit(
        font.render("physics demo", True, (255, 255, 255)),
        (physics_demo_rect.x + 8, physics_demo_rect.y + 10),
    )

    pygame.draw.rect(
        surface, (55, 115, 145), new_nn_board_rect, border_radius=6
    )
    surface.blit(
        font.render(f"random turn {demo_start_turn + 1}", True, (255, 255, 255)),
        (new_nn_board_rect.x + 7, new_nn_board_rect.y + 10),
    )

    return empty_rect, physics_demo_rect


def draw_panel(
    surface,
    angle,
    speed,
    turn_val,
    score,
    bot_throw=None,
    bot_throw_v=None,
    hammer_team=None,
    stones_left=None,
    bot_v_score_probabilities=None,
    bot_v_score_team=None,
    bot_throw_safe=None,
):
    sw, sh = surface.get_size()
    panel_y = sh - PANEL_H
    pygame.draw.rect(surface, (40, 40, 40), (0, panel_y, sw, PANEL_H))

    font = pygame.font.SysFont(None, 24)

    # Throw button
    btn_rect = pygame.Rect(20, panel_y + 20, 95, 40)
    pygame.draw.rect(surface, (80, 160, 80), btn_rect, border_radius=6)
    throw_label = font.render("Throw", True, (255, 255, 255))
    surface.blit(throw_label, throw_label.get_rect(center=btn_rect.center))

    # Greedy button
    bot_btn_rect = pygame.Rect(125, panel_y + 20, 100, 40)
    btn_color = (160, 120, 80) if bot_throw else (80, 80, 80)
    pygame.draw.rect(surface, btn_color, bot_btn_rect, border_radius=6)
    surface.blit(
        font.render("Greedy", True, (255, 255, 255)),
        (bot_btn_rect.x + 5, bot_btn_rect.y + 10),
    )

    # Bot S-Greedy button
    bot_safe_btn_rect = pygame.Rect(235, panel_y + 20, 80, 40)
    safe_btn_color = (160, 100, 100) if bot_throw_safe else (80, 80, 80)
    pygame.draw.rect(surface, safe_btn_color, bot_safe_btn_rect, border_radius=6)
    surface.blit(
        font.render("s-greedy", True, (255, 255, 255)),
        (bot_safe_btn_rect.x + 6, bot_safe_btn_rect.y + 10),
    )

    # Bot NN button
    bot_v_btn_rect = pygame.Rect(325, panel_y + 20, 75, 40)
    v_btn_color = (120, 100, 160) if bot_throw_v else (80, 80, 80)
    pygame.draw.rect(surface, v_btn_color, bot_v_btn_rect, border_radius=6)
    surface.blit(
        font.render("Bot NN", True, (255, 255, 255)),
        (bot_v_btn_rect.x + 9, bot_v_btn_rect.y + 10),
    )

    # Turn toggle
    turn_x = 404
    turn_rect = pygame.Rect(turn_x, panel_y + 20, 95, 40)
    pygame.draw.rect(surface, TURN_COLOURS[turn_val], turn_rect, border_radius=6)
    surface.blit(
        font.render(TURN_LABELS[turn_val], True, (255, 255, 255)),
        (turn_rect.x + 6, turn_rect.y + 10),
    )

    # Angle slider
    angle_x = 510
    slider_y = panel_y + 40
    slider_w = 140
    pygame.draw.rect(
        surface,
        (100, 100, 100),
        (angle_x, slider_y - SLIDER_BAR_OFFSET, slider_w, SLIDER_BAR_HEIGHT),
        border_radius=4,
    )
    angle_t = normalize(angle, min_release_angle, max_release_angle)
    pygame.draw.circle(
        surface, (200, 200, 200), (int(angle_x + angle_t * slider_w), slider_y), 10
    )
    surface.blit(
        font.render(f"Angle: {angle:.2f}°", True, (200, 200, 200)),
        (angle_x, panel_y + 12),
    )

    # Speed slider
    speed_x = 660
    pygame.draw.rect(
        surface,
        (100, 100, 100),
        (speed_x, slider_y - SLIDER_BAR_OFFSET, slider_w, SLIDER_BAR_HEIGHT),
        border_radius=4,
    )
    speed_t = normalize(speed, min_release_speed, max_release_speed)
    pygame.draw.circle(
        surface, (200, 200, 200), (int(speed_x + speed_t * slider_w), slider_y), 10
    )
    surface.blit(
        font.render(f"Speed: {speed:.2f} m/s", True, (200, 200, 200)),
        (speed_x, panel_y + 12),
    )

    # Score display
    s0, s1 = int(score[0]), int(score[1])
    score_text = font.render(f"Red  {s0}  —  {s1}  Yellow", True, (220, 220, 220))
    score_x = sw - 210
    surface.blit(score_text, (score_x, panel_y + 28))
    red_cx = score_x + font.size("Red")[0] // 2
    yellow_cx = (
        score_x
        + font.size(f"Red  {s0}  —  {s1}  ")[0]
        + font.size("Yellow")[0] // 2
    )

    if stones_left is not None:
        for cx, left in zip((red_cx, yellow_cx), stones_left):
            left_text = font.render(f"{left} left", True, (180, 180, 180))
            surface.blit(left_text, left_text.get_rect(midtop=(cx, panel_y + 52)))

    if hammer_team is not None:
        fill = (200, 50, 50) if hammer_team == 0 else (230, 200, 40)
        icon_x = score_x - 14 if hammer_team == 0 else score_x + score_text.get_width() + 14
        center = (icon_x, panel_y + 38)
        head = pygame.Rect(center[0] - 8, center[1] - 8, 15, 6)
        pygame.draw.line(
            surface, (255, 255, 255), (center[0] - 1, center[1] - 4),
            (center[0] + 6, center[1] + 8), 5
        )
        pygame.draw.line(
            surface, fill, (center[0] - 1, center[1] - 4),
            (center[0] + 6, center[1] + 8), 3
        )
        pygame.draw.rect(surface, (255, 255, 255), head.inflate(2, 2))
        pygame.draw.rect(surface, fill, head)

    if bot_v_score_probabilities is not None and bot_v_score_team is not None:
        probabilities = np.asarray(bot_v_score_probabilities, dtype=float).reshape(-1)
        if probabilities.size:
            chart_width = min(440, max(0, sw - 32))
            chart_height = 194
            chart_x = sw - chart_width - 16
            chart_y = 16
            chart = pygame.Surface((chart_width, chart_height), pygame.SRCALPHA)
            chart_rect = chart.get_rect()
            pygame.draw.rect(
                chart, (28, 31, 40, 232), chart_rect, border_radius=8
            )
            pygame.draw.rect(
                chart,
                (185, 190, 205, 230),
                chart_rect,
                width=1,
                border_radius=8,
            )
            chart_font = pygame.font.SysFont(None, 16)

            baseline_y = chart_height - 37
            max_bar_height = 108
            max_probability = max(float(np.max(probabilities)), 1e-12)
            chart_left = 12
            chart_inner_width = chart_width - 24
            slot_width = chart_inner_width / probabilities.size
            bar_width = max(2, int(slot_width * 0.58))
            team_prefix = "R" if bot_v_score_team == 0 else "Y"
            for index, probability in enumerate(probabilities):
                score_value = index - probabilities.size // 2
                bar_height = max(
                    1, int(max_bar_height * float(probability) / max_probability)
                )
                bar_x = int(
                    chart_left + index * slot_width + (slot_width - bar_width) / 2
                )
                bar_y = baseline_y - bar_height
                color = _score_probability_bar_color(
                    score_value, bot_v_score_team
                )
                pygame.draw.rect(chart, color, (bar_x, bar_y, bar_width, bar_height))
                probability_label = chart_font.render(
                    f"{probability:.0%}", True, (220, 220, 220)
                )
                chart.blit(
                    probability_label,
                    probability_label.get_rect(
                        midbottom=(bar_x + bar_width // 2, bar_y - 2)
                    ),
                )
                score_label = chart_font.render(
                    f"{team_prefix} {score_value:+d}", True, (220, 220, 220)
                )
                chart.blit(
                    score_label,
                    score_label.get_rect(
                        midtop=(bar_x + bar_width // 2, baseline_y + 3)
                    ),
                )
            surface.blit(chart, (chart_x, chart_y))

    return (
        btn_rect,
        bot_btn_rect,
        bot_safe_btn_rect,
        bot_v_btn_rect,
        (angle_x, slider_y, slider_w),
        (speed_x, slider_y, slider_w),
        turn_rect,
    )


def render_ui(
    surface, ui_state: UIState, score, next_team: int, hammer_team=None, stones_left=None
):
    throw = ui_state.to_next_throw(next_team)
    render_add_stone_preview(
        surface,
        throw,
        ui_state.last_perturbation_offset_deg,
        ui_state.last_perturbation_probability,
        ui_state.last_perturbation_speed_offset,
    )
    render_preset_buttons(surface)
    panel_geometry = draw_panel(
        surface,
        ui_state.angle_val,
        ui_state.speed_val,
        ui_state.turn_val,
        score,
        ui_state.bot_throw,
        ui_state.bot_throw_v,
        hammer_team,
        stones_left,
        ui_state.bot_v_score_probabilities,
        ui_state.bot_v_score_team,
        bot_throw_safe=ui_state.bot_throw_safe,
    )
    draw_undo_button(surface, bool(ui_state.undo_history))
    draw_auto_throw_button(surface, ui_state.auto_throw)
    return panel_geometry


def _apply_throw(ui_state: UIState, sheet_states, throw: Throw, *, update_controls=False):
    released_throw = perturb_throw(throw)
    ui_state.undo_history.append((copy.deepcopy(sheet_states), released_throw))
    angle_offset = released_throw.angle_deg - throw.angle_deg
    speed_offset = released_throw.speed - throw.speed
    ui_state.last_perturbation_offset_deg = angle_offset
    ui_state.last_perturbation_speed_offset = speed_offset
    ui_state.last_perturbation_probability = DEFAULT_THROW_PERTURBATIONS.probability_of(
        angle_offset, speed_offset
    )
    if released_throw != throw:
        print(
            "*** THROW PERTURBED *** "
            f"angle offset {angle_offset:+.3f} deg, speed offset {speed_offset:+.3f}"
        )
    next_sheet_states = add_new_stone(sheet_states, released_throw)
    if update_controls:
        ui_state.angle_val = -released_throw.angle_deg
        ui_state.speed_val = released_throw.speed
        ui_state.turn_val = released_throw.turn
    return next_sheet_states


def _select_bot_throw(ui_state: UIState, sheet_states, throw: Throw):
    ui_state.select_throw(throw)
    if ui_state.auto_throw:
        return _apply_throw(ui_state, sheet_states, throw, update_controls=True)
    return sheet_states


def handle_mouse_input(
    event,
    screen,
    ui_state,
    score,
    current_sheet_states,
    preset_states=(),
    reset_state_factory=None,
):
    next_sheet_states = current_sheet_states
    if event.type == pygame.MOUSEBUTTONDOWN:
        # Handle mouse button down events for UI interaction
        mx, my = event.pos
        empty_rect, physics_demo_rect = get_preset_button_rects()
        new_nn_board_rect = get_new_nn_board_button_rect()
        (
            btn_rect,
            bot_btn_rect,
            bot_safe_btn_rect,
            bot_v_btn_rect,
            (ax, ay, aw),
            (sx, sy, sw_),
            turn_rect,
        ) = draw_panel(
            screen,
            ui_state.angle_val,
            ui_state.speed_val,
            ui_state.turn_val,
            score,
            ui_state.bot_throw,
            ui_state.bot_throw_v,
            bot_v_score_probabilities=ui_state.bot_v_score_probabilities,
            bot_v_score_team=ui_state.bot_v_score_team,
            bot_throw_safe=ui_state.bot_throw_safe,
        )
        undo_rect = get_undo_button_rect(screen)

        angle_knob_x = int(
            ax
            + normalize(ui_state.angle_val, min_release_angle, max_release_angle) * aw
        )
        speed_knob_x = int(
            sx
            + normalize(ui_state.speed_val, min_release_speed, max_release_speed) * sw_
        )
        next_team_to_play = int(current_sheet_states.team_with_fewer_stones()[0])

        if btn_rect.collidepoint(mx, my):
            # Add stone to sheet
            throw = ui_state.to_next_throw(next_team_to_play)
            next_sheet_states = _apply_throw(ui_state, next_sheet_states, throw)
        elif bot_btn_rect.collidepoint(mx, my) and ui_state.bot_throw:
            if not current_sheet_states.is_any_stone_moving():
                next_sheet_states = _select_bot_throw(
                    ui_state, next_sheet_states, ui_state.bot_throw
                )
        elif bot_safe_btn_rect.collidepoint(mx, my) and ui_state.bot_throw_safe:
            if not current_sheet_states.is_any_stone_moving():
                next_sheet_states = _select_bot_throw(
                    ui_state, next_sheet_states, ui_state.bot_throw_safe
                )
        elif bot_v_btn_rect.collidepoint(mx, my) and ui_state.bot_throw_v:
            if not current_sheet_states.is_any_stone_moving():
                next_sheet_states = _select_bot_throw(
                    ui_state, next_sheet_states, ui_state.bot_throw_v
                )
        elif get_auto_throw_button_rect(screen).collidepoint(mx, my):
            ui_state.auto_throw = not ui_state.auto_throw
        elif undo_rect.collidepoint(mx, my):
            if ui_state.undo_history:
                next_sheet_states, undone_throw = ui_state.undo_history.pop()
                ui_state.angle_val = -undone_throw.angle_deg
                ui_state.speed_val = undone_throw.speed
                ui_state.turn_val = undone_throw.turn
                ui_state.bot_throw = None
                ui_state.bot_throw_safe = None
                ui_state.bot_throw_v = None
                ui_state.bot_v_score_probabilities = None
                ui_state.bot_v_score_team = None
                ui_state.bot_suggestions_stale = True
        elif empty_rect.collidepoint(mx, my):
            # Clear sheet
            next_sheet_states = empty_board(current_sheet_states.x.shape[0])
            ui_state.undo_history.clear()
            ui_state.bot_suggestions_stale = True
        elif physics_demo_rect.collidepoint(mx, my) and len(preset_states) > 0:
            preset = preset_states[0]
            next_sheet_states = preset() if callable(preset) else preset
            ui_state.undo_history.clear()
            ui_state.bot_suggestions_stale = True
        elif new_nn_board_rect.collidepoint(mx, my) and reset_state_factory is not None:
            next_sheet_states = reset_state_factory()
            ui_state.undo_history.clear()
            ui_state.bot_throw = None
            ui_state.bot_throw_safe = None
            ui_state.bot_throw_v = None
            ui_state.bot_v_score_probabilities = None
            ui_state.bot_v_score_team = None
            ui_state.bot_suggestions_stale = True
            ui_state.last_perturbation_offset_deg = None
            ui_state.last_perturbation_speed_offset = 0.0
            ui_state.last_perturbation_probability = None
        # Define slider bar rectangles for click detection
        angle_rect = pygame.Rect(ax, ay - SLIDER_BAR_OFFSET, aw, SLIDER_BAR_HEIGHT)
        speed_rect = pygame.Rect(sx, sy - SLIDER_BAR_OFFSET, sw_, SLIDER_BAR_HEIGHT)
        if angle_rect.collidepoint(mx, my):
            # Handle direct clicks on slider bars to set values
            t = max(0.0, min(1.0, (mx - ax) / aw))
            ui_state.angle_val = denormalize(t, min_release_angle, max_release_angle)
        if speed_rect.collidepoint(mx, my):
            t = max(0.0, min(1.0, (mx - sx) / sw_))
            ui_state.speed_val = denormalize(t, min_release_speed, max_release_speed)
        if (
            abs(mx - angle_knob_x) < KNOB_CLICK_RADIUS
            and abs(my - ay) < KNOB_CLICK_RADIUS
        ):
            # Check for knob dragging initiation
            ui_state.dragging_angle = True
        if (
            abs(mx - speed_knob_x) < KNOB_CLICK_RADIUS
            and abs(my - sy) < KNOB_CLICK_RADIUS
        ):
            ui_state.dragging_speed = True
        if turn_rect.collidepoint(mx, my):
            # Toggle turn direction
            ui_state.turn_val = {1: -1, -1: 1, 0: 1}[ui_state.turn_val]

    elif event.type == pygame.MOUSEBUTTONUP:
        if ui_state.dragging_angle or ui_state.dragging_speed:
            mx, my = getattr(event, "pos", pygame.mouse.get_pos())
            _, _, _, _, (ax, ay, aw), (sx, sy, sw_), _ = draw_panel(
                screen,
                ui_state.angle_val,
                ui_state.speed_val,
                ui_state.turn_val,
                score,
                ui_state.bot_throw,
                ui_state.bot_throw_v,
                bot_v_score_probabilities=ui_state.bot_v_score_probabilities,
                bot_v_score_team=ui_state.bot_v_score_team,
                bot_throw_safe=ui_state.bot_throw_safe,
            )
            if ui_state.dragging_angle:
                t = max(0.0, min(1.0, (mx - ax) / aw))
                ui_state.angle_val = denormalize(t, min_release_angle, max_release_angle)
            if ui_state.dragging_speed:
                t = max(0.0, min(1.0, (mx - sx) / sw_))
                ui_state.speed_val = denormalize(t, min_release_speed, max_release_speed)
        # Stop dragging on mouse up after applying its final position.
        ui_state.dragging_angle = False
        ui_state.dragging_speed = False

    elif event.type == pygame.MOUSEMOTION and (
        ui_state.dragging_angle or ui_state.dragging_speed
    ):
        # Update slider values during drag
        mx, my = event.pos
        _, _, _, _, (ax, ay, aw), (sx, sy, sw_), _ = draw_panel(
            screen,
            ui_state.angle_val,
            ui_state.speed_val,
            ui_state.turn_val,
            score,
            ui_state.bot_throw,
            ui_state.bot_throw_v,
            bot_v_score_probabilities=ui_state.bot_v_score_probabilities,
            bot_v_score_team=ui_state.bot_v_score_team,
            bot_throw_safe=ui_state.bot_throw_safe,
        )
        if ui_state.dragging_angle:
            t = max(0.0, min(1.0, (mx - ax) / aw))
            ui_state.angle_val = denormalize(t, min_release_angle, max_release_angle)
        if ui_state.dragging_speed:
            t = max(0.0, min(1.0, (mx - sx) / sw_))
            ui_state.speed_val = denormalize(t, min_release_speed, max_release_speed)
    return ui_state, next_sheet_states
