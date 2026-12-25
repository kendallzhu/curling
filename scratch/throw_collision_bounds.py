"""Analytic throw bounds for colliding with one stone on an empty sheet.

The angle limits come from circle tangencies for the simulator's constant
curvature-in-distance path. They assume a throw travels far enough to reach
the target. The minimum-speed result uses the same path geometry and sheet
friction. No trajectory sampling or physics stepping is used.
"""

import math

import numpy as np
from numba import njit, prange

from constants import (
    HACK_TO_RELEASE_M,
    STONE_INNER_RING_RADIUS_M,
    STONE_RADIUS_M,
    center_line_y,
    frac_pivot_time,
    g,
    max_release_angle,
    min_release_angle,
    mu,
    starting_release_point,
)
from state import release_y


_COMBINED_STONE_RADIUS_M = 2 * STONE_RADIUS_M
_SIMULATOR_COLLISION_RADIUS_M = _COMBINED_STONE_RADIUS_M * math.sqrt(1.01)
_DECELERATION_M_S2 = mu * g
_PIVOT_RADIUS_M = math.sqrt(
    STONE_RADIUS_M**2 / 2 + STONE_INNER_RING_RADIUS_M**2
)
_TWO_PI = 2 * math.pi


def _curvature(turn):
    if turn not in (-1, 1):
        raise ValueError("turn must be -1 (counterclockwise) or 1 (clockwise)")
    return turn / _PIVOT_RADIUS_M * frac_pivot_time


def _point_on_path(angle_deg, turn, distance_m):
    theta_0 = math.radians(angle_deg)
    x_0 = starting_release_point
    y_0 = float(release_y(angle_deg))
    curvature = _curvature(turn)
    theta = theta_0 + curvature * distance_m
    x = x_0 + (math.sin(theta) - math.sin(theta_0)) / curvature
    y = y_0 + (math.cos(theta_0) - math.cos(theta)) / curvature
    return x, y


def _path_circle(angle_deg, turn):
    theta_0 = math.radians(angle_deg)
    curvature = _curvature(turn)
    x_0 = starting_release_point
    y_0 = float(release_y(angle_deg))
    return (
        x_0 - math.sin(theta_0) / curvature,
        y_0 + math.cos(theta_0) / curvature,
        1 / abs(curvature),
    )


def _circle_distance_polynomial(stone_x, stone_y, turn, desired_distance):
    """Polynomial for |target - path-circle-center| == desired_distance.

    Substituting t = tan(angle / 2) turns the tangent equation into a
    degree-six polynomial. Coefficients are in ascending powers of t.
    """
    curvature = _curvature(turn)
    path_radius = 1 / abs(curvature)
    dx = stone_x - starting_release_point
    dy = stone_y - center_line_y
    hack = HACK_TO_RELEASE_M
    linear = dx + hack
    constant = dx**2 + dy**2 + path_radius**2 - desired_distance**2

    coefficients = np.array(
        [constant, 0, -constant, -constant, 0, constant, 0], dtype=float
    )
    coefficients += np.array(
        [0, 0, 4 * hack**2, 0, 4 * hack**2, 0, 0], dtype=float
    )
    coefficients += np.array(
        [0, -4 * dy * hack, 0, 0, 0, 4 * dy * hack, 0], dtype=float
    )
    trig_terms = np.array(
        [-dy, 2 * linear, 3 * dy, -4 * linear, -3 * dy, 2 * linear, dy],
        dtype=float,
    )
    coefficients += (2 / curvature) * trig_terms
    return coefficients


def _arc_distance_to_angle(angle_start, angle_end, curvature):
    if curvature > 0:
        progress = (angle_end - angle_start) % _TWO_PI
    else:
        progress = (angle_start - angle_end) % _TWO_PI
    return progress / abs(curvature)


def _refine_circle_angle(angle_deg, stone_x, stone_y, turn, desired_distance):
    """Polish a polynomial root against the unsquared tangency equation."""
    curvature = _curvature(turn)
    dx = stone_x - starting_release_point
    dy = stone_y - center_line_y
    angle = math.radians(angle_deg)
    for _ in range(5):
        sin_angle, cos_angle = math.sin(angle), math.cos(angle)
        sec_squared = 1 / (cos_angle * cos_angle)
        offset_x = dx + sin_angle / curvature
        offset_y = dy - HACK_TO_RELEASE_M * math.tan(angle) - cos_angle / curvature
        derivative_x = cos_angle / curvature
        derivative_y = -HACK_TO_RELEASE_M * sec_squared + sin_angle / curvature
        residual = offset_x**2 + offset_y**2 - desired_distance**2
        derivative = 2 * (offset_x * derivative_x + offset_y * derivative_y)
        if abs(derivative) < 1e-12:
            break
        step = residual / derivative
        if not math.isfinite(step) or abs(step) > 0.1:
            break
        angle -= step
        if abs(step) < 1e-14:
            break
    return math.degrees(angle)


def _forward_distance_limit(stone_x, stone_y, angle_min_deg, angle_max_deg):
    """Exclude later revolutions of the mathematical path circle."""
    y_at_release_min = float(release_y(angle_min_deg))
    y_at_release_max = float(release_y(angle_max_deg))
    lateral_span = max(
        abs(stone_y - y_at_release_min), abs(stone_y - y_at_release_max)
    )
    forward_span = max(0.0, stone_x - starting_release_point)
    return math.hypot(
        forward_span + _SIMULATOR_COLLISION_RADIUS_M,
        lateral_span + _SIMULATOR_COLLISION_RADIUS_M,
    ) + 1.0


def _path_reaches_stone(angle_deg, stone_x, stone_y, turn, max_distance):
    """Check whether the forward throw arc intersects the target disk."""
    center_x, center_y, path_radius = _path_circle(angle_deg, turn)
    curvature = _curvature(turn)
    dx = stone_x - center_x
    dy = stone_y - center_y
    center_distance = math.hypot(dx, dy)
    if center_distance > 0:
        tangent_x = center_x + path_radius * dx / center_distance
        tangent_y = center_y + path_radius * dy / center_distance
        tangent_theta = math.atan2(
            curvature * (tangent_x - center_x),
            -curvature * (tangent_y - center_y),
        )
        distance_to_tangent = _arc_distance_to_angle(
            math.radians(angle_deg), tangent_theta, curvature
        )
        if (
            distance_to_tangent <= max_distance
            and abs(center_distance - path_radius) <= _SIMULATOR_COLLISION_RADIUS_M
        ):
            return True

    start_x = starting_release_point
    start_y = float(release_y(angle_deg))
    if math.hypot(stone_x - start_x, stone_y - start_y) <= _SIMULATOR_COLLISION_RADIUS_M:
        return True
    end_x, end_y = _point_on_path(angle_deg, turn, max_distance)
    return math.hypot(stone_x - end_x, stone_y - end_y) <= _SIMULATOR_COLLISION_RADIUS_M


def _real_angles_for_circle_distance(
    stone_x,
    stone_y,
    turn,
    desired_distance,
    angle_min_deg,
    angle_max_deg,
):
    coefficients = _circle_distance_polynomial(
        stone_x, stone_y, turn, desired_distance
    )
    coefficients = np.trim_zeros(coefficients, trim="b")
    if len(coefficients) < 2:
        return ()
    coefficients /= np.max(np.abs(coefficients))
    roots = np.polynomial.polynomial.polyroots(coefficients)
    max_distance = _forward_distance_limit(
        stone_x, stone_y, angle_min_deg, angle_max_deg
    )
    path_radius = 1 / abs(_curvature(turn))
    angles = []

    for root in roots:
        if abs(root.imag) > 1e-7:
            continue
        angle = math.degrees(2 * math.atan(float(root.real)))
        angle = _refine_circle_angle(
            angle, stone_x, stone_y, turn, desired_distance
        )
        if not angle_min_deg - 1e-8 <= angle <= angle_max_deg + 1e-8:
            continue
        center_x, center_y, _ = _path_circle(angle, turn)
        center_distance = math.hypot(stone_x - center_x, stone_y - center_y)
        if abs(center_distance - desired_distance) > 1e-8:
            continue

        # The nearest point on the throw's circle is the point of tangency.
        tangent_x = center_x + path_radius * (stone_x - center_x) / center_distance
        tangent_y = center_y + path_radius * (stone_y - center_y) / center_distance
        curvature = _curvature(turn)
        tangent_theta = math.atan2(
            curvature * (tangent_x - center_x),
            -curvature * (tangent_y - center_y),
        )
        distance_to_tangent = _arc_distance_to_angle(
            math.radians(angle), tangent_theta, curvature
        )
        if distance_to_tangent <= max_distance:
            angles.append(angle)

    return tuple(angles)


def collision_angle_range(
    stone_x,
    stone_y,
    *,
    turn,
    angle_min_deg=min_release_angle,
    angle_max_deg=max_release_angle,
) -> tuple[float, float] | None:
    """Return tangent angle limits for a throw that passes the target stone.

    The result is ``(minimum_angle_deg, maximum_angle_deg)`` clipped to the
    allowed release-angle interval. The path is modelled as its full curling
    arc, so no release speed is needed; the throw must have enough speed to
    reach the contact point. The tangent equation reduces to a degree-six
    polynomial with ``tan(angle / 2)`` substitution. Return ``None`` if no
    paths inside the allowed interval intersect the target disk.
    """
    _validate_angle_bounds(angle_min_deg, angle_max_deg)
    curvature = _curvature(turn)
    path_radius = 1 / abs(curvature)
    stone_radius = _SIMULATOR_COLLISION_RADIUS_M

    # The target circle is internally or externally tangent to the path circle.
    candidates = []
    for center_distance in (path_radius - stone_radius, path_radius + stone_radius):
        candidates.extend(
            _real_angles_for_circle_distance(
                stone_x,
                stone_y,
                turn,
                center_distance,
                angle_min_deg,
                angle_max_deg,
            )
        )
    max_distance = _forward_distance_limit(
        stone_x, stone_y, angle_min_deg, angle_max_deg
    )
    if _path_reaches_stone(
        angle_min_deg, stone_x, stone_y, turn, max_distance
    ):
        candidates.append(angle_min_deg)
    if _path_reaches_stone(
        angle_max_deg, stone_x, stone_y, turn, max_distance
    ):
        candidates.append(angle_max_deg)
    if not candidates:
        return None
    return min(candidates), max(candidates)


def _center_aim_candidates(
    stone_x, stone_y, turn, angle_min_deg, angle_max_deg
):
    curvature = _curvature(turn)
    path_radius = 1 / abs(curvature)
    candidates = _real_angles_for_circle_distance(
        stone_x,
        stone_y,
        turn,
        path_radius,
        angle_min_deg,
        angle_max_deg,
    )
    forward_limit = _forward_distance_limit(
        stone_x, stone_y, angle_min_deg, angle_max_deg
    )
    valid = []
    for angle in candidates:
        center_x, center_y, _ = _path_circle(angle, turn)
        center_distance = _arc_distance_to_angle(
            math.radians(angle),
            math.atan2(
                curvature * (stone_x - center_x),
                -curvature * (stone_y - center_y),
            ),
            curvature,
        )
        point_x, point_y = _point_on_path(angle, turn, center_distance)
        error = math.hypot(point_x - stone_x, point_y - stone_y)
        if center_distance <= forward_limit and error <= 1e-5:
            valid.append((angle, center_distance))
    return tuple(valid)


def minimum_speed_for_center_aim(
    stone_x,
    stone_y,
    *,
    turn,
    angle_min_deg=min_release_angle,
    angle_max_deg=max_release_angle,
) -> tuple[float, float] | None:
    """Return ``(aim_angle_deg, minimum_contact_speed_m_s)`` for a target.

    The target-center aim angle is obtained from the path-circle equation. The
    first contact point is one combined-stone chord from the center along that
    circle. Friction converts that travel distance to release speed. Return
    ``None`` if the center cannot be aimed at within the allowed angles.
    """
    _validate_angle_bounds(angle_min_deg, angle_max_deg)
    if stone_x <= starting_release_point:
        return None

    candidates = _center_aim_candidates(
        stone_x, stone_y, turn, angle_min_deg, angle_max_deg
    )
    if not candidates:
        return None
    aim_angle, distance_to_center = min(candidates, key=lambda item: item[1])

    path_radius = 1 / abs(_curvature(turn))
    contact_arc_distance = 2 * path_radius * math.asin(
        min(1.0, _SIMULATOR_COLLISION_RADIUS_M / (2 * path_radius))
    )
    distance_to_contact = max(0.0, distance_to_center - contact_arc_distance)
    minimum_speed = math.sqrt(2 * _DECELERATION_M_S2 * distance_to_contact)
    return aim_angle, minimum_speed


def conservative_minimum_speed_for_collision(
    stone_x,
    stone_y,
    *,
    angle_min_deg=min_release_angle,
    angle_max_deg=max_release_angle,
) -> float:
    """Return a guaranteed lower bound on speed needed to reach a resting stone.

    The closest permitted release point gives the shortest straight-line route
    to the target disk. A curling path is never shorter than that chord, so
    constant-deceleration stopping distance yields a necessary speed cutoff
    for every release angle and curl direction. The target radius includes the
    simulator's 1% squared-distance collision tolerance. This bound can be
    lower than the actual required speed, but it cannot reject a throw merely
    because its center-aim path is unavailable or longer.
    """
    _validate_angle_bounds(angle_min_deg, angle_max_deg)
    release_y_min = float(release_y(angle_min_deg))
    release_y_max = float(release_y(angle_max_deg))
    nearest_release_y = min(max(float(stone_y), release_y_min), release_y_max)
    distance_to_center = math.hypot(
        float(stone_x) - starting_release_point,
        float(stone_y) - nearest_release_y,
    )
    simulator_contact_radius = _SIMULATOR_COLLISION_RADIUS_M
    distance_to_contact = max(0.0, distance_to_center - simulator_contact_radius)
    return math.sqrt(2 * _DECELERATION_M_S2 * distance_to_contact)


@njit(cache=True)
def _conservative_minimum_speed_for_collision_numba(
    stone_x, stone_y, angle_min_deg, angle_max_deg
):
    release_y_min = center_line_y + HACK_TO_RELEASE_M * math.tan(
        angle_min_deg * math.pi / 180
    )
    release_y_max = center_line_y + HACK_TO_RELEASE_M * math.tan(
        angle_max_deg * math.pi / 180
    )
    nearest_release_y = min(max(stone_y, release_y_min), release_y_max)
    dx = stone_x - starting_release_point
    dy = stone_y - nearest_release_y
    distance_to_center = math.sqrt(dx * dx + dy * dy)
    simulator_contact_radius = _SIMULATOR_COLLISION_RADIUS_M
    distance_to_contact = max(0.0, distance_to_center - simulator_contact_radius)
    return math.sqrt(2 * _DECELERATION_M_S2 * distance_to_contact)


@njit(cache=True, parallel=True)
def _conservative_minimum_speeds_numba(
    stone_positions, angle_min_deg, angle_max_deg
):
    count = stone_positions.shape[0]
    minimum_speeds = np.empty(count, dtype=np.float64)
    for index in prange(count):
        minimum_speeds[index] = _conservative_minimum_speed_for_collision_numba(
            stone_positions[index, 0],
            stone_positions[index, 1],
            angle_min_deg,
            angle_max_deg,
        )
    return minimum_speeds


def conservative_minimum_speeds_numba(
    stone_positions,
    *,
    angle_min_deg=min_release_angle,
    angle_max_deg=max_release_angle,
):
    """Parallel Numba conservative speed cutoffs for an ``(n, 2)`` array."""
    _validate_angle_bounds(angle_min_deg, angle_max_deg)
    positions = np.ascontiguousarray(stone_positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError("stone_positions must have shape (n, 2)")
    return _conservative_minimum_speeds_numba(
        positions, angle_min_deg, angle_max_deg
    )


def _validate_angle_bounds(angle_min_deg, angle_max_deg):
    if angle_min_deg >= angle_max_deg:
        raise ValueError("angle_min_deg must be less than angle_max_deg")
    if angle_min_deg <= -90 or angle_max_deg >= 90:
        raise ValueError("release angle bounds must be strictly between -90° and 90°")


@njit(cache=True)
def _tangent_equation_from_trig(
    sin_angle, cos_angle, dx, dy, curvature, desired_center_distance
):
    center_dx = dx + sin_angle / curvature
    center_dy = dy - HACK_TO_RELEASE_M * sin_angle / cos_angle - cos_angle / curvature
    return (
        center_dx * center_dx
        + center_dy * center_dy
        - desired_center_distance * desired_center_distance
    )


@njit(cache=True)
def _tangent_equation(angle_deg, dx, dy, turn, desired_center_distance):
    curvature = turn / _PIVOT_RADIUS_M * frac_pivot_time
    angle = angle_deg * math.pi / 180
    return _tangent_equation_from_trig(
        math.sin(angle),
        math.cos(angle),
        dx,
        dy,
        curvature,
        desired_center_distance,
    )


@njit(cache=True)
def _is_forward_tangent(
    stone_x, stone_y, angle_deg, turn, desired_center_distance, max_distance
):
    curvature = turn / _PIVOT_RADIUS_M * frac_pivot_time
    angle = angle_deg * math.pi / 180
    sin_angle = math.sin(angle)
    cos_angle = math.cos(angle)
    release_y = center_line_y + HACK_TO_RELEASE_M * sin_angle / cos_angle
    circle_x = starting_release_point - sin_angle / curvature
    circle_y = release_y + cos_angle / curvature
    dx = stone_x - circle_x
    dy = stone_y - circle_y
    center_distance = math.sqrt(dx * dx + dy * dy)
    if center_distance == 0:
        return False

    path_radius = 1 / abs(curvature)
    tangent_x = circle_x + path_radius * dx / center_distance
    tangent_y = circle_y + path_radius * dy / center_distance
    tangent_angle = math.atan2(
        curvature * (tangent_x - circle_x),
        -curvature * (tangent_y - circle_y),
    )
    if curvature > 0:
        angular_progress = (tangent_angle - angle) % _TWO_PI
    else:
        angular_progress = (angle - tangent_angle) % _TWO_PI
    return angular_progress / abs(curvature) <= max_distance


@njit(cache=True)
def _path_reaches_stone_numba(angle_deg, stone_x, stone_y, turn, max_distance):
    curvature = turn / _PIVOT_RADIUS_M * frac_pivot_time
    angle = angle_deg * math.pi / 180
    sin_angle = math.sin(angle)
    cos_angle = math.cos(angle)
    release_y = center_line_y + HACK_TO_RELEASE_M * sin_angle / cos_angle
    center_x = starting_release_point - sin_angle / curvature
    center_y = release_y + cos_angle / curvature
    dx = stone_x - center_x
    dy = stone_y - center_y
    center_distance = math.sqrt(dx * dx + dy * dy)
    path_radius = 1 / abs(curvature)

    if center_distance > 0:
        tangent_x = center_x + path_radius * dx / center_distance
        tangent_y = center_y + path_radius * dy / center_distance
        tangent_angle = math.atan2(
            curvature * (tangent_x - center_x),
            -curvature * (tangent_y - center_y),
        )
        if curvature > 0:
            angular_progress = (tangent_angle - angle) % _TWO_PI
        else:
            angular_progress = (angle - tangent_angle) % _TWO_PI
        if (
            angular_progress / abs(curvature) <= max_distance
            and abs(center_distance - path_radius) <= _SIMULATOR_COLLISION_RADIUS_M
        ):
            return True

    if (
        (stone_x - starting_release_point) ** 2
        + (stone_y - release_y) ** 2
        <= _SIMULATOR_COLLISION_RADIUS_M**2
    ):
        return True
    end_angle = angle + curvature * max_distance
    end_x = starting_release_point + (math.sin(end_angle) - sin_angle) / curvature
    end_y = release_y + (cos_angle - math.cos(end_angle)) / curvature
    return (
        (stone_x - end_x) ** 2 + (stone_y - end_y) ** 2
        <= _SIMULATOR_COLLISION_RADIUS_M**2
    )


@njit(cache=True)
def _bisect_tangent_root(
    low, high, low_value, dx, dy, turn, desired_center_distance
):
    # The default release-angle interval is 8 degrees and is scanned in 32
    # pieces; 18 bisections leave sub-microdegree root resolution.
    for _ in range(18):
        middle = (low + high) * 0.5
        middle_value = _tangent_equation(
            middle, dx, dy, turn, desired_center_distance
        )
        if middle_value == 0:
            return middle
        if (low_value < 0 and middle_value < 0) or (
            low_value > 0 and middle_value > 0
        ):
            low = middle
            low_value = middle_value
        else:
            high = middle
    return (low + high) * 0.5


@njit(cache=True, inline="always")
def _include_tangent_root(
    previous_angle,
    angle,
    previous_value,
    value,
    dx,
    dy,
    stone_x,
    stone_y,
    turn,
    desired_distance,
    max_distance,
    minimum,
    maximum,
):
    has_root = previous_value == 0 or value == 0 or (
        (previous_value < 0 and value > 0)
        or (previous_value > 0 and value < 0)
    )
    if not has_root:
        return minimum, maximum
    if previous_value == 0:
        root = previous_angle
    elif value == 0:
        root = angle
    else:
        root = _bisect_tangent_root(
            previous_angle,
            angle,
            previous_value,
            dx,
            dy,
            turn,
            desired_distance,
        )
    if _is_forward_tangent(
        stone_x,
        stone_y,
        root,
        turn,
        desired_distance,
        max_distance,
    ):
        minimum = min(minimum, root)
        maximum = max(maximum, root)
    return minimum, maximum


@njit(cache=True)
def _collision_angle_range_numba_one(
    stone_x, stone_y, turn, angle_min_deg, angle_max_deg
):
    if turn != -1 and turn != 1:
        return math.nan, math.nan, False

    curvature = turn / _PIVOT_RADIUS_M * frac_pivot_time
    path_radius = 1 / abs(curvature)
    combined_radius = _SIMULATOR_COLLISION_RADIUS_M
    dx = stone_x - starting_release_point
    dy = stone_y - center_line_y
    release_y_min = center_line_y + HACK_TO_RELEASE_M * math.tan(
        angle_min_deg * math.pi / 180
    )
    release_y_max = center_line_y + HACK_TO_RELEASE_M * math.tan(
        angle_max_deg * math.pi / 180
    )
    lateral_span = max(abs(stone_y - release_y_min), abs(stone_y - release_y_max))
    forward_span = max(0.0, dx)
    max_distance = math.sqrt(
        (forward_span + combined_radius) ** 2
        + (lateral_span + combined_radius) ** 2
    ) + 1.0

    minimum = math.inf
    maximum = -math.inf
    if _path_reaches_stone_numba(
        angle_min_deg, stone_x, stone_y, turn, max_distance
    ):
        minimum = angle_min_deg
        maximum = angle_min_deg
    if _path_reaches_stone_numba(
        angle_max_deg, stone_x, stone_y, turn, max_distance
    ):
        minimum = min(minimum, angle_max_deg)
        maximum = max(maximum, angle_max_deg)
    angle_scan_steps = 32
    inner_distance = path_radius - combined_radius
    outer_distance = path_radius + combined_radius
    curvature = turn / _PIVOT_RADIUS_M * frac_pivot_time
    previous_angle = angle_min_deg
    angle = angle_min_deg * math.pi / 180
    previous_sin = math.sin(angle)
    previous_cos = math.cos(angle)
    previous_inner_value = _tangent_equation_from_trig(
        previous_sin, previous_cos, dx, dy, curvature, inner_distance
    )
    previous_outer_value = _tangent_equation_from_trig(
        previous_sin, previous_cos, dx, dy, curvature, outer_distance
    )
    for scan_index in range(1, angle_scan_steps + 1):
        angle = angle_min_deg + (angle_max_deg - angle_min_deg) * (
            scan_index / angle_scan_steps
        )
        angle_rad = angle * math.pi / 180
        sin_angle = math.sin(angle_rad)
        cos_angle = math.cos(angle_rad)
        inner_value = _tangent_equation_from_trig(
            sin_angle, cos_angle, dx, dy, curvature, inner_distance
        )
        outer_value = _tangent_equation_from_trig(
            sin_angle, cos_angle, dx, dy, curvature, outer_distance
        )
        minimum, maximum = _include_tangent_root(
            previous_angle,
            angle,
            previous_inner_value,
            inner_value,
            dx,
            dy,
            stone_x,
            stone_y,
            turn,
            inner_distance,
            max_distance,
            minimum,
            maximum,
        )
        minimum, maximum = _include_tangent_root(
            previous_angle,
            angle,
            previous_outer_value,
            outer_value,
            dx,
            dy,
            stone_x,
            stone_y,
            turn,
            outer_distance,
            max_distance,
            minimum,
            maximum,
        )
        previous_angle = angle
        previous_inner_value = inner_value
        previous_outer_value = outer_value

    if not math.isfinite(minimum):
        return math.nan, math.nan, False
    return minimum, maximum, True


@njit(cache=True)
def collision_angle_range_numba(
    stone_x,
    stone_y,
    turn,
    angle_min_deg=min_release_angle,
    angle_max_deg=max_release_angle,
):
    """Numba scalar form; returns (minimum, maximum, found)."""
    return _collision_angle_range_numba_one(
        stone_x, stone_y, turn, angle_min_deg, angle_max_deg
    )


@njit(cache=True, parallel=True)
def _collision_angle_ranges_numba_batch(
    stone_x, stone_y, turns, angle_min_deg, angle_max_deg
):
    count = stone_x.shape[0]
    minimum = np.empty(count, dtype=np.float64)
    maximum = np.empty(count, dtype=np.float64)
    found = np.empty(count, dtype=np.bool_)
    for index in prange(count):
        minimum[index], maximum[index], found[index] = _collision_angle_range_numba_one(
            stone_x[index],
            stone_y[index],
            turns[index],
            angle_min_deg,
            angle_max_deg,
        )
    return minimum, maximum, found


def collision_angle_ranges_numba(
    stone_positions,
    turns,
    *,
    angle_min_deg=min_release_angle,
    angle_max_deg=max_release_angle,
):
    """Parallel Numba bounds for arrays of (x, y) stones and curl directions.

    Returns three arrays: lower angle, upper angle, and a found mask. Missing
    intervals have NaN bounds. This is the preferred entry point for batches.
    """
    _validate_angle_bounds(angle_min_deg, angle_max_deg)
    positions = np.ascontiguousarray(stone_positions, dtype=np.float64)
    directions = np.ascontiguousarray(turns, dtype=np.int8)
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError("stone_positions must have shape (n, 2)")
    if directions.ndim != 1 or directions.shape[0] != positions.shape[0]:
        raise ValueError("turns must have shape (n,) matching stone_positions")
    if np.any((directions != -1) & (directions != 1)):
        raise ValueError("turn values must be -1 or 1")
    return _collision_angle_ranges_numba_batch(
        positions[:, 0],
        positions[:, 1],
        directions,
        angle_min_deg,
        angle_max_deg,
    )
