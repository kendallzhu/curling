"""Out-of-play detection for a circular stone and the rectangular sheet."""

import math

import numpy as np
from numba import njit, prange

from constants import (
    NOT_IN_PLAY_X,
    SHEET_H_M,
    SHEET_W_M,
    STONE_INNER_RING_RADIUS_M,
    STONE_RADIUS_M,
    frac_pivot_time,
    g,
    mu,
)

_R = STONE_RADIUS_M
_DECELERATION = mu * g
_PIVOT_RADIUS = (STONE_RADIUS_M**2 / 2 + STONE_INNER_RING_RADIUS_M**2) ** 0.5


@njit(cache=True)
def outside_sheet(x, y):
    dx = max(-x, 0.0, x - SHEET_W_M)
    dy = max(-y, 0.0, y - SHEET_H_M)
    return dx * dx + dy * dy > _R * _R


@njit(cache=True)
def _arc_distance(angle, theta, curvature):
    if curvature > 0:
        return ((angle - theta) % (2 * math.pi)) / curvature
    return ((theta - angle) % (2 * math.pi)) / -curvature


@njit(cache=True)
def _candidate_distance(x, y, theta, curvature, px, py):
    if curvature == 0:
        return (px - x) * math.cos(theta) + (py - y) * math.sin(theta)
    cx = x - math.sin(theta) / curvature
    cy = y + math.cos(theta) / curvature
    angle = math.atan2((px - cx) * curvature, (cy - py) * curvature)
    return _arc_distance(angle, theta, curvature)


@njit(cache=True)
def _consider(best, x, y, theta, curvature, px, py, nx, ny):
    d = _candidate_distance(x, y, theta, curvature, px, py)
    if d < 0 or d >= best:
        return best
    direction = theta + curvature * d
    if math.cos(direction) * nx + math.sin(direction) * ny > 1e-12:
        return d
    return best


@njit(cache=True)
def _boundary_distance(x, y, theta, curvature, max_distance):
    """First outward intersection with the sheet expanded by the stone radius."""
    best = np.inf
    ct = math.cos(theta)
    st = math.sin(theta)
    if curvature != 0:
        cx = x - st / curvature
        cy = y + ct / curvature
        path_radius = abs(1 / curvature)

    for side in range(4):
        if side < 2:
            target = -_R if side == 0 else SHEET_W_M + _R
            nx = -1.0 if side == 0 else 1.0
            if curvature == 0:
                if ct == 0:
                    continue
                d = (target - x) / ct
                py = y + d * st
                if 0 <= py <= SHEET_H_M:
                    best = _consider(best, x, y, theta, curvature, target, py, nx, 0.0)
            else:
                value = (target - cx) * curvature
                if abs(value) <= 1:
                    angle = math.asin(value)
                    for candidate in (angle, math.pi - angle):
                        py = cy - math.cos(candidate) / curvature
                        if 0 <= py <= SHEET_H_M:
                            best = _consider(best, x, y, theta, curvature, target, py, nx, 0.0)
        else:
            target = -_R if side == 2 else SHEET_H_M + _R
            ny = -1.0 if side == 2 else 1.0
            if curvature == 0:
                if st == 0:
                    continue
                d = (target - y) / st
                px = x + d * ct
                if 0 <= px <= SHEET_W_M:
                    best = _consider(best, x, y, theta, curvature, px, target, 0.0, ny)
            else:
                value = (cy - target) * curvature
                if abs(value) <= 1:
                    angle = math.acos(value)
                    for candidate in (angle, -angle):
                        px = cx + math.sin(candidate) / curvature
                        if 0 <= px <= SHEET_W_M:
                            best = _consider(best, x, y, theta, curvature, px, target, 0.0, ny)

    for ix in range(2):
        for iy in range(2):
            corner_x = 0.0 if ix == 0 else SHEET_W_M
            corner_y = 0.0 if iy == 0 else SHEET_H_M
            if curvature == 0:
                dx = x - corner_x
                dy = y - corner_y
                b = dx * ct + dy * st
                discriminant = b * b - (dx * dx + dy * dy - _R * _R)
                if discriminant < 0:
                    continue
                root = math.sqrt(discriminant)
                for d in (-b - root, -b + root):
                    if d < 0:
                        continue
                    px = x + d * ct
                    py = y + d * st
                    if ((px <= corner_x if ix == 0 else px >= corner_x)
                            and (py <= corner_y if iy == 0 else py >= corner_y)):
                        best = _consider(best, x, y, theta, curvature, px, py,
                                         px - corner_x, py - corner_y)
            else:
                dx = corner_x - cx
                dy = corner_y - cy
                distance = math.hypot(dx, dy)
                if distance == 0 or distance > path_radius + _R or distance < abs(path_radius - _R):
                    continue
                a = (path_radius * path_radius - _R * _R + distance * distance) / (2 * distance)
                h = math.sqrt(max(path_radius * path_radius - a * a, 0.0))  # type: ignore
                for sign in (-1.0, 1.0):
                    px = cx + (a * dx - sign * h * dy) / distance  # type: ignore
                    py = cy + (a * dy + sign * h * dx) / distance  # type: ignore
                    if ((px <= corner_x if ix == 0 else px >= corner_x)
                            and (py <= corner_y if iy == 0 else py >= corner_y)):
                        best = _consider(best, x, y, theta, curvature, px, py,
                                         px - corner_x, py - corner_y)
    return best if best <= max_distance else np.inf


@njit(cache=True)
def boundary_time(x, y, v, theta, rotation):
    if x == NOT_IN_PLAY_X or v <= 0:
        return np.inf
    max_distance = v * v / (2 * _DECELERATION)
    clearance = min(x + _R, SHEET_W_M + _R - x, y + _R, SHEET_H_M + _R - y)
    if max_distance < clearance:
        return np.inf
    curvature = rotation / _PIVOT_RADIUS * frac_pivot_time
    distance = _boundary_distance(x, y, theta, curvature, max_distance)
    if not math.isfinite(distance):
        return np.inf
    return 2 * distance / (v + math.sqrt(max(v * v - 2 * _DECELERATION * distance, 0.0)))


@njit(parallel=True, cache=True)
def boundary_times(x, y, v, theta, rotation):
    result = np.empty(x.shape)
    for s in prange(x.shape[0]):
        for i in range(x.shape[1]):
            result[s, i] = boundary_time(x[s, i], y[s, i], v[s, i], theta[s, i], rotation[s, i])
    return result


def remove_outside(sheet_states):
    x, y = sheet_states.x, sheet_states.y
    dx = np.maximum(np.maximum(-x, 0), x - SHEET_W_M)
    dy = np.maximum(np.maximum(-y, 0), y - SHEET_H_M)
    outside = (x != NOT_IN_PLAY_X) & (dx * dx + dy * dy > _R * _R)
    x[outside] = NOT_IN_PLAY_X
    y[outside] = NOT_IN_PLAY_X
    sheet_states.velocities.v[outside] = 0
    sheet_states.velocities.theta[outside] = 0
