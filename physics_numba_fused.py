"""Fused Numba implementation of the retired ``deprecated.physics_numba`` backend.

Produces bit-for-bit the same results as ``deprecated.physics_numba`` but runs each
simulation's whole event loop inside a single numba kernel:

* The reference runs one global time step at a time across all sims, with
  NumPy temporaries, boolean masks and fancy-indexed copies at every step.
  Here each sim advances independently in a serial loop inside a ``prange``.
  This is valid because the reference's per-step work is independent per sim:
  finished sims are never stepped, and their overlap separation is idempotent
  once it has converged.
* Pair collision times are reduced to the earliest pair on the fly instead of
  materializing a ``(num_sims, num_pairs)`` matrix.
* Per-stone cos/sin are computed once per step instead of once per pair.

Floating-point operations keep the reference's order, and NumPy's ``fmin`` /
``fmax`` / ``where`` semantics are reproduced explicitly (signed zeros and NaN
included). Trig and sqrt calls match NumPy's bit-for-bit on this platform.
"""

import math

import numpy as np
from numba import njit, prange

from constants import (
    NOT_IN_PLAY_X,
    STONE_RADIUS_M,
    STONE_INNER_RING_RADIUS_M,
    g,
    mu,
    frac_pivot_time,
)
from state import SheetStates
from physics_boundary import boundary_time, outside_sheet

R = STONE_RADIUS_M
r = STONE_INNER_RING_RADIUS_M
r_p = (R * R / 2 + r * r) ** 0.5

_4R2 = 4.0 * R * R
_mu_g = mu * g

_R_NB = float(R)
_TWO_R = 2.0 * _R_NB
_TWO_R_SEP = _TWO_R * 1.01
_4R2_NB = float(_4R2)
_MU_G_NB = float(_mu_g)
_HALF_MU_G_NB = _MU_G_NB / 2
_R_P_NB = float(r_p)
_FRAC_NB = float(frac_pivot_time)
_COLLISION_CHECK_NB = 1.01 * _4R2
_COLLISION_APPROACH_THRESHOLD_S = 1e-6
_COLLISION_APPROACH_FRACTION = 0.9
_NOT_IN_PLAY_NB = float(NOT_IN_PLAY_X)


# ── Trig helpers ─────────────────────────────────────────────────────────────
@njit(cache=True)
def _cos(a):
    # LLVM fuses sin(a) and cos(a) on the same SSA value into glibc's sincos,
    # whose sine can differ from sin(a) in the last bit. Feeding cos a value
    # LLVM cannot prove equal to ``a`` keeps the calls separate. For finite
    # ``a``, ``a + 0.0 * a`` equals ``a`` up to the sign of zero, and cos is
    # even, so the result is unchanged.
    return math.cos(a + 0.0 * a)


# ── NumPy-compatible scalar helpers ──────────────────────────────────────────
@njit(cache=True)
def _fmin(a, b):
    # np.fmin: ignore NaN operands; ties return the first operand.
    if math.isnan(a):
        return b
    if math.isnan(b):
        return a
    return b if b < a else a


@njit(cache=True)
def _fmax(a, b):
    # np.fmax: ignore NaN operands; ties return the first operand.
    if math.isnan(a):
        return b
    if math.isnan(b):
        return a
    return b if b > a else a


# ── Overlap separation (one sim) ─────────────────────────────────────────────
@njit(cache=True)
def _separate_sim(x, y):
    """Push overlapping stones apart. Same convergence loop as the reference."""
    num_stones = x.shape[0]
    i = 1
    j = 0
    while i < num_stones:
        if x[i] == _NOT_IN_PLAY_NB or x[j] == _NOT_IN_PLAY_NB:
            if j < i - 1:
                j += 1
            else:
                i += 1
                j = 0
            continue
        dx = x[i] - x[j]
        dy = y[i] - y[j]
        dist = (dx * dx + dy * dy) ** 0.5
        if dist <= _TWO_R and dist > 0.0:
            mid_x = (x[i] + x[j]) * 0.5
            mid_y = (y[i] + y[j]) * 0.5
            scale = _TWO_R_SEP / dist
            x[i] = mid_x + (x[i] - mid_x) * scale
            y[i] = mid_y + (y[i] - mid_y) * scale
            x[j] = mid_x + (x[j] - mid_x) * scale
            y[j] = mid_y + (y[j] - mid_y) * scale
            i = 1
            j = 0
        else:
            if j < i - 1:
                j += 1
            else:
                i += 1
                j = 0


# ── Pair collision time ──────────────────────────────────────────────────────
@njit(cache=True)
def _pair_collision_time(x1, y1, v1, c1, s1, x2, y2, v2, c2, s2):
    dx = x1 - x2
    dy = y1 - y2
    dvx = v1 * c1 - v2 * c2
    dvy = v1 * s1 - v2 * s2

    # linear collision time
    a = dvx * dvx + dvy * dvy
    b = 2.0 * (dx * dvx + dy * dvy)
    c = dx * dx + dy * dy - _4R2_NB
    disc = b * b - 4.0 * a * c
    if disc < 0.0 or a == 0.0:
        t_lin = np.inf
    else:
        sq = disc**0.5
        r1 = (-b - sq) / (2.0 * a)
        r2 = (-b + sq) / (2.0 * a)
        t_lin = r1 if r1 >= 0.0 else (r2 if r2 >= 0.0 else np.inf)
    t_lin *= 0.99

    # lower-bound (deceleration-aware) collision time
    dist = (dx * dx + dy * dy) ** 0.5
    max_closing = v1 + v2
    dec = ((1.0 if v1 > 0.0 else 0.0) + (1.0 if v2 > 0.0 else 0.0)) * _MU_G_NB
    c_lb = dist - 2.0 * _R_NB
    if dec == 0.0:
        t_lb = (
            (c_lb / max_closing if max_closing > 0.0 else np.inf)
            if c_lb > 0.0
            else 0.0
        )
    else:
        b_lb = -max_closing
        disc_lb = b_lb * b_lb - 2.0 * dec * c_lb
        if disc_lb < 0.0:
            t_lb = np.inf
        else:
            sq_lb = disc_lb**0.5
            r1_lb = (-b_lb - sq_lb) / dec
            r2_lb = (-b_lb + sq_lb) / dec
            t_lb = r1_lb if r1_lb >= 0.0 else (r2_lb if r2_lb >= 0.0 else np.inf)
    t_lb *= 0.99

    return min(t_lin, max(t_lb, 0.1))


# ── One event step for one sim ───────────────────────────────────────────────
@njit(cache=True)
def _step_sim(x, y, v, theta, rot, cs, sn, max_frame_time, event_stats=None):
    """
    Advance one sim to its next collision, stop or frame boundary.

    Mutates x, y, v, theta in place and returns the time advanced and whether
    a collision was applied. ``cs`` and ``sn`` are reusable scratch rows.
    """
    num_stones = x.shape[0]

    next_stop_time = np.inf
    next_exit_time = np.inf
    for i in range(num_stones):
        cs[i] = _cos(theta[i])
        sn[i] = math.sin(theta[i])
        if v[i] > 0.0:
            t_stop = v[i] / _MU_G_NB
            if t_stop < next_stop_time:
                next_stop_time = t_stop
        exit_time = boundary_time(x[i], y[i], v[i], theta[i], rot[i])
        if exit_time < next_exit_time:
            next_exit_time = exit_time

    # Earliest pair. Ties and NaN follow np.argmin: the first minimal index wins.
    best_time = np.inf
    best_i = 1
    best_j = 0
    for i in range(1, num_stones):
        for j in range(i):
            # Inactive stones are placeholder columns and never collide.
            if x[i] == _NOT_IN_PLAY_NB or x[j] == _NOT_IN_PLAY_NB:
                continue
            pair_time = _pair_collision_time(
                x[j], y[j], v[j], cs[j], sn[j],
                x[i], y[i], v[i], cs[i], sn[i],
            )
            if (math.isnan(pair_time) and not math.isnan(best_time)) or pair_time < best_time:
                best_time = pair_time
                best_i = i
                best_j = j

    # Re-evaluate the approximate collision prediction as the stones approach.
    unadjusted_collision_time = best_time
    collision_time_is_due = unadjusted_collision_time <= _COLLISION_APPROACH_THRESHOLD_S
    if collision_time_is_due:
        next_collision_time = unadjusted_collision_time
    else:
        next_collision_time = _COLLISION_APPROACH_FRACTION * unadjusted_collision_time

    stop_or_frame = _fmin(next_stop_time, max_frame_time)
    next_event_is_collision = collision_time_is_due and (
        unadjusted_collision_time <= stop_or_frame
        and unadjusted_collision_time < next_exit_time
    )
    time_to_next_event = _fmin(next_collision_time, _fmin(next_exit_time, stop_or_frame))
    if not np.isfinite(time_to_next_event):
        time_to_next_event = 0.0

    t = time_to_next_event
    t_sq = t * t
    for i in range(num_stones):
        v_i = v[i]
        exit_time = boundary_time(x[i], y[i], v_i, theta[i], rot[i])
        if v_i == 0.0:
            distance_traveled = 0.0
        else:
            distance_traveled = v_i * t - _HALF_MU_G_NB * t_sq

        if rot[i] == 0.0:
            theta_new = theta[i] + 0.0
            dx_move = cs[i] * distance_traveled
            dy_move = sn[i] * distance_traveled
        else:
            c = rot[i] / _R_P_NB * _FRAC_NB
            theta_new = theta[i] + c * distance_traveled
            sin_new = math.sin(theta_new)
            cos_new = _cos(theta_new)
            dx_move = (sin_new - sn[i]) / c
            dy_move = (cs[i] - cos_new) / c
        if event_stats is not None and event_stats[0] == 0.0 and v_i > 0.0:
            event_stats[1] += distance_traveled
        x[i] = x[i] + dx_move
        y[i] = y[i] + dy_move
        theta[i] = theta_new
        v[i] = _fmax(v_i - _MU_G_NB * t, 0.0)
        if np.isfinite(exit_time) and exit_time <= t:
            x[i] = _NOT_IN_PLAY_NB
            y[i] = _NOT_IN_PLAY_NB
            v[i] = 0.0
            theta[i] = 0.0

    collision_occurred = False
    if next_event_is_collision:
        first = best_j
        second = best_i
        dxx = x[first] - x[second]
        dyy = y[first] - y[second]
        if dxx * dxx + dyy * dyy < _COLLISION_CHECK_NB:
            if event_stats is not None and event_stats[0] == 0.0:
                event_stats[2] = first
                event_stats[3] = second
                event_stats[4] = x[first]
                event_stats[5] = y[first]
                event_stats[6] = x[second]
                event_stats[7] = y[second]
                event_stats[8] = v[first]
                event_stats[9] = theta[first]
                event_stats[10] = v[second]
                event_stats[11] = theta[second]
            _apply_collision_in_place(x, y, v, theta, first, second)
            if event_stats is not None:
                if event_stats[0] == 0.0:
                    event_stats[12] = v[first]
                    event_stats[13] = theta[first]
                    event_stats[14] = v[second]
                    event_stats[15] = theta[second]
                event_stats[0] += 1.0
            collision_occurred = True

    return time_to_next_event, collision_occurred


@njit(cache=True)
def _apply_collision_in_place(x, y, v, theta, first, second):
    x1 = x[first]
    y1 = y[first]
    v1 = v[first]
    theta1 = theta[first]
    x2 = x[second]
    y2 = y[second]
    v2 = v[second]
    theta2 = theta[second]

    phi = math.atan2(y2 - y1, x2 - x1)
    cos_phi = _cos(phi)
    sin_phi = math.sin(phi)
    new_xvel1 = v2 * cos_phi * _cos(theta2 - phi) - v1 * sin_phi * math.sin(
        theta1 - phi
    )
    new_yvel1 = v2 * sin_phi * _cos(theta2 - phi) + v1 * cos_phi * math.sin(
        theta1 - phi
    )
    new_xvel2 = v1 * cos_phi * _cos(theta1 - phi) - v2 * sin_phi * math.sin(
        theta2 - phi
    )
    new_yvel2 = v1 * sin_phi * _cos(theta1 - phi) + v2 * cos_phi * math.sin(
        theta2 - phi
    )
    v[first] = math.sqrt(new_xvel1 * new_xvel1 + new_yvel1 * new_yvel1)
    theta[first] = math.atan2(new_yvel1, new_xvel1)
    v[second] = math.sqrt(new_xvel2 * new_xvel2 + new_yvel2 * new_yvel2)
    theta[second] = math.atan2(new_yvel2, new_xvel2)


@njit(cache=True)
def _sim_is_moving(v):
    # Mirrors ``np.max(v) > 0``: a NaN velocity makes the max NaN, so the sim
    # counts as stopped.
    largest = -np.inf
    for i in range(v.shape[0]):
        if math.isnan(v[i]):
            return False
        if v[i] > largest:
            largest = v[i]
    return largest > 0.0


@njit(cache=True)
def _remove_outside_sim(x, y, v, theta):
    for i in range(x.shape[0]):
        if x[i] != _NOT_IN_PLAY_NB and outside_sheet(x[i], y[i]):
            x[i] = _NOT_IN_PLAY_NB
            y[i] = _NOT_IN_PLAY_NB
            v[i] = 0.0
            theta[i] = 0.0


# ── Parallel kernels over sims ───────────────────────────────────────────────
@njit(parallel=True, cache=True)
def _run_to_next_kernel(x, y, v, theta, rot, max_frame_time, times, cs_all, sn_all):
    num_sims = x.shape[0]
    for s in prange(num_sims):
        _remove_outside_sim(x[s], y[s], v[s], theta[s])
        _separate_sim(x[s], y[s])
        _remove_outside_sim(x[s], y[s], v[s], theta[s])
        if _sim_is_moving(v[s]):
            times[s], _ = _step_sim(
                x[s], y[s], v[s], theta[s], rot[s], cs_all[s], sn_all[s],
                max_frame_time,
            )
        else:
            times[s] = max_frame_time


@njit(parallel=True, cache=True)
def _run_until_stopping_kernel(x, y, v, theta, rot, max_frame_time, cs_all, sn_all):
    num_sims = x.shape[0]
    for s in prange(num_sims):
        cs = cs_all[s]
        sn = sn_all[s]
        while True:
            _remove_outside_sim(x[s], y[s], v[s], theta[s])
            _separate_sim(x[s], y[s])
            _remove_outside_sim(x[s], y[s], v[s], theta[s])
            if not _sim_is_moving(v[s]):
                break
            _, _ = _step_sim(
                x[s], y[s], v[s], theta[s], rot[s], cs, sn, max_frame_time
            )


@njit(parallel=True, cache=True)
def _run_until_stopping_collision_stats_kernel(
    x, y, v, theta, rot, max_frame_time, cs_all, sn_all, event_stats
):
    for s in prange(x.shape[0]):
        cs = cs_all[s]
        sn = sn_all[s]
        sim_stats = event_stats[s]
        while True:
            _remove_outside_sim(x[s], y[s], v[s], theta[s])
            _separate_sim(x[s], y[s])
            _remove_outside_sim(x[s], y[s], v[s], theta[s])
            if not _sim_is_moving(v[s]):
                break
            _, _ = _step_sim(
                x[s], y[s], v[s], theta[s], rot[s], cs, sn,
                max_frame_time, sim_stats,
            )


@njit(parallel=True, cache=True)
def _separate_all_kernel(x, y):
    for s in prange(x.shape[0]):
        _separate_sim(x[s], y[s])


# ── Public API (same signatures as deprecated.physics_numba) ────────────────────────────
def _float64_work_array(arr):
    """Return (work, copied). ``work`` is a C-contiguous float64 array."""
    work = np.ascontiguousarray(arr, dtype=np.float64)
    return work, work is not arr


def _work_arrays(sheet_states: SheetStates):
    x, x_copied = _float64_work_array(sheet_states.x)
    y, y_copied = _float64_work_array(sheet_states.y)
    v, v_copied = _float64_work_array(sheet_states.velocities.v)
    theta, theta_copied = _float64_work_array(sheet_states.velocities.theta)
    # Keep this small integer array in its original dtype instead of making a
    # float64 copy of every rotation direction on each physics call.
    rot = np.ascontiguousarray(sheet_states.rotation_directions)
    copied = (x_copied, y_copied, v_copied, theta_copied)
    return (x, y, v, theta, rot), copied


def _write_back(sheet_states: SheetStates, work, copied):
    x, y, v, theta, _ = work
    x_copied, y_copied, v_copied, theta_copied = copied
    if x_copied:
        sheet_states.x[...] = x
    if y_copied:
        sheet_states.y[...] = y
    if v_copied:
        sheet_states.velocities.v[...] = v
    if theta_copied:
        sheet_states.velocities.theta[...] = theta


def apply_collision(*, x1, y1, v1, theta1, x2, y2, v2, theta2):
    phi = np.arctan2(y2 - y1, x2 - x1)
    new_xvel1 = v2 * np.cos(phi) * np.cos(theta2 - phi) - v1 * np.sin(phi) * np.sin(
        theta1 - phi
    )
    new_yvel1 = v2 * np.sin(phi) * np.cos(theta2 - phi) + v1 * np.cos(phi) * np.sin(
        theta1 - phi
    )
    new_xvel2 = v1 * np.cos(phi) * np.cos(theta1 - phi) - v2 * np.sin(phi) * np.sin(
        theta2 - phi
    )
    new_yvel2 = v1 * np.sin(phi) * np.cos(theta1 - phi) + v2 * np.cos(phi) * np.sin(
        theta2 - phi
    )
    return {
        "v1": np.sqrt(new_xvel1**2 + new_yvel1**2),
        "theta1": np.arctan2(new_yvel1, new_xvel1),
        "v2": np.sqrt(new_xvel2**2 + new_yvel2**2),
        "theta2": np.arctan2(new_yvel2, new_xvel2),
    }


def separate_overlapping_stones(sheet_states: SheetStates) -> SheetStates:
    if sheet_states.x.shape[1] < 2:
        return sheet_states
    work, copied = _work_arrays(sheet_states)
    _separate_all_kernel(work[0], work[1])
    _write_back(sheet_states, work, copied)
    return sheet_states


def run_to_next_collision_or_stop(
    sheet_states: SheetStates,
    max_frame_time: float,
) -> tuple[np.ndarray, SheetStates]:
    num_sims_total = sheet_states.velocities.v.shape[0]
    if sheet_states.x.shape[1] == 0:
        return np.zeros((num_sims_total, 1)), sheet_states

    work, copied = _work_arrays(sheet_states)
    times = np.empty(num_sims_total)
    cs_all = np.empty_like(work[0])
    sn_all = np.empty_like(work[0])
    _run_to_next_kernel(*work, float(max_frame_time), times, cs_all, sn_all)
    _write_back(sheet_states, work, copied)
    return times.reshape((num_sims_total, 1)), sheet_states


def run_until_stopping(*, sheet_states, max_frame_time: float = np.inf) -> SheetStates:
    if sheet_states.x.shape[1] == 0:
        return sheet_states
    work, copied = _work_arrays(sheet_states)
    cs_all = np.empty_like(work[0])
    sn_all = np.empty_like(work[0])
    _run_until_stopping_kernel(*work, float(max_frame_time), cs_all, sn_all)
    _write_back(sheet_states, work, copied)
    return sheet_states


def run_until_stopping_with_collision_stats(
    *, sheet_states: SheetStates, max_frame_time: float = np.inf
) -> tuple[SheetStates, np.ndarray]:
    """Run fused physics while recording collision count and first-impact data.

    Stats columns store count, traveled distance to first impact, colliding
    stone indices, their pre-impact centers and velocities, then their
    post-impact speeds and headings.
    """
    num_sims = sheet_states.x.shape[0]
    event_stats = np.zeros((num_sims, 16), dtype=np.float64)
    if num_sims == 0 or sheet_states.x.shape[1] == 0:
        return sheet_states, event_stats
    work, copied = _work_arrays(sheet_states)
    cs_all = np.empty_like(work[0])
    sn_all = np.empty_like(work[0])
    _run_until_stopping_collision_stats_kernel(
        *work, float(max_frame_time), cs_all, sn_all, event_stats
    )
    _write_back(sheet_states, work, copied)
    return sheet_states, event_stats


# ── Eager warm-up: pay the cache-load cost at import time, not first sim call ─
def _warmup_jit():
    _x = np.array([[0.0, 1.0, 3.0], [0.5, 0.5, 2.0]])
    _y = np.array([[0.0, 0.2, 0.0], [0.0, 0.0, 0.1]])
    _v = np.array([[1.0, 0.5, 0.0], [0.0, 0.0, 0.0]])
    _theta = np.zeros((2, 3))
    _rot = np.array([[1, -1, 0], [0, 0, 0]], dtype=np.int64)
    _cs = np.empty_like(_x)
    _sn = np.empty_like(_x)
    _times = np.empty(2)
    _run_to_next_kernel(
        _x.copy(), _y.copy(), _v.copy(), _theta.copy(), _rot, 1.0, _times,
        _cs.copy(), _sn.copy(),
    )
    _run_until_stopping_kernel(
        _x.copy(), _y.copy(), _v.copy(), _theta.copy(), _rot, np.inf,
        _cs.copy(), _sn.copy(),
    )
    _run_until_stopping_collision_stats_kernel(
        _x.copy(), _y.copy(), _v.copy(), _theta.copy(), _rot, np.inf,
        _cs.copy(), _sn.copy(), np.zeros((2, 16), dtype=np.float64),
    )
    _separate_all_kernel(_x.copy(), _y.copy())


_warmup_jit()
