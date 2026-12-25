import copy

import numpy as np
import pytest

from deprecated import physics_numba
import physics_numba_fused
import state
from constants import NOT_IN_PLAY_X

pytestmark = pytest.mark.skip(
    reason="Legacy non-fused backend parity checks are deprecated; retained for reference."
)


def _assert_bitwise_equal(a, b):
    for pa, pb in [
        (a.x, b.x),
        (a.y, b.y),
        (a.velocities.v, b.velocities.v),
        (a.velocities.theta, b.velocities.theta),
    ]:
        assert np.array_equal(
            np.ascontiguousarray(pa).view(np.uint64),
            np.ascontiguousarray(pb).view(np.uint64),
        )


def _played_board(num_sims, num_stones, rng):
    sheet = state.empty_board(num_sims)
    for i in range(num_stones):
        sheet = state.add_new_stone_raw(
            old_stones=sheet,
            rotation_directions=rng.choice([-1, 1], size=num_sims),
            v_0=rng.normal(2.0, 0.3, size=num_sims),
            theta_0=rng.uniform(-0.05, 0.05, size=num_sims),
            y_0=np.zeros(num_sims),
            team=np.full(num_sims, i % 2),
        )
        sheet = physics_numba.run_until_stopping(sheet_states=sheet)
    return state.add_new_stone_raw(
        old_stones=sheet,
        rotation_directions=rng.choice([-1, 1], size=num_sims),
        v_0=rng.normal(2.5, 0.3, size=num_sims),
        theta_0=rng.uniform(-0.05, 0.05, size=num_sims),
        y_0=np.zeros(num_sims),
        team=np.zeros(num_sims),
    )


def _random_board(num_sims, num_stones, rng):
    x = rng.uniform(-1.0, 1.0, size=(num_sims, num_stones)) + 40.0
    y = rng.uniform(-2.0, 2.0, size=(num_sims, num_stones))
    v = rng.uniform(0.0, 3.0, size=(num_sims, num_stones))
    theta = rng.uniform(-np.pi, np.pi, size=(num_sims, num_stones))
    rot = rng.choice([-1, 0, 1], size=(num_sims, num_stones))
    v[rng.random(v.shape) < 0.3] = 0.0
    cluster = rng.random(x.shape) < 0.25
    x[cluster] = 40.0 + rng.uniform(-0.05, 0.05, size=cluster.sum())
    y[cluster] = rng.uniform(-0.05, 0.05, size=cluster.sum())
    placeholder = rng.random(x.shape) < 0.1
    x[placeholder] = NOT_IN_PLAY_X
    y[placeholder] = 0.0
    v[placeholder] = 0.0
    return state.SheetStates(
        first_team=np.zeros(num_sims, dtype=int),
        x=x,
        y=y,
        velocities=state.Velocities(v=v, theta=theta),
        rotation_directions=rot,
    )


@pytest.mark.parametrize("num_stones", [1, 2, 5, 9])
def test_run_until_stopping_matches_physics_numba_bitwise(num_stones):
    base = _played_board(60, num_stones, np.random.default_rng(num_stones))
    ref = physics_numba.run_until_stopping(sheet_states=copy.deepcopy(base))
    fused = physics_numba_fused.run_until_stopping(sheet_states=copy.deepcopy(base))
    _assert_bitwise_equal(ref, fused)


@pytest.mark.parametrize("max_frame_time", [np.inf, 0.05])
def test_run_to_next_matches_physics_numba_bitwise(max_frame_time):
    base = _played_board(60, 4, np.random.default_rng(7))
    ref_times, ref = physics_numba.run_to_next_collision_or_stop(
        sheet_states=copy.deepcopy(base), max_frame_time=max_frame_time
    )
    fused_times, fused = physics_numba_fused.run_to_next_collision_or_stop(
        sheet_states=copy.deepcopy(base), max_frame_time=max_frame_time
    )
    assert np.array_equal(ref_times.view(np.uint64), fused_times.view(np.uint64))
    _assert_bitwise_equal(ref, fused)


def test_random_boards_match_physics_numba_bitwise():
    rng = np.random.default_rng(11)
    for num_stones in [3, 7, 12]:
        base = _random_board(40, num_stones, rng)
        ref = physics_numba.run_until_stopping(sheet_states=copy.deepcopy(base))
        fused = physics_numba_fused.run_until_stopping(sheet_states=copy.deepcopy(base))
        _assert_bitwise_equal(ref, fused)
