"""Bit-for-bit equivalence check: physics_numba vs physics_numba_fused.

Usage: python scratch/fused_physics_bitcheck.py [--sims N] [--seed S]
"""

import argparse
import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from deprecated import physics_numba  # noqa: E402
import physics_numba_fused  # noqa: E402
import state  # noqa: E402
from constants import NOT_IN_PLAY_X  # noqa: E402


def _bits(a):
    return np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)


def _assert_same_states(a, b, label):
    for name, pa, pb in [
        ("x", a.x, b.x),
        ("y", a.y, b.y),
        ("v", a.velocities.v, b.velocities.v),
        ("theta", a.velocities.theta, b.velocities.theta),
    ]:
        mismatches = np.count_nonzero(_bits(pa) != _bits(pb))
        if mismatches:
            raise AssertionError(f"{label}: {mismatches} bit mismatches in {name}")


def _clone(s):
    return copy.deepcopy(s)


def _realistic_states(num_sims, num_stones, rng):
    """Boards built the way the bot builds them: throw, run to rest, repeat."""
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
    # One more throw, left unrun so the last stone is in motion.
    return state.add_new_stone_raw(
        old_stones=sheet,
        rotation_directions=rng.choice([-1, 1], size=num_sims),
        v_0=rng.normal(2.5, 0.3, size=num_sims),
        theta_0=rng.uniform(-0.05, 0.05, size=num_sims),
        y_0=np.zeros(num_sims),
        team=np.zeros(num_sims),
    )


def _stress_states(num_sims, num_stones, rng):
    """Random boards that exercise edge cases: ties, placeholders, overlaps."""
    x = rng.uniform(-1.0, 1.0, size=(num_sims, num_stones)) + 40.0
    y = rng.uniform(-2.0, 2.0, size=(num_sims, num_stones))
    v = rng.uniform(0.0, 3.0, size=(num_sims, num_stones))
    theta = rng.uniform(-np.pi, np.pi, size=(num_sims, num_stones))
    rot = rng.choice([-1, 0, 1], size=(num_sims, num_stones))

    # Some stones at rest, some exactly zero velocity with signed-zero theta.
    v[rng.random(v.shape) < 0.3] = 0.0
    theta[rng.random(theta.shape) < 0.05] = -0.0
    # Stones placed in a tight cluster to force overlaps and near-zero times.
    cluster = rng.random(x.shape) < 0.25
    x[cluster] = 40.0 + rng.uniform(-0.05, 0.05, size=cluster.sum())
    y[cluster] = rng.uniform(-0.05, 0.05, size=cluster.sum())
    # Not-in-play placeholder columns.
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


def _check_until_stopping(base, label):
    ref = physics_numba.run_until_stopping(sheet_states=_clone(base))
    fused = physics_numba_fused.run_until_stopping(sheet_states=_clone(base))
    _assert_same_states(ref, fused, f"run_until_stopping[{label}]")


def _check_to_next(base, max_frame_time, label):
    ref_state = _clone(base)
    fused_state = _clone(base)
    ref_times, ref_state = physics_numba.run_to_next_collision_or_stop(
        sheet_states=ref_state, max_frame_time=max_frame_time
    )
    fused_times, fused_state = physics_numba_fused.run_to_next_collision_or_stop(
        sheet_states=fused_state, max_frame_time=max_frame_time
    )
    if ref_times.shape != fused_times.shape:
        raise AssertionError(f"run_to_next[{label}]: time shape mismatch")
    if np.count_nonzero(_bits(ref_times) != _bits(fused_times)):
        raise AssertionError(f"run_to_next[{label}]: time bits differ")
    _assert_same_states(ref_state, fused_state, f"run_to_next[{label}]")


def _check_separate(base, label):
    ref = physics_numba.separate_overlapping_stones(_clone(base))
    fused = physics_numba_fused.separate_overlapping_stones(_clone(base))
    _assert_same_states(ref, fused, f"separate[{label}]")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sims", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    checks = 0
    for num_stones in [1, 2, 3, 5, 8, 12, 16]:
        base = _realistic_states(args.sims, num_stones, rng)
        label = f"realistic n={num_stones}"
        _check_until_stopping(base, label)
        _check_separate(base, label)
        for maxf in [np.inf, 0.1, 0.02]:
            _check_to_next(base, maxf, f"{label} maxf={maxf}")
            checks += 1
        checks += 2

    for num_stones in [1, 2, 4, 7, 10, 16]:
        base = _stress_states(args.sims, num_stones, rng)
        label = f"stress n={num_stones}"
        _check_until_stopping(base, label)
        _check_separate(base, label)
        for maxf in [np.inf, 0.05, 1e-3]:
            _check_to_next(base, maxf, f"{label} maxf={maxf}")
            checks += 1
        checks += 2

    print(f"bit-for-bit identical across {checks} checked batches "
          f"({args.sims} sims each)")


if __name__ == "__main__":
    main()
