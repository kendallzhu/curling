"""Timing comparison: physics_numba vs physics_numba_optimized vs physics_numba_fused.

Each repetition times one ``run_until_stopping`` call on a copy of the same
boards. Implementations are interleaved per repetition to reduce drift.

Usage: python scratch/fused_physics_benchmark.py [--sims N] [--stones K] [--reps R]
"""

import argparse
import copy
import sys
import time
from pathlib import Path

import math

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from deprecated import physics_numba  # noqa: E402
import physics_numba_fused  # noqa: E402
import physics_numba_optimized  # noqa: E402
import state  # noqa: E402


def _board(num_sims, num_stones, seed):
    rng = np.random.default_rng(seed)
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
    return sheet


def _summary(times):
    # Normal-approximation 95% CI half-width; adequate for >= 20 repetitions.
    times = np.asarray(times)
    mean = times.mean()
    sem = times.std(ddof=1) / math.sqrt(len(times))
    return mean, 1.96 * sem


def _welch_p(a, b):
    # Two-sided Welch t-test with a normal approximation to the p-value.
    a = np.asarray(a)
    b = np.asarray(b)
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    t_stat = (a.mean() - b.mean()) / se
    return math.erfc(abs(t_stat) / math.sqrt(2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sims", type=int, default=2000)
    parser.add_argument("--stones", type=int, default=16)
    parser.add_argument("--reps", type=int, default=20)
    args = parser.parse_args()

    impls = {
        "physics_numba": physics_numba.run_until_stopping,
        "physics_numba_optimized": physics_numba_optimized.run_until_stopping,
        "physics_numba_fused": physics_numba_fused.run_until_stopping,
    }
    base = _board(args.sims, args.stones, seed=0)

    # Warm up every implementation (JIT, caches, thread pool).
    for fn in impls.values():
        fn(sheet_states=copy.deepcopy(base))

    times = {name: [] for name in impls}
    for _ in range(args.reps):
        for name, fn in impls.items():
            sheet = copy.deepcopy(base)
            start = time.perf_counter()
            fn(sheet_states=sheet)
            times[name].append(time.perf_counter() - start)

    print(f"sims={args.sims} stones={args.stones} reps={args.reps}")
    ref = np.asarray(times["physics_numba"])
    for name, samples in times.items():
        mean, half = _summary(samples)
        print(f"{name:26s} mean {mean*1e3:9.1f} ms  95% CI ±{half*1e3:6.1f} ms")
        if name != "physics_numba":
            ratio = ref.mean() / np.mean(samples)
            p_val = _welch_p(ref, samples)
            print(f"{'':26s} speedup vs physics_numba {ratio:5.2f}x  Welch p={p_val:.2e}")


if __name__ == "__main__":
    main()
