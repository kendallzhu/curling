"""Benchmark the parallel Numba throw-angle bounds solver.

Example::

    venv/bin/python scratch/benchmark_throw_collision_bounds.py \
        --num-pairs 500000 --repeats 3
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

repo_root = Path.cwd().resolve()
while not (repo_root / "data_generation.py").exists():
    if repo_root.parent == repo_root:
        raise RuntimeError("Could not find repository root (data_generation.py)")
    repo_root = repo_root.parent
sys.path.insert(0, str(repo_root))

from constants import (
    SHEET_H_M,
    SHEET_W_M,
    STONE_RADIUS_M,
    starting_release_point,
)
from scratch.throw_collision_bounds import collision_angle_ranges_numba


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-pairs", type=int, default=500_000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--threads", type=int)
    args = parser.parse_args()
    if args.num_pairs < 1 or args.repeats < 1:
        parser.error("--num-pairs and --repeats must be positive")

    from numba import get_num_threads, set_num_threads

    if args.threads is not None:
        set_num_threads(args.threads)

    rng = np.random.default_rng(args.seed)
    positions = np.empty((args.num_pairs, 2), dtype=np.float64)
    positions[:, 0] = rng.uniform(
        starting_release_point + 2 * STONE_RADIUS_M,
        SHEET_W_M - 2 * STONE_RADIUS_M,
        args.num_pairs,
    )
    positions[:, 1] = rng.uniform(
        STONE_RADIUS_M,
        SHEET_H_M - STONE_RADIUS_M,
        args.num_pairs,
    )
    turns = rng.choice(np.array([-1, 1], dtype=np.int8), args.num_pairs)

    # Compile before timing. Each row is one random resting-stone/curl pair.
    warm_count = min(args.num_pairs, 1024)
    collision_angle_ranges_numba(positions[:warm_count], turns[:warm_count])
    elapsed = []
    valid_counts = []
    for _ in range(args.repeats):
        started = time.perf_counter()
        _, _, found = collision_angle_ranges_numba(positions, turns)
        elapsed.append(time.perf_counter() - started)
        valid_counts.append(int(np.count_nonzero(found)))

    median_seconds = float(np.median(elapsed))
    pair_rate = args.num_pairs / median_seconds
    interval_rate = float(np.median(valid_counts)) / median_seconds
    print(f"pairs: {args.num_pairs:,}; repeats: {args.repeats}; seed: {args.seed}")
    print(f"Numba threads: {get_num_threads()}")
    print(f"median batch time: {median_seconds:.4f} s")
    print(f"input pairs per second: {pair_rate:,.0f}")
    print(f"valid angle intervals per second: {interval_rate:,.0f}")
    print(f"mean interval hit rate: {np.mean(valid_counts) / args.num_pairs:.1%}")


if __name__ == "__main__":
    main()
