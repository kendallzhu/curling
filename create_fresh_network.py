#!/usr/bin/env venv/bin/python
"""Create a fresh randomly initialized network checkpoint for a new self-play run."""

import sys
from pathlib import Path

# Add repo root to path
repo_root = Path(__file__).parent
sys.path.insert(0, str(repo_root))

import numpy as np
import sequential_training as seq
import curling_nn
import dataset


def create_fresh_network(
    run_name: str,
    num_stones_per_side: int = 5,
    seed: int = 42,
    hidden_layer_size: int = 20,
):
    """Create and save a fresh randomly initialized network checkpoint.

    Args:
        run_name: Name for the run (e.g., "2026-12-13_fresh_random_v1")
        num_stones_per_side: Number of stones per side (default: 5)
        seed: Random seed for initialization (default: 42)
        hidden_layer_size: Hidden layer size (default: 20)
    """
    max_stones = 2 * num_stones_per_side

    print(f"Creating fresh network checkpoint:")
    print(f"  Run name: {run_name}")
    print(f"  Stones per side: {num_stones_per_side}")
    print(f"  Max stones: {max_stones}")
    print(f"  Seed: {seed}")
    print(f"  Hidden layer size: {hidden_layer_size}")

    # Create fresh network with random initialization
    model = seq.make_model(
        seed=seed,
        max_stones=max_stones,
        num_stones_per_side=num_stones_per_side,
        hidden_layer_size=hidden_layer_size,
    )

    # Create trivial normalizer (will be refit during training)
    feature_width = curling_nn.value_feature_width(max_stones)
    normalizer = dataset.Normalizer(
        feature_means=np.zeros(feature_width),
        feature_stdevs=np.ones(feature_width),
    )

    # Save initial checkpoint
    weights_dir = repo_root / "weights" / "self_play" / run_name / "checkpoints"
    weights_dir.mkdir(parents=True, exist_ok=True)
    initial_path = weights_dir / "m_0.npz"

    curling_nn.write_v_weights(initial_path, model, normalizer)
    print(f"\n✓ Created: {initial_path}")
    print(f"  Checkpoint size: {initial_path.stat().st_size / 1024:.1f} KB")
    print(f"\nTo use this in self-play training:")
    print(f"  initial_model_path = Path('{initial_path}')")
    print(f"  initial_dataset_path = None")
    print(f"  model_vs_greedy_game_fraction = 1.0")
    print(f"  model_vs_plain_greedy_game_fraction = 0.0")

    return initial_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Create a fresh randomly initialized network checkpoint."
    )
    parser.add_argument(
        "run_name",
        help="Name for the run (e.g., 2026-12-13_fresh_random_v1)",
    )
    parser.add_argument(
        "--num-stones-per-side",
        type=int,
        default=5,
        help="Number of stones per side (default: 5)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for initialization (default: 42)",
    )
    parser.add_argument(
        "--hidden-layer-size",
        type=int,
        default=20,
        help="Hidden layer size (default: 20)",
    )

    args = parser.parse_args()

    path = create_fresh_network(
        run_name=args.run_name,
        num_stones_per_side=args.num_stones_per_side,
        seed=args.seed,
        hidden_layer_size=args.hidden_layer_size,
    )
