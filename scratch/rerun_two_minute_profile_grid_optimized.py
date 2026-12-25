"""Repeat the 20×20 two-minute self-play profile after grid physics optimization."""

from scratch import profile_two_minute_self_play_20x20_2026_12_24 as profile


profile.RUN_NAME = (
    "self_play_fused_uncapped_20x20_1000games_2iters_2026-12-24_grid_optimized"
)


if __name__ == "__main__":
    profile.main()
