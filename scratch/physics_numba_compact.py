"""Experimental active-simulation compaction for the Numba physics backend."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from deprecated import physics_numba
import state


@dataclass
class CompactionStats:
    steps: int = 0
    compaction_checks: int = 0
    compactions: int = 0
    compacted_sims: int = 0
    batch_rows_advanced: int = 0
    peak_batch_sims: int = 0
    compaction_seconds: float = 0.0


def _copy_rows(destination: state.SheetStates, dest_rows: np.ndarray,
               source: state.SheetStates, source_rows: np.ndarray) -> None:
    destination.x[dest_rows] = source.x[source_rows]
    destination.y[dest_rows] = source.y[source_rows]
    destination.rotation_directions[dest_rows] = source.rotation_directions[source_rows]
    destination.velocities.v[dest_rows] = source.velocities.v[source_rows]
    destination.velocities.theta[dest_rows] = source.velocities.theta[source_rows]


def run_until_stopping_compact(
    *,
    sheet_states: state.SheetStates,
    k: int,
    m: int,
    max_frame_time: float = np.inf,
    compact_after_first_step: bool = False,
    return_stats: bool = False,
):
    """Run the standard stepping kernel, periodically removing stopped sims.

    On every ``k``th global step, stopped rows are copied to their original
    positions and removed from the working batch if at least ``m`` rows remain
    in that batch. The returned state arrays keep their original row order.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if m <= 0:
        raise ValueError("m must be positive")

    num_sims = sheet_states.x.shape[0]
    finished = state.SheetStates(
        first_team=sheet_states.first_team.copy(),
        x=np.empty_like(sheet_states.x),
        y=np.empty_like(sheet_states.y),
        rotation_directions=np.empty_like(sheet_states.rotation_directions),
        velocities=state.Velocities(
            v=np.empty_like(sheet_states.velocities.v),
            theta=np.empty_like(sheet_states.velocities.theta),
        ),
    )
    original_rows = np.arange(num_sims)
    stats = CompactionStats(peak_batch_sims=num_sims)
    working = sheet_states

    physics_numba.separate_overlapping_stones(working)
    while working.velocities.v.size and np.max(working.velocities.v) > 0:
        _, working = physics_numba.run_to_next_collision_or_stop(
            sheet_states=working, max_frame_time=max_frame_time
        )
        stats.steps += 1
        stats.batch_rows_advanced += working.x.shape[0]

        if not (
            (compact_after_first_step and stats.steps == 1)
            or stats.steps % k == 0
        ):
            continue
        compaction_started = perf_counter()
        stats.compaction_checks += 1
        if working.x.shape[0] >= m:
            is_done = np.max(working.velocities.v, axis=1) == 0
            done_rows = np.flatnonzero(is_done)
            if done_rows.size:
                _copy_rows(finished, original_rows[done_rows], working, done_rows)
                keep_rows = np.flatnonzero(~is_done)
                stats.compactions += 1
                stats.compacted_sims += int(done_rows.size)
                working = state.take_sheet_states(working, keep_rows)
                original_rows = original_rows[keep_rows]
        stats.compaction_seconds += perf_counter() - compaction_started

    if original_rows.size:
        _copy_rows(
            finished, original_rows, working, np.arange(working.x.shape[0])
        )
    return (finished, stats) if return_stats else finished
