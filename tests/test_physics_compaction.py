import numpy as np

import physics_numba
import state


def _original_run_until_stopping(*, sheet_states, max_frame_time=np.inf):
    physics_numba.separate_overlapping_stones(sheet_states)
    while np.max(sheet_states.velocities.v) > 0:
        _, sheet_states = physics_numba.run_to_next_collision_or_stop(
            sheet_states=sheet_states, max_frame_time=max_frame_time
        )
    return sheet_states


def _assert_bitwise_equal(left, right):
    for a, b in (
        (left.x, right.x),
        (left.y, right.y),
        (left.velocities.v, right.velocities.v),
        (left.velocities.theta, right.velocities.theta),
    ):
        assert np.array_equal(np.ascontiguousarray(a).view(np.uint64),
                              np.ascontiguousarray(b).view(np.uint64))
    assert np.array_equal(left.first_team, right.first_team)
    assert np.array_equal(left.rotation_directions, right.rotation_directions)


def test_production_compaction_matches_original_loop_bitwise_and_in_place():
    num_sims = 2_000
    speeds = np.full((num_sims, 1), 2.0)
    speeds[:800] = 0.001  # These rows stop on the first frame.
    base = state.SheetStates(
        first_team=np.arange(num_sims) % 2,
        x=np.linspace(20.0, 21.0, num_sims).reshape(num_sims, 1),
        y=np.full((num_sims, 1), 2.5),
        rotation_directions=np.zeros((num_sims, 1), dtype=int),
        velocities=state.Velocities(
            v=speeds, theta=np.zeros((num_sims, 1))
        ),
    )
    reference_input = state.take_sheet_states(base, np.arange(num_sims))
    compact_input = state.take_sheet_states(base, np.arange(num_sims))

    expected = _original_run_until_stopping(
        sheet_states=reference_input, max_frame_time=0.05
    )
    actual = physics_numba.run_until_stopping(
        sheet_states=compact_input, max_frame_time=0.05
    )

    assert actual is compact_input
    _assert_bitwise_equal(actual, expected)
