import numpy as np

import self_play_training
import state


def test_evaluation_search_seed_is_stable_and_separate_by_stream():
    odd_seed = self_play_training._evaluation_search_seed(2026, "single_odd")
    assert odd_seed == self_play_training._evaluation_search_seed(2026, "single_odd")
    assert odd_seed != self_play_training._evaluation_search_seed(2026, "single_even")
    assert odd_seed != self_play_training._evaluation_search_seed(2026, "parity_odd")


def test_policy_rollout_uses_its_seeded_grid_searcher(monkeypatch):
    draws = []

    def fake_greedy_throw(sheet_states, searcher):
        draws.append(int(searcher.rng.integers(0, 2**32)))
        n = sheet_states.x.shape[0]
        return state.Throws(
            angle_deg=np.zeros(n),
            speed=np.zeros(n),
            turn=np.zeros(n, dtype=int),
            y_val=np.zeros(n),
            team=np.zeros(n, dtype=int),
        )

    monkeypatch.setattr(self_play_training, "_greedy_grid_throw", fake_greedy_throw)
    monkeypatch.setattr(
        self_play_training,
        "perturb_throws",
        lambda throws, perturbations, rng: throws,
    )
    monkeypatch.setattr(
        self_play_training.seq.cached_physics,
        "run_until_stopping",
        lambda *, sheet_states, throws: sheet_states,
    )
    monkeypatch.setattr(
        self_play_training.scoring,
        "get_net_score_for_team",
        lambda sheet_states, team: np.zeros(sheet_states.x.shape[0]),
    )

    empty = np.zeros((1, 0))
    initial_states = state.SheetStates(
        first_team=np.zeros(1, dtype=int),
        x=empty,
        y=empty,
        velocities=state.Velocities(v=empty, theta=empty),
        rotation_directions=np.zeros((1, 0), dtype=int),
    )

    def run(seed):
        draws.clear()
        self_play_training._rollout_policy_group(
            initial_states,
            model=None,
            normalizer=None,
            model_turns=frozenset(),
            model_team=0,
            grid_size=(1, 1, 1),
            max_stones=2,
            record_throws=False,
            search_seed=seed,
        )
        return tuple(draws)

    assert run(1234) == run(1234)
    assert run(1234) != run(1235)
