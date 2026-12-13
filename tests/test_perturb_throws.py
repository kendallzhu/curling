import numpy as np

import bot


def test_perturb_throws_should_only_change_angle_and_speed_by_allowed_outcomes():
    n = 2000
    throws = bot.Throws(
        angle_deg=np.full(n, 10.0),
        speed=np.full(n, 2.2),
        turn=np.zeros(n, dtype=int),
        team=np.zeros(n, dtype=int),
    )
    out = bot.perturb_throws(throws, rng=np.random.default_rng(0))
    perturbations = bot.DEFAULT_THROW_PERTURBATIONS
    allowed = set(zip(perturbations.angle_offsets_deg, np.round(perturbations.speed_offsets, 6)))
    actual = set(zip(np.round(out.angle_deg - 10.0, 6), np.round(out.speed - 2.2, 6)))
    assert actual == allowed
    assert np.array_equal(out.turn, throws.turn)
    np.testing.assert_allclose(out.y_val, 2.5 + 9 * np.tan(np.deg2rad(out.angle_deg)))
    assert np.any(out.y_val != throws.y_val)
