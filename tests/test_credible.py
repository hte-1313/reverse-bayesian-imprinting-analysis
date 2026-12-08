
import numpy as np
import pytest

from rbia.credible import posterior_credible_set


def test_known_sets():
    p = [[0.6, 0.35, 0.05], [0.96, 0.03, 0.01]]
    expected = [[True, True, False], [True, False, False]]
    np.testing.assert_array_equal(
        posterior_credible_set(p, level=0.9), expected
    )


def test_ties_and_permutation():
    p = np.array([[0.4, 0.3, 0.3, 0.0]])
    original = p.copy()
    mask = posterior_credible_set(p, level=0.6)

    np.testing.assert_array_equal(
        mask, [[True, True, True, False]]
    )
    np.testing.assert_array_equal(
        posterior_credible_set(p[:, ::-1], level=0.6),
        mask[:, ::-1],
    )
    np.testing.assert_array_equal(p, original)


def test_full_support_and_empty():
    tiny = np.nextafter(0.0, 1.0)

    np.testing.assert_array_equal(
        posterior_credible_set([[1.0, tiny, 0.0]], level=1),
        [[True, True, False]],
    )

    assert posterior_credible_set(np.empty((0, 3))).shape == (0, 3)

    np.testing.assert_array_equal(
        posterior_credible_set([[1.0]]), [[True]]
    )


def test_random_mass_and_minimality():
    rng = np.random.default_rng(42)
    p = rng.dirichlet(np.ones(10), size=100)

    mask = posterior_credible_set(p, level=0.95)
    included = np.where(mask, p, 0.0).sum(axis=1)
    smallest = np.where(mask, p, np.inf).min(axis=1)

    assert np.all(included >= 0.95 - 1e-12)
    assert np.all(included - smallest < 0.95)


@pytest.mark.parametrize(
    "p",
    [
        [0.5, 0.5],
        [[0.1, 0.1]],
        [[-0.1, 1.1]],
        [[np.nan, 0.5]],
        [[np.inf, 0]],
        [[True, False]],
        np.empty((2, 0)),
    ],
)
def test_invalid_probabilities(p):
    with pytest.raises(ValueError):
        posterior_credible_set(p)


@pytest.mark.parametrize(
    "level",
    [0, -1, 1.1, np.nan, np.inf, True, [0.9]],
)
def test_invalid_level(level):
    with pytest.raises(ValueError):
        posterior_credible_set([[0.5, 0.5]], level=level)
