
import numpy as np
import pytest

from rbia import bootstrap_brier_score


P = np.array([[0.8, 0.2], [0.4, 0.6], [0.7, 0.3]])
Y = np.array([0, 1, 1])


def test_perfect_predictions():
    result = bootstrap_brier_score(
        np.eye(2), [0, 1], seed=1
    )
    assert result == (0, 0, 0)


def test_known_score_and_reference():
    result = bootstrap_brier_score(P, Y, seed=42)

    assert result[0] == pytest.approx(
        (0.08 + 0.32 + 0.98) / 3
    )

    assert result[1] <= result[0] <= result[2]

    paired = bootstrap_brier_score(
        P, Y, reference=P, seed=42
    )

    assert paired == (0, 0, 0)


def test_paired_resampling_and_seed():
    reference = np.full_like(P, 0.5)
    losses = ((P - np.eye(2)[Y]) ** 2).sum(axis=1) - 0.5

    rng = np.random.default_rng(19)
    indices = rng.integers(0, len(P), size=(300, len(P)))

    expected = np.quantile(
        losses[indices].mean(axis=1), [0.025, 0.975]
    )

    result = bootstrap_brier_score(
        P, Y, reference=reference, n_resamples=300, seed=19
    )

    np.testing.assert_allclose(
        result, [losses.mean(), *expected]
    )

    assert result == bootstrap_brier_score(
        P, Y, reference=reference, n_resamples=300, seed=19
    )


def test_inputs_not_modified():
    original = P.copy()
    labels = Y.copy()

    bootstrap_brier_score(P, Y, reference=P, seed=5)

    np.testing.assert_array_equal(P, original)
    np.testing.assert_array_equal(Y, labels)


@pytest.mark.parametrize(
    "p",
    [
        [],
        [[1, 0]],
        [[1], [1]],
        [[-0.1, 1.1], [0.5, 0.5]],
        [[0.2, 0.2], [0.5, 0.5]],
        [[np.nan, 0.5], [0.5, 0.5]],
    ],
)
def test_invalid_probabilities(p):
    with pytest.raises(ValueError):
        bootstrap_brier_score(p, [0, 1])


@pytest.mark.parametrize(
    "y",
    [
        [0, 1],
        [0, 1, 2],
        [-1, 1, 0],
        [0.0, 1.0, 1.0],
        [True, False, True],
    ],
)
def test_invalid_labels(y):
    with pytest.raises(ValueError):
        bootstrap_brier_score(P, y)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_resamples": 1},
        {"n_resamples": True},
        {"confidence": 1},
        {"confidence": 0},
        {"confidence": np.nan},
        {"seed": -1},
        {"reference": np.eye(2)},
    ],
)
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        bootstrap_brier_score(P, Y, **kwargs)
