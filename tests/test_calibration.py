
import numpy as np
import pytest

from rbia.calibration import fit_temperature, temperature_scale

def test_known_temperature():
    p = np.tile([0.9, 0.1], (4, 1))
    y = [0, 0, 0, 1]

    assert fit_temperature(p, y) == pytest.approx(2.0)

    np.testing.assert_allclose(
        temperature_scale(p, 2),
        np.tile([0.75, 0.25], (4, 1)),
    )


def test_scaling_identity_and_support():
    p = np.array([[0.8, 0.2, 0.0], [0.1, 0.3, 0.6]])
    original = p.copy()

    np.testing.assert_allclose(temperature_scale(p, 1), p)

    q = temperature_scale(p, 2)

    np.testing.assert_allclose(q.sum(axis=1), 1)
    np.testing.assert_array_equal(q.argmax(axis=1), p.argmax(axis=1))

    assert q[0, 2] == 0

    np.testing.assert_array_equal(p, original)


def test_boundary_and_flat_objective():
    p = [[0.9, 0.1], [0.9, 0.1]]

    assert fit_temperature(p, [0, 0]) == 0.05
    assert fit_temperature(p, [1, 1]) == 20.0

    assert fit_temperature(
        [[0.5, 0.5], [0.5, 0.5]], [0, 1]
    ) == 1.0


def test_extreme_and_empty():
    tiny = np.nextafter(0.0, 1.0)

    with np.errstate(all="raise"):
        q = temperature_scale([[1.0, tiny, 0.0]], 20)

        assert q[0, 1] > 0
        assert q[0, 2] == 0

        assert fit_temperature(
            [[1.0, tiny], [1.0, tiny]], [0, 1]
        ) == 20

        assert temperature_scale(
            np.empty((0, 2)), 1
        ).shape == (0, 2)


@pytest.mark.parametrize(
    "p",
    [
        [],
        [[1]],
        [[0.2, 0.2]],
        [[-1, 2]],
        [[np.nan, 0.5]],
        [[True, False]],
    ],
)
def test_invalid_probabilities(p):
    with pytest.raises(ValueError):
        temperature_scale(p, 1)


@pytest.mark.parametrize(
    "t",
    [0, -1, 21, np.nan, np.inf, True, [1]],
)
def test_invalid_temperature(t):
    with pytest.raises(ValueError):
        temperature_scale([[0.5, 0.5]], t)


@pytest.mark.parametrize(
    "labels",
    [
        [0],
        [0, 2],
        [-1, 0],
        [0.0, 1.0],
        [True, False],
    ],
)
def test_invalid_labels(labels):
    with pytest.raises(ValueError):
        fit_temperature(
            [[0.5, 0.5], [0.5, 0.5]],
            labels,
        )


def test_zero_true_class():
    with pytest.raises(ValueError):
        fit_temperature(
            [[1, 0], [0.5, 0.5]],
            [1, 0],
        )
