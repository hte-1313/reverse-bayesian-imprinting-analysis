
import numpy as np
import pytest

from rbia import ImprintModel, posterior_entropy


def test_entropy_known_distributions():
    p = [[1.0, 0.0], [0.5, 0.5], [0.75, 0.25]]
    expected = [0.0, np.log(2), -0.75 * np.log(0.75) - 0.25 * np.log(0.25)]
    np.testing.assert_allclose(posterior_entropy(p), expected)


def test_entropy_empty_and_single_history():
    assert posterior_entropy(np.empty((0, 3))).shape == (0,)
    np.testing.assert_array_equal(posterior_entropy([[1.0], [1.0]]), [0, 0])


def test_entropy_permutation_and_input_preservation():
    p = np.array([[0.1, 0.3, 0.6], [0.0, 0.5, 0.5]])
    original = p.copy()
    np.testing.assert_allclose(posterior_entropy(p), posterior_entropy(p[:, ::-1]))
    np.testing.assert_array_equal(p, original)


def test_entropy_missing_observations():
    model = ImprintModel([[0.0], [4.0]], 1.0)
    p = model.predict_proba([[np.nan], [0.0]])
    entropy = posterior_entropy(p)
    assert entropy[0] == pytest.approx(np.log(2))
    assert 0 <= entropy[1] < entropy[0]


def test_entropy_subnormal_probability():
    tiny = np.nextafter(0.0, 1.0)

    with np.errstate(all="raise"):
        result = posterior_entropy([[1.0, tiny]])

    assert np.isfinite(result[0])
    assert result[0] > 0


@pytest.mark.parametrize(
    "p",
    [
        1.0,
        [0.5, 0.5],
        np.empty((2, 0)),
        [[0.0, 0.0]],
        [[0.2, 0.2]],
        [[0.8, 0.8]],
        [[-0.1, 1.1]],
        [[np.nan, 0.5]],
        [[np.inf, 0.0]],
        [[True, False]],
        [[1 + 0j, 0]],
        np.ma.array([[0.5, 0.5]], mask=[[True, False]]),
    ],
)
def test_entropy_invalid_probabilities(p):
    with pytest.raises(ValueError):
        posterior_entropy(p)
