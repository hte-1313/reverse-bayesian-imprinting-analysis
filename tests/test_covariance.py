
import numpy as np
import pytest

from rbia._covariance import validate_covariance


@pytest.mark.parametrize(
    "covariance",
    [
        [[4.0]],
        [[1.0, 0.0], [0.0, 4.0]],
        [[4.0, 1.5], [1.5, 2.0]],
        [[4.0, -1.5], [-1.5, 2.0]],
    ],
)
def test_valid_covariance(covariance):
    matrix, factor = validate_covariance(covariance, len(covariance))
    np.testing.assert_array_equal(matrix, covariance)
    np.testing.assert_array_equal(factor, np.tril(factor))
    assert np.all(np.diag(factor) > 0)
    np.testing.assert_allclose(factor @ factor.T, matrix, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "covariance",
    [
        1.0,
        [1.0, 2.0],
        [[1.0]],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[1.0, 0.1], [0.2, 1.0]],
        [[1.0, 1.0], [1.0, 1.0]],
        [[1.0, 2.0], [2.0, 1.0]],
        [[0.0, 0.0], [0.0, 1.0]],
        [[-1.0, 0.0], [0.0, 1.0]],
        [[np.nan, 0.0], [0.0, 1.0]],
        [[np.inf, 0.0], [0.0, 1.0]],
        [[True, False], [False, True]],
        [[1 + 0j, 0], [0, 1]],
        np.ma.array(np.eye(2), mask=[[True, False], [False, False]]),
    ],
)
def test_invalid_covariance(covariance):
    with pytest.raises(ValueError):
        validate_covariance(covariance, 2)


def test_covariance_owns_input():
    original = np.array([[2.0, 0.5], [0.5, 1.0]])
    matrix, factor = validate_covariance(original, 2)
    original[0, 0] = 100.0
    assert matrix[0, 0] == 2.0
    np.testing.assert_allclose(factor @ factor.T, matrix)


@pytest.mark.parametrize("features", [0, -1, True, 1.5])
def test_invalid_feature_count(features):
    with pytest.raises(ValueError):
        validate_covariance([[1.0]], features)
