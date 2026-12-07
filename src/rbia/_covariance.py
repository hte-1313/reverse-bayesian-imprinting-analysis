
"""Validation for shared Gaussian measurement covariance matrices."""

import numpy as np
from numpy.typing import ArrayLike

from ._validation import FloatArray, integer, real


def validate_covariance(
    covariance: ArrayLike, features: int
) -> tuple[FloatArray, FloatArray]:
    """Return an owned covariance matrix and its lower Cholesky factor.

    The input must be finite, exactly symmetric and numerically positive
    definite. No regularisation or silent symmetrisation is applied.
    Successful factorisation is not an exact positive-definiteness certificate.
    """

    size = integer(features, "features", 1)
    matrix = real(covariance, "covariance")

    if matrix.shape != (size, size):
        raise ValueError("covariance must have shape (features, features)")

    if not np.array_equal(matrix, matrix.T):
        raise ValueError("covariance must be symmetric")

    if np.any(np.diag(matrix) <= 0):
        raise ValueError("covariance must have positive diagonal entries")

    matrix = matrix.copy()

    try:
        factor = np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as error:
        raise ValueError("covariance must be positive definite") from error

    if not np.all(np.isfinite(factor)) or np.any(np.diag(factor) <= 0):
        raise ValueError("covariance has an invalid numerical Cholesky factor")

    return matrix, factor
