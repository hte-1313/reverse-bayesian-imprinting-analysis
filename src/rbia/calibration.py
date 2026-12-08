
"""Temperature scaling for fixed-model predictive probabilities."""

import numpy as np
from numpy.typing import ArrayLike

from ._validation import FloatArray, numeric, real

_MIN_T = 0.05
_MAX_T = 20.0


def _logits(probabilities: ArrayLike) -> FloatArray:
    p = real(probabilities, "probabilities")

    if p.ndim != 2 or p.shape[1] < 2:
        raise ValueError("probabilities must have shape (observations, classes >= 2)")

    if np.any((p < 0) | (p > 1)):
        raise ValueError("probabilities must lie in [0, 1]")

    if not np.allclose(p.sum(axis=1), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("probability rows must sum to one")

    logits = np.full_like(p, -np.inf)
    np.log(p, out=logits, where=p > 0)

    return logits - logits.max(axis=1, keepdims=True)


def temperature_scale(
    probabilities: ArrayLike, temperature: float
) -> FloatArray:
    """Scale predictive probabilities without modifying the Bayesian model.

    Temperature must be in [0.05, 20]. Input zeros remain zero.
    This transformation preserves the mathematical ordering of classes,
    but floating-point rounding can introduce ties or underflow.
    """
    t = real(temperature, "temperature")

    if t.ndim != 0 or not _MIN_T <= t <= _MAX_T:
        raise ValueError("temperature must be in [0.05, 20]")

    logits = _logits(probabilities)

    with np.errstate(under="ignore"):
        weights = np.exp(logits / float(t))
        weights /= weights.sum(axis=1, keepdims=True)

    return weights


def fit_temperature(probabilities: ArrayLike, labels: ArrayLike) -> float:
    """Fit temperature by minimising calibration-set negative log loss.

    Use independent labelled calibration data, not the training or final
    test set. Labels are integer column indices. A zero probability for
    a true class is rejected because scaling cannot restore its support.

    The optimiser searches [0.05, 20] and may return either boundary.
    A flat objective returns 1. The result is a predictive recalibration,
    not an exact Bayesian posterior under the original model.
    """
    z = _logits(probabilities)
    y = numeric(labels, "labels")

    if len(z) < 2 or y.shape != (len(z),) or y.dtype.kind not in "iu":
        raise ValueError("labels must contain at least two integer class indices")

    if np.any(y < 0) or np.any(y >= z.shape[1]):
        raise ValueError("labels must be valid class indices")

    y = y.astype(np.intp, copy=False)
    target = z[np.arange(len(z)), y]

    if not np.all(np.isfinite(target)):
        raise ValueError("true classes must have positive input probability")

    # The loss is convex in inverse temperature. Its derivative is
    # the expected centred log probability minus the true-class value.
    finite_z = np.where(np.isfinite(z), z, 0.0)

    def gradient(beta: float) -> float:
        with np.errstate(under="ignore"):
            w = np.exp(beta * z)
            w /= w.sum(axis=1, keepdims=True)

            return float(
                np.mean((w * finite_z).sum(axis=1) - target)
            )

    low, high = 1.0 / _MAX_T, 1.0 / _MIN_T

    if gradient(1.0) == 0.0:
        return 1.0

    if gradient(low) >= 0.0:
        return _MAX_T

    if gradient(high) <= 0.0:
        return _MIN_T

    # Solve the convex optimisation problem by bisection.
    for _ in range(60):
        mid = (low + high) / 2.0

        if gradient(mid) < 0.0:
            low = mid
        else:
            high = mid

    return 1.0 / ((low + high) / 2.0)
