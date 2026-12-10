
"""Bootstrap intervals for fixed-model predictive performance."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._validation import FloatArray, integer, numeric, real

_MAX_BATCH_DRAWS = 131072


def _probabilities(value: ArrayLike, name: str) -> FloatArray:
    p = real(value, name)

    if p.ndim != 2 or p.shape[0] < 2 or p.shape[1] < 2:
        raise ValueError(f"{name} must have at least two rows and columns")

    if np.any((p < 0) | (p > 1)):
        raise ValueError(f"{name} must contain probabilities in [0, 1]")

    if not np.allclose(p.sum(axis=1), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError(f"{name} rows must sum to one")

    return p


def _brier_rows(p: FloatArray, y: NDArray) -> FloatArray:
    residual = p.copy()
    residual[np.arange(len(y)), y] -= 1.0
    np.square(residual, out=residual)
    return residual.sum(axis=1)


def bootstrap_brier_score(
    probabilities: ArrayLike,
    labels: ArrayLike,
    *,
    reference: ArrayLike | None = None,
    n_resamples: int = 5000,
    confidence: float = 0.95,
    seed: int | None = None,
) -> tuple[float, float, float]:
    """Return (estimate, lower, upper) for a percentile bootstrap interval.

    Rows must be independent held-out cases, with integer labels in
    column order. The prediction models must be fixed independently of
    these cases. Scores sum squared errors over classes and average rows.

    With reference predictions, estimate the paired Brier difference
    (primary minus reference); negative values favour the primary model.

    Resample complete cases with replacement, keeping predictions and
    labels paired. The interval is approximate, conditional on fitted
    models, and excludes training and parameter uncertainty.

    Do not use it as a generalisation interval for pooled
    cross-validation results, clustered data or repeated measurements.

    Use full-precision inputs.
    """
    p = _probabilities(probabilities, "probabilities")
    y = numeric(labels, "labels")

    if y.shape != (len(p),) or y.dtype.kind not in "iu":
        raise ValueError("labels must contain one integer per observation")

    if np.any(y < 0) or np.any(y >= p.shape[1]):
        raise ValueError("labels must be valid column indices")

    y = y.astype(np.intp, copy=False)
    count = integer(n_resamples, "n_resamples", 2)
    level = real(confidence, "confidence")

    if level.ndim != 0 or not 0 < level < 1:
        raise ValueError("confidence must lie strictly between zero and one")

    if seed is not None:
        seed = integer(seed, "seed", 0)

    rng = np.random.default_rng(seed)

    with np.errstate(under="ignore"):
        losses = _brier_rows(p, y)

        if reference is not None:
            q = _probabilities(reference, "reference")

            if q.shape != p.shape:
                raise ValueError("reference must match probabilities in shape")

            losses -= _brier_rows(q, y)

        draws = np.empty(count)
        n = len(losses)
        batch = max(1, _MAX_BATCH_DRAWS // n)

        for start in range(0, count, batch):
            stop = min(start + batch, count)
            indices = rng.integers(0, n, size=(stop - start, n))
            draws[start:stop] = losses[indices].mean(axis=1)

        tail = (1.0 - float(level)) / 2.0
        lower, upper = np.quantile(draws, [tail, 1.0 - tail])

        return float(losses.mean()), float(lower), float(upper)
