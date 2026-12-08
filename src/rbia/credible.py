
"""Credible sets for finite historical posterior distributions."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._validation import real


def posterior_credible_set(
    probabilities: ArrayLike, *, level: float = 0.95
) -> NDArray[np.bool_]:
    """Return a Boolean mask of high-probability histories for each row.

    Rows must contain finite probabilities in [0, 1] and sum to one
    within 1e-12. Level must be in (0, 1]. Include histories in descending
    probability order until the requested mass is reached. Include all
    ties at the cutoff; never include a zero-probability history.

    Coverage is conditional on the supplied posterior and subject to
    floating-point rounding, not a frequentist coverage guarantee.
    The input is not modified. Empty observation arrays are permitted.
    """
    p = real(probabilities, "probabilities")
    mass = real(level, "level")

    if p.ndim != 2 or p.shape[1] == 0:
        raise ValueError("probabilities must have shape (observations, histories)")

    if np.any((p < 0) | (p > 1)):
        raise ValueError("probabilities must lie in [0, 1]")

    if not np.allclose(p.sum(axis=1), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("each probability row must sum to one")

    if mass.ndim != 0 or not 0 < mass <= 1:
        raise ValueError("level must be in (0, 1]")

    if mass == 1:
        return p > 0

    ordered = np.sort(p, axis=1)[:, ::-1]
    cumulative = np.cumsum(ordered, axis=1)

    # Use the represented total mass to allow for rounding in the input.
    with np.errstate(under="ignore"):
        target = float(mass) * cumulative[:, -1:]

    first = np.argmax(cumulative >= target, axis=1)
    cutoff = ordered[np.arange(len(p)), first]

    return (p >= cutoff[:, None]) & (p > 0)
