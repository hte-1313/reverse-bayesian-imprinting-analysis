
"""Uncertainty diagnostics for finite historical posterior distributions."""

import numpy as np
from numpy.typing import ArrayLike

from ._validation import FloatArray, real


def posterior_entropy(probabilities: ArrayLike) -> FloatArray:
    """Calculate Shannon entropy in nats for each posterior row.

    Parameters
    ----------
    probabilities : array-like of shape (observations, histories)
        Finite probabilities between zero and one. Each row must sum
        to one within an absolute tolerance of 1e-12. At least one
        history is required; zero observations are permitted.

    Returns
    -------
    numpy.ndarray of shape (observations,)
        Posterior entropy for each observation, using natural logarithms.

    Notes
    -----
    Zero probabilities contribute zero to the entropy. The input is not
    modified or renormalised. Supply full-precision posterior values.

    Entropy measures uncertainty within the specified hypothesis space;
    it does not establish calibration, model adequacy or causal validity.
    """
    p = real(probabilities, "probabilities")

    if p.ndim != 2 or p.shape[1] == 0:
        raise ValueError("probabilities must have shape (observations, histories)")

    if np.any((p < 0) | (p > 1)):
        raise ValueError("probabilities must lie between zero and one")

    if not np.allclose(p.sum(axis=1), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("each probability row must sum to one")

    logs = np.zeros_like(p)

    with np.errstate(under="ignore"):
        np.log(p, out=logs, where=p > 0)
        return -np.sum(p * logs, axis=1)
