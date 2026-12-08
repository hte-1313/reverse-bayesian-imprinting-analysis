
"""Reverse Bayesian Imprinting Analysis (RBIA).

A scientific Python library for probabilistic inference over candidate
historical hypotheses using cross-sectional and incomplete observations.

The public interface provides historical imprint modelling, Bayesian
posterior inference, statistical diagnostics, uncertainty analysis
and synthetic data generation.
"""

from .diagnostics import equivalent_histories, prior_sensitivity
from .inference import ImprintModel
from .models import exponential_means
from .simulation import simulate
from .uncertainty import posterior_entropy

__all__ = [
    "ImprintModel",
    "equivalent_histories",
    "exponential_means",
    "posterior_entropy",
    "prior_sensitivity",
    "simulate",
]
