
"""Reverse Bayesian Imprinting Analysis (RBIA).

A scientific Python library for probabilistic inference over candidate
historical hypotheses using cross-sectional and incomplete observations.

The public interface provides historical imprint modelling, Bayesian
posterior inference, statistical diagnostics, uncertainty analysis,
bootstrap evaluation and synthetic data generation.
"""

from .bootstrap import bootstrap_brier_score
from .diagnostics import equivalent_histories, prior_sensitivity
from .inference import ImprintModel
from .models import exponential_means
from .simulation import simulate
from .uncertainty import posterior_entropy

__all__ = [
    "ImprintModel",
    "bootstrap_brier_score",
    "equivalent_histories",
    "exponential_means",
    "posterior_entropy",
    "prior_sensitivity",
    "simulate",
]
