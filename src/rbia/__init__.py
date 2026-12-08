
"""Reverse Bayesian Imprinting Analysis (RBIA).

A scientific Python library for probabilistic inference over candidate
historical hypotheses using cross-sectional and incomplete observations.

The public interface provides historical imprint modelling, Bayesian
posterior inference, statistical diagnostics, uncertainty analysis,
bootstrap evaluation, probability calibration, credible sets
and synthetic data generation.
"""

from .bootstrap import bootstrap_brier_score
from .calibration import fit_temperature, temperature_scale
from .credible import posterior_credible_set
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
    "fit_temperature",
    "posterior_credible_set",
    "posterior_entropy",
    "prior_sensitivity",
    "simulate",
    "temperature_scale",
]
