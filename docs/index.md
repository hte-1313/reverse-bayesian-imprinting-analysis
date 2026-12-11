
---
title: Reverse Bayesian Imprinting Analysis
description: Scientific computing for Bayesian historical inference, inverse problems and uncertainty quantification.
hide:
  - navigation
  - toc
---

# Reverse Bayesian Imprinting Analysis

**Probabilistic historical reconstruction from incomplete present-day evidence.**

[Get Started](installation.md){ .md-button .md-button--primary }
[Mathematical Foundations](theory.md){ .md-button }
[View on GitHub](https://github.com/hte-1313/reverse-bayesian-imprinting-analysis){ .md-button }

![Version](https://img.shields.io/badge/version-0.1.3-blue)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![NumPy](https://img.shields.io/badge/NumPy-1.26%2B-blue)
![Licence](https://img.shields.io/badge/licence-BSD_3--Clause-blue)
![Research Status](https://img.shields.io/badge/status-experimental-orange)

---

## Understanding the past through present-day evidence

Reverse Bayesian Imprinting Analysis (RBIA) is an experimental
scientific Python library for probabilistic inference over explicitly
specified historical hypotheses.

The framework addresses inverse problems in which historical
conditions are not directly observable but may leave measurable
statistical imprints in present-day data.

RBIA combines mathematical forward modelling, Bayesian inference,
numerical analysis, uncertainty quantification and statistical
evaluation within a lightweight NumPy-based implementation.

!!! info "Research software"

    RBIA is experimental scientific software. Posterior probabilities
    are conditional on the supplied candidate histories, observation
    model and prior assumptions.

---

## Mathematical framework

### Historical forward operator

Historical events are represented through additive statistical
signatures whose magnitudes attenuate over time.

```math
m_{hj}=b_j+\sum_{e=1}^{E}s_{he}a_{ej}\exp(-\lambda_e t_{he}).
```

### Gaussian observation model

Present-day measurements are modelled using conditionally
independent Gaussian distributions with shared feature-specific
measurement uncertainty.

```math
X_j\mid H_h\sim\mathcal{N}(m_{hj},\sigma_j^2).
```

### Bayesian historical inference

The probability of each candidate historical hypothesis is
calculated by combining its likelihood with its prior probability.

```math
P(H_h\mid x)=\frac{\pi_hL_h(x)}{\sum_{g=1}^{K}\pi_gL_g(x)}.
```

[Explore the mathematical framework](theory.md){ .md-button }

---

## Core capabilities

<div class="grid cards" markdown>

-   :material-sigma: **Mathematical forward modelling**

    ---

    Construct expected observable signatures from candidate
    historical event ages, strengths and attenuation parameters.

    [Forward operator](03-forward-operator.md)

-   :material-chart-bell-curve: **Bayesian inference**

    ---

    Estimate posterior probabilities over finite candidate
    historical hypotheses.

    [Bayesian mathematics](06-bayes.md)

-   :material-chart-donut: **Uncertainty quantification**

    ---

    Evaluate posterior entropy, credible sets and sensitivity
    to alternative prior assumptions.

    [Information theory](12-information.md)

-   :material-vector-difference: **Statistical identifiability**

    ---

    Identify observationally equivalent historical hypotheses
    and understand fundamental inference limitations.

    [Identifiability](09-identifiability.md)

-   :material-database-outline: **Incomplete observations**

    ---

    Marginalise unavailable measurements under the specified
    Gaussian observation model.

    [Missing-data mathematics](08-missing-data.md)

-   :material-calculator: **Numerical reliability**

    ---

    Employ adaptive high-precision arithmetic, stable
    normalisation and exact-rational likelihood contrasts.

    [Numerical analysis](15-numerical-analysis.md)

-   :material-lightning-bolt: **Computational efficiency**

    ---

    Support batched inference, precision-aware exponential
    memoisation and vectorised bootstrap resampling.

    [Computational complexity](16-complexity.md)

-   :material-flask-outline: **Scientific evaluation**

    ---

    Investigate predictive calibration, synthetic recovery,
    bootstrap confidence intervals and empirical performance.

    [Empirical evaluation](empirical.md)

</div>

---

## How RBIA works

```mermaid
flowchart TD
    A[Candidate historical hypotheses] --> B[Historical forward model]
    B --> C[Expected present-day signatures]
    D[Observed measurements] --> E[Gaussian likelihood]
    C --> E
    F[Measurement uncertainty] --> E
    E --> G[Bayesian inference]
    H[Prior probabilities] --> G
    G --> I[Posterior probabilities]
    I --> J[Uncertainty quantification]
    I --> K[Statistical diagnostics]
    I --> L[Predictive evaluation]
```

RBIA estimates probabilities within a specified historical
hypothesis space rather than automatically discovering unknown
historical events.

---

## Installation

Install the current development version directly from GitHub:

```bash
python -m pip install git+https://github.com/hte-1313/reverse-bayesian-imprinting-analysis.git
```

RBIA requires Python 3.10 or newer and NumPy 1.26 or newer.

[Installation guide](installation.md){ .md-button }

---

## Your first historical inference model

```python
import numpy as np

from rbia import (
    ImprintModel,
    exponential_means,
    posterior_credible_set,
    posterior_entropy,
)

means = exponential_means(
    baseline=[0, 0],
    signatures=[[4, -2]],
    ages=[[0], [0], [2]],
    decay=0.5,
    strengths=[[0], [1], [1]],
)

model = ImprintModel(
    means=means,
    noise=[0.6, 0.6],
    prior=[0.6, 0.2, 0.2],
    names=[
        "No exposure",
        "Recent exposure",
        "Older exposure",
    ],
)

observations = np.array([
    [3.8, -1.9],
    [1.4, -0.7],
    [0.1, np.nan],
])

posterior = model.predict_proba(observations)

print(posterior)
print(posterior_entropy(posterior))
print(posterior_credible_set(posterior))
```

This synthetic example compares three candidate historical
conditions using incomplete present-day measurements.

[Quick-start guide](quickstart.md){ .md-button }
[Python API reference](api.md){ .md-button }

---

## Computational verification

The recorded GitHub Actions verification from 10 December 2026,
associated with commit `0df9665`, includes:

| Verification | Recorded result |
|---|---:|
| Automated regression tests | 296 passed |
| Combined coverage | 99% |
| Measured statements covered | 493 / 494 |
| Python versions tested | 3.10–3.13 |
| Ruff static analysis | Passed |
| Python package construction | Passed |
| Installed-wheel tests | 296 passed |

[View recorded verification](https://github.com/hte-1313/reverse-bayesian-imprinting-analysis/actions/runs/48565432714)

These results describe a specific development commit and do not
constitute independent scientific validation.

[Verification methodology](verification.md){ .md-button }

---

## Scientific research applications

Potential research applications include:

| Research domain | Illustrative application |
|---|---|
| Applied mathematics | Finite Bayesian inverse problems |
| Engineering | Candidate equipment usage histories |
| Reliability science | Historical degradation modelling |
| Environmental science | Candidate historical exposure scenarios |
| Materials science | Historical treatment inference |
| Computational biology | Persistent historical signatures |
| Statistical research | Identifiability and uncertainty analysis |

These are prospective applications requiring independent
domain-specific validation.

---

## Research principles

RBIA development is guided by:

1. Mathematical correctness.
2. Numerical reliability.
3. Statistical validity.
4. Computational efficiency.
5. Scientific reproducibility.
6. Transparent reporting of assumptions and limitations.

!!! warning "Scientific limitations"

    The current public implementation assumes a finite candidate
    hypothesis space and conditionally independent Gaussian
    measurement errors.

    It does not automatically discover unknown historical events,
    estimate continuous event ages, learn unknown model parameters
    or establish causality.

    Independent validation is required before applying RBIA to
    real-world historical reconstruction or high-stakes decisions.

---

## Explore the documentation

<div class="grid cards" markdown>

-   :material-book-open-page-variant: **Mathematics**

    ---

    Formal mathematical foundations, derivations and numerical
    analysis.

    [Read mathematical foundations](theory.md)

-   :material-code-braces: **API reference**

    ---

    Explore the public Python interface and its statistical
    assumptions.

    [Read API reference](api.md)

-   :material-chart-line: **Empirical research**

    ---

    Review external benchmark results, predictive performance
    and model limitations.

    [Read empirical evaluation](empirical.md)

-   :material-check-decagram-outline: **Verification**

    ---

    Explore numerical audits, regression tests and recorded
    computational verification.

    [Read verification report](verification.md)

</div>

---

## Citation and contributions

RBIA is open-source experimental research software distributed
under the BSD 3-Clause licence.

Researchers using RBIA should cite the exact software version
or repository commit used in their experiments.

- [Citation metadata](https://github.com/hte-1313/reverse-bayesian-imprinting-analysis/blob/main/CITATION.cff)
- [Research roadmap](https://github.com/hte-1313/reverse-bayesian-imprinting-analysis/blob/main/ROADMAP.md)
- [Contribution guidelines](https://github.com/hte-1313/reverse-bayesian-imprinting-analysis/blob/main/CONTRIBUTING.md)
- [Report an issue](https://github.com/hte-1313/reverse-bayesian-imprinting-analysis/issues)
- [Source code](https://github.com/hte-1313/reverse-bayesian-imprinting-analysis)

---

**Reverse Bayesian Imprinting Analysis (RBIA)**

Mathematical modelling · Bayesian inference · Numerical reliability ·
Statistical uncertainty · Reproducible scientific computation
