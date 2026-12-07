# Reverse Bayesian Imprinting Analysis 


[![CI](https://github.com/hte-1313/reverse-bayesian-imprinting-analysis/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hte-1313/reverse-bayesian-imprinting-analysis/actions/workflows/ci.yml)
![Version](https://img.shields.io/badge/version-0.1.3-blue)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![License](https://img.shields.io/badge/license-BSD_3--Clause-blue)](LICENSE)
![Research Status](https://img.shields.io/badge/status-experimental-orange)


Reverse Bayesian Imprinting Analysis is an experimental Python library for estimating probabilities of explicitly specified historical hypotheses from present-day multivariate observations. It does not require timestamps for the observed rows.

Version 0.1.3 implements exact Bayesian inference over a finite set of candidate histories under a shared diagonal Gaussian observation model. The package name and release are provisional until publication.


## How RBIA Works

RBIA reconstructs probabilities of candidate historical
conditions from present-day observable measurements.

```mermaid
flowchart LR
    A[Candidate histories] --> B[Expected historical imprints]
    B --> D[Bayesian inference]
    C[Present-day observations] --> D
    D --> E[Historical posterior probabilities]
```

The framework combines three principal sources of information:

- Expected observable effects of historical events.
- Present-day measurements and their associated uncertainty.
- Prior probabilities assigned to candidate histories.

## Illustrative Results

The synthetic example in the Quick Start section compares
three candidate historical conditions.

| Observation | No exposure | Recent exposure | Older exposure |
|---|---:|---:|---:|
| 3.8, -1.9 | 0.0% | 100.0% | 0.0% |
| 1.4, -0.7 | 9.2% | 0.0% | 90.8% |
| 0.1, missing | 97.6% | 0.0% | 2.4% |

Probabilities are rounded for presentation.

These results illustrate how RBIA distinguishes between
specified historical hypotheses, including when some
measurements are unavailable.

The probabilities are conditional on the supplied forward
model, measurement uncertainty and prior assumptions.
This synthetic example does not constitute independent
validation of real-world historical reconstruction.


## Installation

Python 3.10 or newer is required. The local verification used Python 3.13.5; the CI matrix must pass before release. From the cloned repository root:

```bash
python -m pip install .
```

For development:

```bash
python -m pip install -e '.[dev]'
python -m pytest
```

## Quick start

```python
import numpy as np
from rbia import ImprintModel, equivalent_histories, exponential_means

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
    names=["no exposure", "recent exposure", "older exposure"],
)

observations = np.array([[3.8, -1.9], [1.4, -0.7], [0.1, np.nan]])
posterior = model.predict_proba(observations)
print(model.names)
print(posterior.round(3))
print(equivalent_histories(model))
```

Each row of `posterior` contains probabilities over `model.names`. These are conditional on the supplied candidate histories, priors, signatures and noise assumptions. The values in this example are synthetic, not measured exposures.

For large arrays, consume posterior batches rather than materialising the complete output:

```python
for probabilities in model.iter_predict_proba(observations, batch_size=4096):
    print(probabilities.shape)
```

A NumPy memory-mapped array can be passed directly. For other storage systems, load chunks as numeric arrays and call `predict_proba` on each chunk. The model does not mutate inputs.

## Scope

- Finite candidate-history models with known baseline, signatures, strengths, decay rates and candidate ages.
- Optional co-occurring events, represented by a candidate history containing multiple active signatures.
- Exact posterior probabilities under independent Gaussian measurement errors with known standard deviations.
- Missing feature values represented by `np.nan`; infinities and invalid model parameters are rejected.
- Bounded intermediate memory through row batching.
- Exact observational equivalence checks, prior sensitivity and reproducible synthetic simulation.

High-precision model construction and exact-rational posterior fallbacks prioritise accuracy over throughput on extreme data. The large-data benchmark measures ordinary-scale inference, not these fallbacks. RBIA does not discover unknown events, learn signatures, estimate unknown decay rates, infer continuous event times or establish causality. A candidate age is a hypothesis, not an observed timestamp. If different histories predict the same observations, the data cannot distinguish them. An unlisted history cannot be recovered by this model. The initial external audit evaluates classification with known candidate classes and finds substantial probability miscalibration on correlated measurements. The results are not externally calibrated for real-world decision-making.


## Mathematical Foundations

RBIA is formulated as a finite Bayesian inverse problem over explicitly
specified historical hypotheses, incorporating exponential imprint dynamics,
multivariate Gaussian observation models and probabilistic historical
reconstruction.

The complete mathematical documentation establishes the formal definitions,
assumptions, derivations, propositions, theorems, proofs, corollaries and
numerical transformations underlying the framework.

[**Explore the Complete Mathematical Foundations**](docs/theory.md)

## Documentation


- [Research and Development Roadmap](ROADMAP.md)
- [Mathematical foundations](docs/theory.md)
- [Public API and numerical constraints](docs/api.md)
- [Synthetic recovery example](examples/synthetic_recovery.py)
- [Benchmark](benchmarks/scalability.py)
- [Independent numerical audit](benchmarks/numerical_audit.py)
- [Contribution guide](CONTRIBUTING.md)
- [Release preparation](docs/release.md)
- [Verification report](docs/verification.md)
- [External empirical audit](docs/empirical.md)
- [Recorded empirical results](benchmarks/empirical_results.json)

```bash
python examples/synthetic_recovery.py
python benchmarks/scalability.py --rows 1000000 --batch-size 4096
```

To rerun the optional independent 1400-digit numerical audit:

```bash
python -m pip install '.[audit]'
python benchmarks/numerical_audit.py
```

To reproduce the external empirical benchmark using bundled public datasets:

```bash
python -m pip install '.[empirical]'
python benchmarks/empirical_audit.py
```

## Research status

RBIA is an early research-software implementation of a finite Bayesian inverse problem, not a claim of a new statistical theorem. Before real-world deployment, calibrate signatures and noise on independent historical and/or experimental data, evaluate model misspecification, and report sensitivity to assumptions. See the theory document for references and limitations.

Released under the BSD 3-Clause licence. See [LICENSE](LICENSE).
