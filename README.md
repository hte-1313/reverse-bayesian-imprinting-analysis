
# Reverse Bayesian Imprinting Analysis (RBIA)

[![CI](https://github.com/hte-1313/reverse-bayesian-imprinting-analysis/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hte-1313/reverse-bayesian-imprinting-analysis/actions/workflows/ci.yml)
![Version](https://img.shields.io/badge/version-0.1.3-blue)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![License](https://img.shields.io/badge/license-BSD_3--Clause-blue)](LICENSE)
![Research Status](https://img.shields.io/badge/status-experimental-orange)

Reverse Bayesian Imprinting Analysis (RBIA) is an experimental
Python library for estimating probabilities of explicitly
specified historical hypotheses from present-day multivariate
observations.

The framework addresses a class of inverse problems in which
historical conditions are not directly observable but may leave
measurable statistical imprints in present-day data.

Observed data rows do not require timestamps. Historical
parameters are instead represented within the specified
candidate hypothesis space.

Version 0.1.3 implements exact Bayesian inference, subject to
finite-precision numerical arithmetic, over a finite set of
candidate histories under a shared diagonal Gaussian
observation model.

The framework is currently under active research and development.

## How RBIA Works

RBIA estimates probabilities of candidate historical conditions
by combining a historical forward model with Bayesian inference.

```mermaid
flowchart LR
    A[Candidate histories] --> B[Expected historical imprints]
    B --> D[Bayesian inference]
    C[Present-day observations] --> D
    P[Prior probabilities] --> D
    N[Measurement uncertainty] --> D
    D --> E[Historical posterior probabilities]
```

The framework combines:

- Expected observable effects of historical events.
- Present-day measurements.
- Measurement uncertainty.
- Prior probabilities assigned to candidate histories.

The resulting posterior distribution represents the relative
probabilities of the specified historical hypotheses under
the supplied modelling assumptions.

## Illustrative Results

The synthetic example in the Quick Start section compares
three candidate historical conditions.

| Observation | No exposure | Recent exposure | Older exposure |
|---|---:|---:|---:|
| 3.8, -1.9 | 0.000% | 99.991% | 0.009% |
| 1.4, -0.7 | 9.151% | 0.001% | 90.848% |
| 0.1, missing | 97.581% | 0.000% | 2.419% |

Probabilities are rounded to three decimal places.
A displayed probability of zero does not necessarily
indicate an exactly zero mathematical probability.

These results illustrate how RBIA distinguishes between
specified historical hypotheses, including when some
measurements are unavailable.

The probabilities are conditional on the supplied forward
model, measurement uncertainty and prior assumptions.

This synthetic example does not constitute independent
validation of real-world historical reconstruction.

## Installation

RBIA requires Python 3.10 or newer.

The continuous integration workflow tests Python 3.10,
3.11, 3.12 and 3.13.

### Direct Installation from GitHub

Install RBIA directly using pip with Git installed:

```bash
python -m pip install git+https://github.com/hte-1313/reverse-bayesian-imprinting-analysis.git
```

### Installation from Source

Clone the repository:

```bash
git clone https://github.com/hte-1313/reverse-bayesian-imprinting-analysis.git
cd reverse-bayesian-imprinting-analysis
```

Install the library:

```bash
python -m pip install .
```

### Development Installation

For contributors and researchers working with the source code:

```bash
python -m pip install -e '.[dev]'
```

To install additional dependencies for numerical audits
and empirical evaluation:

```bash
python -m pip install -e '.[dev,audit,empirical]'
```

Run the automated tests:

```bash
python -m pytest
```

### Verify Installation

```python
from rbia import ImprintModel, exponential_means, simulate

print("RBIA imported successfully.")
```

### Dependencies

NumPy is the principal runtime dependency of RBIA.

Additional dependencies used for development, numerical
verification and empirical evaluation are optional.

RBIA is currently available through its GitHub repository.

For reproducible research, record the exact software commit
used, as the main branch may change during development.

## Quick Start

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

observations = np.array([
    [3.8, -1.9],
    [1.4, -0.7],
    [0.1, np.nan],
])

posterior = model.predict_proba(observations)

print(model.names)
print(posterior.round(3))
print(equivalent_histories(model))
```

Each row of `posterior` contains probabilities over
the candidate histories identified by `model.names`.

The posterior probabilities are conditional on the
supplied historical hypotheses, prior probabilities,
event signatures and measurement uncertainty.

The values in this example are synthetic rather than
measurements of actual historical exposures.

## Large-Scale Inference

For large arrays, posterior probabilities can be consumed
in batches rather than materialising the complete output.

```python
for probabilities in model.iter_predict_proba(
    observations,
    batch_size=4096,
):
    print(probabilities.shape)
```

A NumPy memory-mapped array can be supplied directly.

For other storage systems, load observations in numerical
chunks and call `predict_proba` on each chunk.

The model does not modify input observations. Input arrays
should not be modified while consuming a batch iterator.

Batch processing limits intermediate memory requirements,
although input conversion and complete posterior output
may still require substantial memory.

## Principal Features

| Feature | Description |
|---|---|
| Historical forward modelling | Constructs expected historical imprints from specified event parameters |
| Bayesian inference | Estimates posterior probabilities over finite candidate histories |
| Multi-event modelling | Represents multiple historical events within a candidate hypothesis |
| Missing-data marginalisation | Excludes unavailable measurements from the likelihood when ignoring missingness is appropriate |
| Prior sensitivity | Measures posterior changes under alternative prior assumptions |
| Observational equivalence | Identifies histories with exactly identical expected observable values |
| Synthetic simulation | Generates reproducible observations and corresponding historical labels |
| Batched inference | Reduces intermediate memory requirements for large datasets |
| Numerical stability | Uses logarithmic normalisation and higher-precision numerical safeguards |
| Automated verification | Includes regression tests, numerical audits and empirical benchmarks |

## Public Python Interface

All principal public functions are available through
the `rbia` package.

```python
from rbia import (
    ImprintModel,
    equivalent_histories,
    exponential_means,
    prior_sensitivity,
    simulate,
)
```

| Function or Method | Purpose |
|---|---|
| `exponential_means()` | Construct expected historical feature values |
| `ImprintModel()` | Define the Bayesian historical inference model |
| `predict_proba()` | Calculate historical posterior probabilities |
| `iter_predict_proba()` | Generate posterior probabilities in batches |
| `equivalent_histories()` | Detect exact observational equivalence |
| `prior_sensitivity()` | Evaluate sensitivity to alternative prior assumptions |
| `simulate()` | Generate synthetic observations and historical labels |

Detailed parameters, return values and numerical constraints
are provided in the [Public API documentation](docs/api.md).

## Scope and Modelling Assumptions

The current implementation supports:

- Finite candidate-history models with specified baselines,
  event signatures, strengths, decay rates and candidate ages.
- Optional co-occurring events represented through multiple
  active signatures.
- Shared, conditionally independent Gaussian measurement errors
  with specified standard deviations.
- Missing feature values represented by `np.nan`.
- Bounded intermediate memory through row batching.
- Exact observational equivalence checks.
- Prior sensitivity analysis.
- Reproducible synthetic simulation.

High-precision model construction and exact-rational posterior
fallbacks prioritise numerical accuracy over throughput in
selected extreme numerical conditions.

The large-data benchmark measures ordinary-scale inference
rather than the performance of these numerical fallbacks.

The current public inference model does not automatically
discover unknown events, learn signatures, estimate unknown
decay rates, infer continuous event times or establish
causality.

Full covariance posterior inference remains under development.

A candidate age represents a historical hypothesis rather
than an observed timestamp.

If different histories produce identical observable
probability distributions, the available measurements cannot
distinguish them under the specified model.

An unlisted historical hypothesis cannot be recovered
directly by the current finite model.

The initial external empirical audit evaluates classification
with known candidate classes and identifies substantial
probability miscalibration in some settings involving
correlated measurements.

The current implementation is not externally calibrated
for real-world or high-stakes decision-making.

## Mathematical Foundations

RBIA is formulated as a finite Bayesian inverse problem
over explicitly defined historical hypotheses, incorporating
exponential imprint dynamics, multivariate Gaussian
observation models and probabilistic historical reconstruction.

The central historical forward operator is

$$
m_{hj}
=
b_j+
\sum_{e=1}^{E}
s_{he}a_{ej}\exp(-\lambda_e t_{he}).
$$

The corresponding Bayesian posterior is

$$
P(H=h\mid X=x)
=
\frac{\pi_h L_h(x)}
{\sum_{g=1}^{K}\pi_g L_g(x)}.
$$

The complete mathematical documentation establishes the
formal definitions, assumptions, derivations, propositions,
theorems, proofs, corollaries and numerical transformations
underlying the framework.

[**Explore the Complete Mathematical Foundations**](docs/theory.md)

[**Explore the Mathematical Proof Library**](docs/proofs/README.md)

The mathematical documentation distinguishes implemented
functionality, theoretical consequences and proposed
extensions.

Established mathematical identities are not presented as
original mathematical theorems of RBIA.

## Verification and Empirical Evaluation

The repository contains automated software tests,
high-precision numerical audits, synthetic recovery
experiments, empirical comparisons and scalability benchmarks.

### Recorded Verification Results

The documented v0.1.3 verification baseline includes:

| Verification procedure | Recorded result |
|---|---:|
| Source tests | 193 passed |
| Statement coverage | 100% |
| Measured branch coverage | 100% |
| High-precision forward audit | 48 cases passed |
| High-precision posterior audit | 144 rows passed |
| External posterior reference comparisons | 28,452 rows |
| Maximum recorded posterior discrepancy | 4.22e-15 |

These figures describe the recorded v0.1.3 verification
baseline rather than dynamically updated test totals.

Successful computational verification does not independently
establish the empirical validity of the statistical model.

See the [Verification Report](docs/verification.md)
for methodology, numerical environments and limitations.

### External Empirical Evaluation

RBIA has been evaluated on public datasets involving
wine classification, diagnostic classification and
historical survey responses.

The existing evaluation identifies both useful classification
performance and limitations in probability estimation.

No general superiority over established statistical methods
is claimed.

See the [External Empirical Audit](docs/empirical.md)
and [Recorded Empirical Results](benchmarks/empirical_results.json).

## Reproducing Examples and Benchmarks

Run the standalone synthetic recovery example:

```bash
python examples/synthetic_recovery.py
```

Run the scalability benchmark:

```bash
python benchmarks/scalability.py --rows 1000000 --batch-size 4096
```

To reproduce the optional high-precision numerical audit:

```bash
python -m pip install '.[audit]'
python benchmarks/numerical_audit.py
```

To reproduce the external empirical benchmark:

```bash
python -m pip install '.[empirical]'
python benchmarks/empirical_audit.py
```

Benchmark results depend on the numerical environment,
software versions, hardware and experimental configuration.

## Documentation

### Mathematical and Technical Documentation

- [Mathematical Foundations](docs/theory.md)
- [Mathematical Proof Library](docs/proofs/README.md)
- [Public API and Numerical Constraints](docs/api.md)

### Examples and Verification

- [Synthetic Recovery Example](examples/synthetic_recovery.py)
- [Scalability Benchmark](benchmarks/scalability.py)
- [High-Precision Numerical Audit](benchmarks/numerical_audit.py)
- [Verification Report](docs/verification.md)
- [External Empirical Audit](docs/empirical.md)
- [Recorded Empirical Results](benchmarks/empirical_results.json)

### Development and Contribution

- [Research and Development Roadmap](ROADMAP.md)
- [Contribution Guidelines](CONTRIBUTING.md)
- [Release Preparation](docs/release.md)
- [Changelog](CHANGELOG.md)
- [Security Policy](SECURITY.md)

## Research Status

RBIA is an early-stage research-software implementation
of a finite Bayesian inverse problem.

Its development prioritises mathematical correctness,
numerical reliability, statistical calibration,
reproducibility and transparent scientific evaluation.

Before application to real-world historical reconstruction,
event signatures, attenuation mechanisms and measurement
uncertainty should be calibrated using independent
historical or experimental evidence.

Model misspecification, identifiability constraints and
sensitivity to assumptions should be explicitly evaluated.

Current research and development objectives include:

- Covariance-aware Gaussian inference.
- Improved probability calibration.
- Feature-specific attenuation mechanisms.
- Continuous historical parameter estimation.
- Hierarchical Bayesian parameter learning.
- Model adequacy and robustness diagnostics.
- Independent experimental validation.

These are planned research directions rather than claims
of currently implemented functionality.

Further details are provided in the
[Research and Development Roadmap](ROADMAP.md).

## Citation

If using RBIA in academic research or computational
experiments, please cite the exact software version
or repository commit used.

Software citation metadata is available in
[CITATION.cff](CITATION.cff).

## Contributions

Contributions involving mathematical corrections,
numerical verification, statistical methodology,
software improvements and reproducible experiments
are welcome.

Please consult the [Contribution Guidelines](CONTRIBUTING.md)
before submitting changes.

## Licence

Reverse Bayesian Imprinting Analysis is distributed
under the BSD 3-Clause licence.

See [LICENSE](LICENSE) for the complete licence terms.
