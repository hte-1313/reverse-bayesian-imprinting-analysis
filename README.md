# Reverse Bayesian Imprinting Analysis (RBIA)

[![CI](https://github.com/hte-1313/reverse-bayesian-imprinting-analysis/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hte-1313/reverse-bayesian-imprinting-analysis/actions/workflows/ci.yml)
![Version](https://img.shields.io/badge/version-0.1.3-blue)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![NumPy](https://img.shields.io/badge/NumPy-1.26%2B-blue)
[![License](https://img.shields.io/badge/license-BSD_3--Clause-blue)](LICENSE)
![Research Status](https://img.shields.io/badge/status-experimental-orange)

**A scientific Python library for probabilistic historical reconstruction from incomplete present-day evidence.**

Reverse Bayesian Imprinting Analysis (RBIA) is an experimental
scientific computing framework for estimating posterior probabilities
over explicitly specified historical hypotheses using present-day
multivariate observations.

RBIA addresses a class of Bayesian inverse problems in which historical
conditions are not directly observable but may leave measurable
statistical imprints in contemporary data.

The framework combines mathematical forward modelling, Bayesian
inference, numerical analysis, statistical diagnostics and uncertainty
quantification within a lightweight NumPy-based implementation.

Observed data rows do not require historical timestamps. Historical
parameters are represented within the specified candidate hypothesis
space.

RBIA is experimental research software. Its outputs are conditional on
the supplied hypotheses, observation model and prior assumptions.

---

## Contents

- [How RBIA Works](#how-rbia-works)
- [Principal Features](#principal-features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Illustrative Results](#illustrative-results)
- [Uncertainty Quantification](#uncertainty-quantification)
- [Predictive Probability Calibration](#predictive-probability-calibration)
- [Bootstrap Performance Evaluation](#bootstrap-performance-evaluation)
- [Mathematical Foundations](#mathematical-foundations)
- [Public Python Interface](#public-python-interface)
- [Computational Architecture](#computational-architecture)
- [Numerical Reliability](#numerical-reliability)
- [Large-Scale Inference](#large-scale-inference)
- [Verification and Validation](#verification-and-validation)
- [Potential Applications](#potential-applications)
- [Scope and Limitations](#scope-and-limitations)
- [Reproducibility](#reproducibility)
- [Documentation](#documentation)
- [Research Roadmap](#research-roadmap)
- [Citation](#citation)
- [Contributions](#contributions)
- [Licence](#licence)

---

## How RBIA Works

RBIA reconstructs probabilities of candidate historical conditions
by combining a historical forward operator with Bayesian inversion.

```mermaid
flowchart TD
    A[Candidate historical hypotheses] --> B[Historical forward operator]
    B --> C[Expected observable imprints]
    D[Present-day measurements] --> F[Gaussian likelihood]
    C --> F
    E[Measurement uncertainty] --> F
    F --> H[Bayesian inversion]
    G[Prior probabilities] --> H
    H --> I[Posterior historical probabilities]
    I --> J[Entropy and credible sets]
    I --> K[Predictive probability calibration]
    I --> L[Statistical evaluation]
```

The principal computational stages are:

1. Define candidate historical hypotheses.
2. Specify expected historical event signatures.
3. Construct expected present-day observations.
4. Specify measurement uncertainty and prior probabilities.
5. Evaluate the observation likelihood under each hypothesis.
6. Calculate posterior probabilities using Bayes' theorem.
7. Assess uncertainty, identifiability and predictive performance.

The framework estimates probabilities within the supplied hypothesis
space rather than automatically discovering unknown historical events.

---

## Principal Features

| Capability | Description |
|---|---|
| Historical forward modelling | Constructs expected observable imprints from candidate historical parameters |
| Exponential imprint dynamics | Represents attenuation of historical event signatures |
| Multi-event modelling | Supports multiple co-occurring historical events |
| Bayesian inversion | Calculates posterior probabilities over finite candidate histories |
| Missing-data marginalisation | Marginalises unavailable measurements under the specified observation model |
| Observational equivalence | Identifies histories with identical expected observable values |
| Prior sensitivity | Measures posterior dependence on alternative prior assumptions |
| Posterior entropy | Quantifies uncertainty using Shannon entropy |
| Posterior credible sets | Identifies high-probability collections of candidate histories |
| Probability calibration | Supports predictive temperature scaling |
| Bootstrap evaluation | Estimates approximate confidence intervals for predictive Brier scores |
| Paired model comparison | Supports paired bootstrap comparisons of predictive performance |
| Vectorised bootstrap resampling | Processes multiple bootstrap replicates in bounded NumPy batches |
| Synthetic simulation | Generates reproducible observations and corresponding historical labels |
| Batched inference | Supports bounded intermediate memory during large-scale computation |
| High-precision arithmetic | Protects selected numerically difficult forward calculations |
| Exact-rational fallback | Protects selected extreme Gaussian likelihood calculations |
| Exponential memoisation | Reuses repeated decay factors during historical grid construction |
| Automated verification | Includes regression tests, numerical audits and empirical benchmarks |

RBIA requires only NumPy as a runtime dependency.

---

## Installation

### Requirements

- Python 3.10 or newer.
- NumPy 1.26 or newer.
- Git for direct repository installation.

Continuous integration currently tests Python 3.10, 3.11, 3.12
and 3.13 on Linux.

### Install Directly from GitHub

```bash
python -m pip install git+https://github.com/hte-1313/reverse-bayesian-imprinting-analysis.git
```

### Install from Source

```bash
git clone https://github.com/hte-1313/reverse-bayesian-imprinting-analysis.git
cd reverse-bayesian-imprinting-analysis
python -m pip install .
```

### Development Installation

```bash
python -m pip install -e '.[dev]'
```

Install additional dependencies for numerical verification and
empirical evaluation:

```bash
python -m pip install -e '.[dev,audit,empirical]'
```

### Verify Installation

```python
from rbia import ImprintModel, exponential_means

print("RBIA imported successfully.")
```

RBIA is currently distributed through its GitHub repository.

For reproducible research, record the exact repository commit used.
The main development branch may change between installations.

---

## Quick Start

The following example compares three candidate historical conditions:

- No historical exposure.
- Recent historical exposure.
- Older historical exposure.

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
        "no exposure",
        "recent exposure",
        "older exposure",
    ],
)

observations = np.array([
    [3.8, -1.9],
    [1.4, -0.7],
    [0.1, np.nan],
])

posterior = model.predict_proba(observations)

entropy = posterior_entropy(posterior)

credible = posterior_credible_set(
    posterior,
    level=0.95,
)

print("Candidate histories:")
print(model.names)

print("\nPosterior probabilities:")
print(posterior.round(4))

print("\nPosterior entropy:")
print(entropy.round(4))

print("\n95% posterior credible sets:")

for row in credible:
    print(np.asarray(model.names)[row].tolist())
```

Each posterior row contains probabilities over the specified candidate
histories in the order defined by `model.names`.

Missing observations are represented using `np.nan`.

Measurement noise is expressed as a standard deviation, not a variance.

---

## Illustrative Results

The synthetic Quick Start example produces the following approximate
posterior probabilities:

| Observation | No exposure | Recent exposure | Older exposure |
|---|---:|---:|---:|
| 3.8, -1.9 | 0.000% | 99.991% | 0.009% |
| 1.4, -0.7 | 9.151% | 0.001% | 90.848% |
| 0.1, missing | 97.581% | 0.000% | 2.419% |

Probabilities are rounded to three decimal places.

A displayed probability of zero does not necessarily indicate an
exactly zero mathematical probability.

These results illustrate how historical hypotheses can be distinguished
under a specified forward model, including when some measurements
are unavailable.

This is a synthetic demonstration, not independent validation of
real-world historical reconstruction.

---

## Uncertainty Quantification

RBIA provides several complementary approaches for assessing
uncertainty within the specified historical hypothesis space.

### Posterior Entropy

Shannon entropy measures the concentration of a posterior probability
distribution:

```math
S(p)=-\sum_{h=1}^{K}p_h\log(p_h).
```

```python
from rbia import posterior_entropy

entropy = posterior_entropy(posterior)

print(entropy)
```

Lower entropy indicates greater posterior concentration.

Higher entropy indicates greater uncertainty across candidate histories.

Entropy does not independently establish historical correctness,
predictive calibration or model adequacy.

### Posterior Credible Sets

A posterior credible set identifies candidate histories whose combined
probability reaches the requested proportion of posterior mass,
subject to finite-precision arithmetic.

```python
from rbia import posterior_credible_set

credible = posterior_credible_set(
    posterior,
    level=0.95,
)
```

The result is a Boolean array with the same shape as the posterior
probability matrix.

Histories are included in descending probability order, with all
equal-probability ties at the cutoff retained.

Consequently, the total included probability may exceed the
requested level.

Posterior credible sets do not independently guarantee frequentist
coverage or real-world historical correctness.

### Prior Sensitivity

```python
from rbia import prior_sensitivity

sensitivity = prior_sensitivity(
    model,
    observations,
    alternative_prior=[0.4, 0.3, 0.3],
)

print(sensitivity)
```

Prior sensitivity is measured using total variation distance:

```math
\operatorname{TV}(p,q)=\frac{1}{2}\sum_{h=1}^{K}\left|p_h-q_h\right|.
```

Values range from zero to one, subject to numerical precision.

### Observational Equivalence

```python
from rbia import equivalent_histories

print(equivalent_histories(model))
```

Histories with identical expected values over observed features
cannot be distinguished through their likelihoods under the
current shared Gaussian observation model.

Differences in posterior probabilities between equivalent histories
therefore arise from their prior probabilities.

---

## Predictive Probability Calibration

RBIA supports temperature scaling as an optional predictive
recalibration procedure.

Given predictive probabilities $p_h$, the temperature-scaled
probabilities are:

```math
q_h(T)=\frac{p_h^{1/T}}{\sum_{g=1}^{K}p_g^{1/T}}.
```

The temperature is fitted by minimising negative log loss on
independent labelled calibration data.

```python
from rbia import (
    fit_temperature,
    simulate,
    temperature_scale,
)

# Independent synthetic calibration observations.
calibration_data, calibration_labels = simulate(
    model,
    5000,
    seed=42,
)

calibration_probabilities = model.predict_proba(
    calibration_data
)

temperature = fit_temperature(
    calibration_probabilities,
    calibration_labels,
)

# Independent synthetic test observations.
test_data, test_labels = simulate(
    model,
    10000,
    seed=43,
)

test_probabilities = model.predict_proba(test_data)

calibrated_probabilities = temperature_scale(
    test_probabilities,
    temperature,
)

print("Fitted temperature:", temperature)
```

The implementation searches temperatures between 0.05 and 20.

- A temperature above one generally softens predictive probabilities.
- A temperature below one generally sharpens predictive probabilities.
- A temperature of one preserves the distribution mathematically.

Temperature scaling preserves mathematical class ordering, although
floating-point arithmetic may introduce ties or underflow.

Input probabilities equal to zero remain zero.

Calibration requires independent labelled data. The final test
dataset must not be used to estimate the temperature.

Calibrated predictive probabilities are not necessarily Bayesian
posteriors under the original observation model.

Temperature scaling does not guarantee improved real-world
calibration or correct model misspecification.

---

## Bootstrap Performance Evaluation

RBIA provides nonparametric percentile bootstrap confidence intervals
for multiclass Brier scores.

For $N$ observations and $K$ candidate histories, the multiclass
Brier score is:

```math
\operatorname{BS}=\frac{1}{N}\sum_{i=1}^{N}\sum_{h=1}^{K}\left(p_{ih}-\mathbf{1}\{y_i=h\}\right)^2.
```

Lower Brier scores indicate better probabilistic predictive
performance under this scoring convention.

```python
from rbia import bootstrap_brier_score

estimate, lower, upper = bootstrap_brier_score(
    probabilities=test_probabilities,
    labels=test_labels,
    n_resamples=5000,
    confidence=0.95,
    seed=42,
)

print("Brier score:", estimate)
print("95% confidence interval:", (lower, upper))
```

### Paired Predictive Comparison

Compare calibrated predictions against the original model using
the same independently evaluated observations:

```python
difference, lower, upper = bootstrap_brier_score(
    probabilities=calibrated_probabilities,
    labels=test_labels,
    reference=test_probabilities,
    n_resamples=5000,
    confidence=0.95,
    seed=42,
)

print("Brier score difference:", difference)
print("95% confidence interval:", (lower, upper))
```

A negative difference favours the calibrated predictions.

The bootstrap resamples complete observation cases, preserving
the pairing between predictions and true labels.

These confidence intervals are approximate and conditional on
fixed prediction models.

They do not incorporate training uncertainty or parameter
uncertainty and may be unreliable for small or degenerate samples.

The implementation assumes independent held-out observations.
It should not be applied directly to clustered data, repeated
measurements or pooled cross-validation predictions as a general
out-of-sample performance interval.

### Bounded Vectorised Bootstrap Resampling

The bootstrap implementation precomputes the loss of each held-out
observation. For a single model, define the per-observation loss as:

```math
L_i=\sum_{h=1}^{K}\left(p_{ih}-\mathbf{1}\{y_i=h\}\right)^2.
```

For paired comparisons, $L_i$ is instead the difference between
primary and reference losses on the same observation.

For each replicate $r$, independently sample $N$ indices with
replacement from $`\{1,\ldots,N\}`$ and compute:

```math
B_r=\frac{1}{N}\sum_{j=1}^{N}L_{I_{rj}}.
```

Rather than evaluating one replicate per Python iteration, RBIA
constructs batches of sampled indices and evaluates their mean losses
simultaneously using NumPy. The percentile interval is calculated from
all replicate means. The point estimate remains the mean of the
original per-observation losses, not the mean of the bootstrap draws.

For $R$ requested replicates, the nominal internal batch size is:

```math
B_{\mathrm{boot}}=\max\left(1,\left\lfloor\frac{131072}{N}\right\rfloor\right).
```

The final batch may contain fewer replicates. For datasets larger
than 131,072 observations, the implementation processes one replicate
at a time. The threshold limits the number of sampled indices per
batch for smaller datasets; it is not a strict memory limit for all
input sizes.

The resampling stage still requires $O(RN)$ arithmetic work, but
reduces Python loop overhead. Temporary index and gathered-loss
arrays use $`O(N\min(R,B_{\mathrm{boot}}))`$ storage; the replicate
means require $O(R)$ storage. This excludes the input predictions,
per-observation loss construction and percentile calculation workspace.

The statistical estimator, paired resampling procedure, confidence
interval definition and public function signature are unchanged.
A fixed seed supports reproducibility within a fixed numerical
environment. Bit-for-bit equality across NumPy versions or platforms
is not guaranteed.

The optimisation trades additional temporary memory for reduced
runtime on small and medium datasets. Large datasets may receive
little or no speed improvement. It does not improve the statistical
validity of the bootstrap interval or the accuracy of the historical
inference model.

---

## Mathematical Foundations

RBIA is formulated as a finite Bayesian inverse problem.

### Historical Hypothesis Space

Let the candidate historical hypothesis space be:

```math
\mathcal{H}=\{H_1,H_2,\ldots,H_K\}.
```

Each hypothesis represents a specified historical configuration,
including event ages, event strengths and expected signatures.

### Historical Forward Operator

The expected observation for history $h$ and feature $j$ is:

```math
m_{hj}=b_j+\sum_{e=1}^{E}s_{he}a_{ej}\exp(-\lambda_e t_{he}).
```

| Symbol | Interpretation |
|---|---|
| $m_{hj}$ | Expected feature value under history $h$ |
| $b_j$ | Baseline feature value |
| $s_{he}$ | Strength of event $e$ under history $h$ |
| $a_{ej}$ | Feature-level event signature |
| $`\lambda_e`$ | Event-specific decay rate |
| $t_{he}$ | Candidate historical event age |
| $E$ | Number of potential historical events |
| $K$ | Number of candidate histories |

### Gaussian Observation Model

The current implementation assumes shared, conditionally independent
Gaussian measurement errors.

For a feature observation $x_j$:

```math
X_j\mid H_h\sim\mathcal{N}(m_{hj},\sigma_j^2).
```

Let $`\mathcal{O}`$ denote the set of observed features.

The likelihood is:

```math
L_h(x)=\prod_{j\in\mathcal{O}}\frac{1}{\sqrt{2\pi}\sigma_j}\exp\left(-\frac{(x_j-m_{hj})^2}{2\sigma_j^2}\right).
```

### Bayesian Posterior

Given prior probability $`\pi_h`$:

```math
P(H_h\mid x)=\frac{\pi_hL_h(x)}{\sum_{g=1}^{K}\pi_gL_g(x)}.
```

The implemented inference targets the exact finite Bayesian posterior
under the specified model, subject to finite-precision arithmetic
and the documented numerical safeguards.

### Stable Log-Space Inference

Because Gaussian normalisation terms are shared across histories,
they cancel during posterior normalisation.

The resulting log-weight is:

```math
z_h=\log(\pi_h)-\frac{1}{2}\sum_{j\in\mathcal{O}}\left(\frac{x_j-m_{hj}}{\sigma_j}\right)^2.
```

Posterior probabilities are computed using centred exponential
normalisation:

```math
P(H_h\mid x)=\frac{\exp(z_h-z_{\max})}{\sum_{g=1}^{K}\exp(z_g-z_{\max})}.
```

This transformation mitigates numerical overflow and underflow
during posterior normalisation.

### Missing Observations

Unavailable measurements are marginalised by excluding their
likelihood contributions when the missingness mechanism is ignorable
under the specified model.

When no informative measurements are available:

```math
P(H_h\mid x)=\pi_h.
```

The implementation bypasses unnecessary likelihood evaluation
for entirely uninformative observation batches.

### Mathematical Documentation

Formal definitions, derivations, propositions, proofs and numerical
constraints are available in:

- [Mathematical Foundations](docs/theory.md)
- [Mathematical Proof Library](docs/proofs/README.md)
- [Public API and Numerical Constraints](docs/api.md)

Established mathematical identities are not presented as original
mathematical theorems of RBIA.

---

## Public Python Interface

The principal public functions are available directly from the
`rbia` package:

```python
from rbia import (
    ImprintModel,
    bootstrap_brier_score,
    equivalent_histories,
    exponential_means,
    fit_temperature,
    posterior_credible_set,
    posterior_entropy,
    prior_sensitivity,
    simulate,
    temperature_scale,
)
```

| Function or Method | Purpose |
|---|---|
| `exponential_means()` | Construct historical forward-model means |
| `ImprintModel()` | Define a finite Bayesian historical model |
| `predict_proba()` | Calculate posterior probability distributions |
| `iter_predict_proba()` | Generate posterior probabilities in batches |
| `equivalent_histories()` | Identify observationally equivalent histories |
| `prior_sensitivity()` | Evaluate dependence on alternative prior assumptions |
| `posterior_entropy()` | Calculate posterior Shannon entropy |
| `posterior_credible_set()` | Identify high-probability candidate-history sets |
| `fit_temperature()` | Estimate a predictive calibration temperature |
| `temperature_scale()` | Transform predictive probabilities |
| `bootstrap_brier_score()` | Estimate Brier scores and bootstrap intervals |
| `simulate()` | Generate synthetic observations and labels |

See the [Public API documentation](docs/api.md) and individual
function docstrings for parameters, return values and constraints.

---

## Computational Architecture

RBIA follows a modular scientific computing architecture.

```mermaid
flowchart TD
    A[Input validation] --> B[Historical forward model]
    A --> C[Bayesian inference engine]
    B --> C
    C --> D[Posterior distributions]
    D --> E[Uncertainty diagnostics]
    D --> F[Credible sets]
    D --> G[Predictive calibration]
    D --> H[Bootstrap evaluation]
    C --> I[Synthetic simulation]
    J[Independent tests and benchmarks] -.-> B
    J -.-> C
    J -.-> E
    J -.-> F
    J -.-> G
    J -.-> H
```

### Source Modules

| Module | Responsibility |
|---|---|
| `models.py` | Historical forward modelling |
| `inference.py` | Bayesian posterior computation |
| `_validation.py` | Numerical input validation |
| `_covariance.py` | Internal covariance matrix validation |
| `diagnostics.py` | Observational equivalence and prior sensitivity |
| `uncertainty.py` | Posterior entropy |
| `credible.py` | Posterior credible-set construction |
| `calibration.py` | Predictive temperature scaling |
| `bootstrap.py` | Brier-score evaluation and bounded vectorised bootstrap resampling |
| `simulation.py` | Synthetic data generation |

The inference engine remains separate from predictive calibration
and performance evaluation.

Statistical diagnostics are optional and are executed only when
explicitly requested.

Internal covariance validation is groundwork for future development.
Full covariance posterior inference is not currently implemented.

---

## Numerical Reliability

RBIA prioritises numerical reliability alongside computational
efficiency.

The current implementation incorporates:

- Stable logarithmic prior normalisation.
- Stable posterior exponential normalisation.
- Strict numerical input validation.
- Explicit handling of missing observations.
- Exclusion of zero-prior hypotheses from likelihood evaluation.
- Elimination of likelihood contributions common to all supported histories.
- Reusable numerical working arrays.
- Cached supported-history indices.
- Exact-rational Gaussian likelihood contrasts for difficult observations.
- Adaptive Decimal precision during historical forward modelling.
- Precision-aware exponential factor memoisation.
- Bounded temporary caches.
- Early return for entirely uninformative observation batches.
- Batched posterior computation.
- Bounded vectorised bootstrap resampling for predictive evaluation.

### Adaptive Forward-Model Arithmetic

The historical forward operator initially uses 80-digit Decimal
arithmetic.

When the cancellation heuristic indicates severe numerical
cancellation, the calculation is repeated using 1100-digit precision.

These safeguards mitigate selected difficult numerical conditions.
They do not constitute a universal proof of correctly rounded
transcendental calculations.

### Precision-Aware Exponential Memoisation

Repeated exponential factors are reused when identical decay arguments
occur at the same arithmetic precision.

The cache is local to each forward-model calculation and bounded
to control memory consumption.

This optimisation is particularly useful for structured candidate
history grids containing repeated event ages.

Workloads with entirely unique decay arguments may incur a small
cache lookup overhead.

### Exact-Rational Likelihood Contrasts

For difficult observations, RBIA can evaluate Gaussian likelihood
contrasts using exact rational arithmetic.

Relative to a reference history $r$:

```math
\ell_h-\ell_r=\sum_{j\in\mathcal{O}}\frac{m_{hj}-m_{rj}}{\sigma_j^2}\left(x_j-\frac{m_{hj}+m_{rj}}{2}\right).
```

The contrasts are centred before conversion to floating-point values.

This approach mitigates selected extreme overflow and cancellation
conditions.

Extreme numerical workloads may be substantially slower than
ordinary-scale inference.

### Bootstrap Computational Efficiency

Bootstrap resampling evaluates multiple replicate means in a single
NumPy operation when the observation count permits.

The nominal sampled-index budget is 131,072 per batch, with at least
one complete replicate processed at a time.

This can improve computational throughput without changing the
Bayesian inference engine or the bootstrap estimator.

See [Bounded Vectorised Bootstrap Resampling](#bounded-vectorised-bootstrap-resampling)
for the mathematical formulation and memory trade-offs.

---

## Large-Scale Inference

RBIA supports batched computation for large observation matrices.

```python
for probabilities in model.iter_predict_proba(
    observations,
    batch_size=4096,
):
    print(probabilities.shape)
```

This interface avoids materialising the complete posterior output
matrix simultaneously.

A NumPy memory-mapped array can be supplied directly.

For external storage systems, load numerical observations in
chunks and call `predict_proba()` on each chunk.

Do not modify input observations while consuming a batch iterator.

### Computational Complexity

Let:

- $N$ denote the number of observations.
- $K$ denote the number of candidate histories.
- $D$ denote the number of measurement features.
- $B$ denote the inference batch size.

Ordinary Gaussian posterior computation has worst-case arithmetic
complexity:

```math
O(NKD).
```

The ordinary inference working memory is approximately:

```math
O(BD+BK).
```

This excludes model storage, input conversion and the complete output
matrix allocated by `predict_proba()`.

The exact-rational fallback has additional arithmetic and storage
costs that depend on the numerical inputs.

The forward operator requires approximately $O(KED)$ arithmetic
operations, with additional costs for high-precision exponentials
and adaptive Decimal arithmetic.

Candidate history grids may grow combinatorially as additional
historical events and candidate ages are introduced.

---

## Verification and Validation

RBIA includes automated regression testing, independent numerical
reference comparisons, synthetic recovery experiments, external
empirical benchmarks and package validation.

### Current Development Verification

The GitHub Actions run associated with commit `0df9665`, recorded
on 10 December 2026 after the bootstrap optimisation, produced
the following results (coverage figures from the Python 3.13 job):

| Verification procedure | Recorded result |
|---|---:|
| Automated regression tests | 296 passed |
| Measured statements covered | 493 / 494 |
| Total measured branches | 192 |
| Partial branches (coverage report) | 2 |
| Combined coverage | 99% |
| Python versions tested | 3.10, 3.11, 3.12, 3.13 |
| Ruff static analysis | Passed |
| Source distribution build | Passed |
| Python wheel build | Passed |
| Twine package validation | Passed |
| Installed-wheel regression tests | 296 passed |

[View the recorded GitHub Actions run](https://github.com/hte-1313/reverse-bayesian-imprinting-analysis/actions/runs/48565432714).

These figures describe a specific verified development commit.
They are not dynamically updated test totals or a guarantee that
future revisions will retain identical coverage.

### Bootstrap Resampling Performance

A local timing experiment compared the original per-replicate loop
with the bounded vectorised resampling kernel. Both implementations
used identical precomputed synthetic losses and random seeds.

| Observations | Resamples | Original loop | Batched kernel | Speedup |
|---:|---:|---:|---:|---:|
| 100 | 5,000 | 34.751 ms | 2.415 ms | 14.39x |
| 1,000 | 5,000 | 61.346 ms | 23.063 ms | 2.66x |
| 10,000 | 5,000 | 267.739 ms | 189.754 ms | 1.41x |
| 140,000 | 100 | 59.051 ms | 65.032 ms | 0.91x |

Timings are medians of three runs for each implementation on Linux
x86-64 with an AMD EPYC 9V74 processor, Python 3.13.5 and NumPy 2.3.5.

The synthetic loss vectors were generated using
`np.random.default_rng(9).uniform(0, 2, N)`; both resampling kernels
used `np.random.default_rng(42)`.

All four tested workloads produced exactly identical replicate means
in this environment.

The benchmark measures the resampling kernel, including random index
generation, allocation and mean calculation. It excludes probability
validation, per-observation loss construction and percentile interval
calculation.

It is not an end-to-end bootstrap or inference benchmark.

The large-input result demonstrates that batching does not guarantee
a speedup. These local measurements are hardware- and environment-specific,
not an independent performance certification.

### Historical Numerical Verification Baseline

The earlier v0.1.3 verification baseline includes:

| Verification procedure | Recorded result |
|---|---:|
| Source tests | 193 passed |
| Statement coverage | 100% |
| Measured branch coverage | 100% |
| High-precision forward audit | 48 cases passed |
| High-precision posterior audit | 144 rows passed |
| External posterior reference comparisons | 28,452 rows |
| Maximum recorded posterior discrepancy | 4.22e-15 |

These historical results are retained for reproducibility and
should not be confused with the current expanded test suite.

See the [Verification Report](docs/verification.md) for the recorded
methodology and numerical limitations.

### External Empirical Evaluation

RBIA has been evaluated using public datasets involving wine
classification, diagnostic classification and historical survey
responses.

The recorded complete-data classification results include:

| Dataset | RBIA accuracy | Logistic regression accuracy |
|---|---:|---:|
| Wine | 96.07% | 98.31% |
| Breast cancer | 94.20% | 97.89% |
| Fair survey | 69.82% | 72.09% |

The empirical audit also evaluates artificially missing observations,
prior-only baselines, probabilistic scoring and independent Gaussian
posterior reference calculations.

On the wine dataset with 50% artificially missing measurements,
RBIA achieved 90.45% accuracy compared with 84.83% for logistic
regression under the recorded evaluation protocol.

These results are dataset-specific.

The existing evaluation identifies substantial probability
miscalibration in some settings involving correlated measurements.

The benchmarks do not establish general superiority over existing
statistical methods and do not independently validate historical
event-age reconstruction.

- [External Empirical Audit](docs/empirical.md)
- [Recorded Empirical Results](benchmarks/empirical_results.json)

Successful computational verification does not independently
establish scientific or empirical validity.

---

## Potential Applications

RBIA is intended for investigation of inverse problems involving
historical signatures and incomplete present-day measurements.

Potential research applications include:

| Domain | Illustrative inverse problem |
|---|---|
| Engineering | Reconstruction of candidate equipment usage histories |
| Reliability science | Inference concerning historical degradation conditions |
| Environmental modelling | Comparison of candidate past exposure scenarios |
| Materials science | Inference concerning candidate historical treatments |
| Computational biology | Investigation of persistent historical biological signatures |
| Archaeological modelling | Comparison of specified historical process hypotheses |
| Scientific simulation | Investigation of inverse-problem identifiability |
| Statistical research | Evaluation of uncertainty in finite historical inference |

These are prospective research applications, not claims of validated
domain-specific performance.

Each application requires independent assessment of the observation
model, historical signatures, decay dynamics and measurement noise.

---

## Scope and Limitations

The current implementation supports finite, explicitly specified
historical hypothesis spaces.

It does not currently:

- Discover unknown historical events automatically.
- Learn unknown event signatures.
- Estimate unknown decay rates automatically.
- Infer continuous event ages.
- Estimate unknown event strengths automatically.
- Implement full covariance Bayesian posterior inference.
- Establish causal relationships.
- Incorporate full parameter uncertainty into posterior inference.
- Guarantee correct inference under model misspecification.
- Recover hypotheses absent from the supplied candidate space.

### Observation Assumptions

The current likelihood assumes conditionally independent Gaussian
measurement errors with shared feature-specific standard deviations.

Correlated measurements may result in redundant evidence and
overconfident posterior probabilities.

### Historical Identifiability

Different historical processes can produce identical expected
observable signatures.

No statistical inference algorithm can distinguish observationally
equivalent histories using those measurements alone under the
specified model.

### Missingness

Missing observations are represented by `np.nan`.

Marginalisation is appropriate when the missingness mechanism
can be ignored under the specified observation model.

Informative missingness may require a separate statistical model.

### Scientific Interpretation

All historical probabilities are conditional on the supplied:

- Candidate hypothesis space.
- Prior distribution.
- Forward operator.
- Event signatures and attenuation parameters.
- Observation likelihood.
- Measurement uncertainty.

Temperature scaling, entropy and credible sets do not independently
establish historical correctness.

RBIA has not been independently validated for high-stakes
decision-making, clinical diagnosis or other safety-critical use.

---

## Reproducibility

### Run Automated Tests

```bash
python -m pip install -e '.[dev,audit]'
ruff check .
python -m pytest --cov=rbia --cov-branch --cov-report=term-missing
```

### Run Bootstrap Regression Tests

```bash
python -m pytest tests/test_bootstrap.py -q
```

These tests exercise the public bootstrap interface. For complete
verification, run the full regression suite as described above.

### Run Synthetic Recovery

```bash
python examples/synthetic_recovery.py
```

### Run Scalability Benchmark

```bash
python benchmarks/scalability.py --rows 1000000 --batch-size 4096
```

### Run High-Precision Numerical Audit

```bash
python -m pip install '.[audit]'
python benchmarks/numerical_audit.py
```

### Run External Empirical Evaluation

```bash
python -m pip install '.[empirical]'
python benchmarks/empirical_audit.py
```

### Build the Python Package

```bash
python -m pip install build twine
python -m build
python -m twine check dist/*
```

For reproducible computational research, record:

- Exact repository commit or software release.
- Python and NumPy versions.
- Optional dependency versions.
- Operating system and hardware.
- Random seeds.
- Input data and preprocessing procedures.
- Historical model parameters.
- Prior probabilities.
- Measurement uncertainty.
- Benchmark configuration.

Execution time, memory consumption and stochastic simulation results
may vary across numerical environments.

---

## Documentation

### Mathematical Foundations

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

### Development and Governance

- [Research and Development Roadmap](ROADMAP.md)
- [Contribution Guidelines](CONTRIBUTING.md)
- [Release Preparation](docs/release.md)
- [Changelog](CHANGELOG.md)
- [Security Policy](SECURITY.md)

---

## Research Roadmap

RBIA remains under active research and development.

Future development objectives include:

- Covariance-aware Gaussian inference.
- Independent predictive calibration assessment.
- Feature-specific attenuation mechanisms.
- Generalised historical imprint functions.
- Continuous historical parameter estimation.
- Hierarchical Bayesian parameter learning.
- Model adequacy and misspecification diagnostics.
- Practical identifiability assessment.
- Independent historical reconstruction experiments.
- Comparative statistical benchmarking.
- Cross-platform computational verification.
- Stable and reproducible software releases.

These are planned research directions rather than claims of
currently implemented functionality or guaranteed future outcomes.

Development prioritises:

1. Mathematical correctness.
2. Numerical reliability.
3. Statistical validity.
4. Computational efficiency.
5. Reproducibility.
6. Transparent reporting of limitations.
7. Maintainability and usability.

See the [Research Roadmap](ROADMAP.md).

---

## Citation

If RBIA is used in academic research, scientific publications
or computational experiments, please cite the exact software
version or repository commit used.

Citation metadata is provided in:

[CITATION.cff](CITATION.cff)

Repository:

https://github.com/hte-1313/reverse-bayesian-imprinting-analysis

A formal software citation should identify the authors, software
version, release year and permanent identifier when available.

---

## Contributions

Contributions are welcome in the areas of:

- Mathematical verification.
- Numerical analysis.
- Statistical methodology.
- Computational optimisation.
- Independent empirical evaluation.
- Software engineering.
- Scientific documentation.
- Reproducible benchmark development.

Contributions should preserve numerical reliability, explicitly
document statistical assumptions and include appropriate tests.

Please consult the [Contribution Guidelines](CONTRIBUTING.md)
before submitting changes.

Report software defects through the repository issue tracker.

For security-related concerns, see the [Security Policy](SECURITY.md).

---

## Licence

Reverse Bayesian Imprinting Analysis is distributed under the
BSD 3-Clause licence.

See [LICENSE](LICENSE) for the complete licence terms.

---

**Reverse Bayesian Imprinting Analysis (RBIA)**

Mathematical modelling. Bayesian inference. Numerical reliability.
Statistical uncertainty. Reproducible scientific computation.
