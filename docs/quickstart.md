
---
title: Quick Start
description: Learn historical forward modelling, Bayesian inference and uncertainty quantification using RBIA.
---

# Quick Start

This guide introduces the mathematical and computational
principles of Reverse Bayesian Imprinting Analysis (RBIA)
through a reproducible historical inference example.

By the end of this guide, you will be able to:

- Define candidate historical hypotheses.
- Construct a historical forward model.
- Calculate Bayesian posterior probabilities.
- Handle incomplete observations.
- Evaluate posterior uncertainty.
- Investigate historical identifiability.
- Assess predictive calibration.
- Estimate bootstrap confidence intervals.

!!! info "Prerequisites"

    RBIA must be installed before running these examples.

    See the [installation guide](installation.md) for
    installation and environment configuration instructions.

    All examples on this page are intended to be executed
    sequentially within the same Python session.

---

## 1. Define the historical inverse problem

Suppose a historical event produces a measurable statistical
signature that gradually attenuates over time.

We consider three candidate historical hypotheses:

| Hypothesis | Description |
|---|---|
| No exposure | The historical event did not occur |
| Recent exposure | The event occurred recently |
| Older exposure | The event occurred two time units ago |

The objective is to estimate the relative probabilities of
these hypotheses using present-day measurements.

The candidate hypothesis space is:

```math
\mathcal{H}=\{H_1,H_2,H_3\}.
```

The hypotheses are specified before inference.

RBIA does not automatically discover historical events outside
the supplied candidate hypothesis space.

---

## 2. Import RBIA

```python
import numpy as np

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

NumPy is used to represent observations, historical parameters
and posterior probability distributions.

---

## 3. Construct the historical forward model

The exponential historical forward operator is:

```math
m_{hj}=b_j+\sum_{e=1}^{E}s_{he}a_{ej}\exp(-\lambda_e t_{he}).
```

The forward operator maps historical parameters to expected
present-day observations.

```python
means = exponential_means(
    baseline=[0.0, 0.0],
    signatures=[[4.0, -2.0]],
    ages=[[0.0], [0.0], [2.0]],
    decay=0.5,
    strengths=[[0.0], [1.0], [1.0]],
)

print(means.round(6))
```

Expected output:

```text
[[ 0.        0.      ]
 [ 4.       -2.      ]
 [ 1.471518 -0.735759]]
```

Each row represents the expected measurements associated with
one candidate historical hypothesis.

### Model parameters

| Parameter | Interpretation |
|---|---|
| `baseline` | Expected feature values without historical exposure |
| `signatures` | Expected effects associated with historical events |
| `ages` | Candidate event ages |
| `decay` | Nonnegative exponential attenuation rate |
| `strengths` | Event strength within each candidate history |

A strength of zero represents an inactive or absent event.

### Exponential attenuation

For a single event, its remaining imprint amplitude is:

```math
c(t)=s\exp(-\lambda t).
```

When the decay rate is positive, the corresponding half-life is:

```math
t_{1/2}=\frac{\log 2}{\lambda}.
```

The decay rate and event age must use consistent time units.

[Explore exponential dynamics](02-exponential-dynamics.md){ .md-button }

---

## 4. Define the Bayesian inference model

```python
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
```

The model combines expected historical signatures with
measurement uncertainty and prior probabilities.

### Prior probabilities

The prior distribution represents the relative probabilities
assigned to candidate histories before evaluating observations.

```math
\pi=(0.6,\;0.2,\;0.2).
```

RBIA accepts nonnegative prior weights and normalises them
internally.

At least one prior weight must be positive.

### Measurement uncertainty

The current observation model assumes conditionally independent
Gaussian measurement errors.

```math
X_j\mid H_h\sim\mathcal{N}(m_{hj},\sigma_j^2).
```

The `noise` parameter specifies standard deviations rather
than variances.

Measurement standard deviations must be strictly positive.

!!! warning "Observation assumptions"

    The current public inference implementation does not support
    full covariance Gaussian likelihoods.

    Correlated features may result in overconfident posterior
    probabilities.

---

## 5. Supply present-day observations

```python
observations = np.array([
    [3.8, -1.9],
    [1.4, -0.7],
    [0.1, np.nan],
])
```

Each row represents a separate observation.

Each column corresponds to a measurement feature.

The third observation contains a missing measurement,
represented explicitly using `np.nan`.

RBIA marginalises unavailable features under the specified
observation model when the missingness mechanism is ignorable.

---

## 6. Calculate historical posterior probabilities

Bayes' theorem combines prior probabilities with the
observation likelihood.

```math
P(H_h\mid x)=\frac{\pi_hL_h(x)}{\sum_{g=1}^{K}\pi_gL_g(x)}.
```

Calculate the posterior distributions:

```python
posterior = model.predict_proba(observations)

print(model.names)
print(posterior.round(4))
```

Each posterior row contains probabilities over the candidate
histories in the order specified by `model.names`.

### Illustrative results

| Observation | Most probable candidate history |
|---|---|
| 3.8, -1.9 | Recent exposure |
| 1.4, -0.7 | Older exposure |
| 0.1, missing | No exposure |

These results are conditional on the supplied historical
model, prior probabilities and measurement uncertainty.

They do not independently establish that a historical event
actually occurred.

### Posterior normalisation

Verify that every posterior row sums to one:

```python
assert np.allclose(
    posterior.sum(axis=1),
    1.0,
)
```

The mathematical normalisation condition is:

```math
\sum_{h=1}^{K}P(H_h\mid x)=1.
```

[Explore Bayesian inference](06-bayes.md){ .md-button }

---

## 7. Identify the most probable candidate history

The maximum a posteriori decision selects the history
with the largest posterior probability.

```math
\widehat{h}_{\mathrm{MAP}}=\operatorname*{arg\,max}_{h}P(H_h\mid x).
```

```python
indices = posterior.argmax(axis=1)

predicted_histories = np.asarray(model.names)[indices]

print(predicted_histories)
```

Expected output:

```text
['Recent exposure' 'Older exposure' 'No exposure']
```

A maximum-posterior decision is optimal under the specified
model when incorrect classifications have equal loss.

If multiple histories have identical maximum probabilities,
NumPy's `argmax` selects the first occurrence.

Alternative decision objectives may require different
statistical loss functions.

[Explore Bayesian decision theory](07-decision-theory.md){ .md-button }

---

## 8. Handle completely missing observations

If no informative measurements are available, the posterior
distribution reduces mathematically to the prior distribution.

```math
P(H_h\mid x_{\mathrm{missing}})=\pi_h.
```

```python
missing_observation = np.array([
    [np.nan, np.nan],
])

missing_posterior = model.predict_proba(
    missing_observation
)

print(missing_posterior)
```

Expected output:

```text
[[0.6 0.2 0.2]]
```

RBIA avoids unnecessary likelihood evaluation for entirely
uninformative observation batches.

!!! note "Missingness"

    This treatment assumes the missingness mechanism can
    be ignored under the specified observation model.

    Informative missingness may require an additional
    statistical model.

---

## 9. Quantify posterior uncertainty

### Shannon entropy

Posterior entropy measures uncertainty within the candidate
hypothesis space.

```math
S(p)=-\sum_{h=1}^{K}p_h\log(p_h).
```

Calculate the posterior entropy of every observation:

```python
entropy = posterior_entropy(posterior)

print(entropy)
```

For a posterior distribution over K candidate histories:

```math
0\leq S(p)\leq\log K.
```

The lower bound corresponds to complete posterior concentration.

The upper bound corresponds to a uniform posterior distribution
over all K histories.

Entropy is expressed in natural logarithmic units, or nats.

Low entropy does not necessarily indicate that the model
is correctly specified or that its predictions are calibrated.

### Posterior credible sets

Calculate a credible set containing at least approximately
95 percent of the represented posterior probability mass.

```python
credible = posterior_credible_set(
    posterior,
    level=0.95,
)

for i, mask in enumerate(credible):
    histories = np.asarray(model.names)[mask]
    mass = posterior[i, mask].sum()

    print(
        f"Observation {i + 1}:",
        histories.tolist(),
        "Posterior mass:",
        round(float(mass), 6),
    )
```

Histories are included in descending probability order,
with all probability ties at the inclusion threshold retained.

The resulting posterior mass may exceed the requested level.

!!! warning "Credible sets are conditional"

    A 95 percent posterior credible set does not independently
    guarantee 95 percent empirical coverage.

    Coverage depends on model adequacy, prior assumptions
    and the relationship between the model and real data.

---

## 10. Investigate historical identifiability

Different historical hypotheses may produce identical
expected present-day measurements.

```python
groups = equivalent_histories(model)

print(groups)
```

For the current model, all three expected feature vectors
are distinct, so the result is:

```text
()
```

To demonstrate observational equivalence:

```python
equivalent_model = ImprintModel(
    means=[
        [0.0, 1.0],
        [0.0, 1.0],
        [2.0, 3.0],
    ],
    noise=1.0,
    prior=[0.3, 0.3, 0.4],
    names=[
        "History A",
        "History B",
        "History C",
    ],
)

print(equivalent_histories(equivalent_model))
```

Expected output:

```text
(('History A', 'History B'),)
```

Under the shared Gaussian observation model, identical
expected feature vectors produce identical likelihoods.

For equivalent histories with positive prior probabilities:

```math
\frac{P(H_a\mid x)}{P(H_b\mid x)}=\frac{\pi_a}{\pi_b}.
```

The available observations cannot distinguish these histories
through their likelihoods.

This diagnostic detects exact equivalence rather than
approximate statistical similarity.

[Explore historical identifiability](09-identifiability.md){ .md-button }

---

## 11. Evaluate prior sensitivity

Historical inference may depend substantially on the
chosen prior distribution.

RBIA measures posterior sensitivity using total
variation distance.

```math
\operatorname{TV}(p,q)=\frac{1}{2}\sum_{h=1}^{K}\left|p_h-q_h\right|.
```

```python
sensitivity = prior_sensitivity(
    model,
    observations,
    alternative_prior=[0.4, 0.3, 0.3],
)

print(sensitivity)
```

| Total variation distance | Interpretation |
|---|---|
| 0 | Identical posterior distributions |
| Between 0 and 1 | Different posterior distributions |
| 1 | Disjoint probability distributions |

A large distance indicates substantial sensitivity to
the particular alternative prior.

A small distance does not establish robustness to all
possible prior distributions.

---

## 12. Generate synthetic historical observations

RBIA provides reproducible synthetic simulation under
the specified generative model.

```python
synthetic_data, historical_labels = simulate(
    model,
    10000,
    seed=42,
    missing_rate=0.2,
)

print(synthetic_data.shape)
print(historical_labels.shape)
```

Synthetic historical labels are integer indices corresponding
to the candidate histories.

Calculate posterior probabilities:

```python
synthetic_posterior = model.predict_proba(
    synthetic_data
)

predictions = synthetic_posterior.argmax(axis=1)

accuracy = np.mean(
    predictions == historical_labels
)

print("Synthetic accuracy:", accuracy)
```

The `missing_rate` parameter introduces independently
missing feature measurements.

Synthetic recovery experiments are useful for checking
implementation behaviour under known assumptions.

They do not independently establish real-world historical
reconstruction accuracy.

---

## 13. Assess predictive probability calibration

Temperature scaling optionally transforms predictive
probabilities.

```math
q_h(T)=\frac{p_h^{1/T}}{\sum_{g=1}^{K}p_g^{1/T}}.
```

Generate independent calibration observations:

```python
calibration_data, calibration_labels = simulate(
    model,
    5000,
    seed=100,
)

calibration_probabilities = model.predict_proba(
    calibration_data
)
```

Fit the calibration temperature:

```python
temperature = fit_temperature(
    calibration_probabilities,
    calibration_labels,
)

print("Temperature:", temperature)
```

Generate a separate test dataset:

```python
test_data, test_labels = simulate(
    model,
    10000,
    seed=101,
)

test_probabilities = model.predict_proba(
    test_data
)
```

Apply temperature scaling:

```python
calibrated_probabilities = temperature_scale(
    test_probabilities,
    temperature,
)
```

The temperature optimisation searches the interval
from 0.05 to 20.

| Temperature | Mathematical effect |
|---|---|
| Below 1 | Sharpens probability distributions |
| Equal to 1 | Preserves probability distributions |
| Above 1 | Softens probability distributions |

Floating-point arithmetic may introduce probability ties
or underflow.

Input probabilities equal to zero remain zero.

Calibration data must be independent of the data used
to fit the prediction model and the final test data.

!!! warning "Calibration is not Bayesian inversion"

    Temperature-scaled probabilities are predictive
    recalibrations rather than exact Bayesian posteriors
    under the original observation model.

    Temperature scaling does not guarantee improved
    predictive performance.

---

## 14. Evaluate probabilistic predictions

The multiclass Brier score evaluates predicted probabilities
against known historical labels.

```math
\operatorname{BS}=\frac{1}{N}\sum_{i=1}^{N}\sum_{h=1}^{K}\left(p_{ih}-\mathbf{1}\{y_i=h\}\right)^2.
```

Calculate a Brier score and approximate bootstrap confidence
interval:

```python
estimate, lower, upper = bootstrap_brier_score(
    probabilities=test_probabilities,
    labels=test_labels,
    n_resamples=5000,
    confidence=0.95,
    seed=42,
)

print("Brier score:", estimate)
print("95% interval:", lower, upper)
```

Lower Brier scores indicate better probabilistic predictive
performance under this scoring convention.

### Paired predictive comparison

Compare calibrated predictions with the original Bayesian
predictions using the same held-out observations.

```python
difference, lower, upper = bootstrap_brier_score(
    probabilities=calibrated_probabilities,
    labels=test_labels,
    reference=test_probabilities,
    n_resamples=5000,
    confidence=0.95,
    seed=42,
)

print("Brier difference:", difference)
print("95% interval:", lower, upper)
```

The paired difference is:

```math
\Delta B=B_{\mathrm{calibrated}}-B_{\mathrm{original}}.
```

A negative difference favours the calibrated predictions.

An interval containing zero does not establish that the
two prediction procedures are equivalent.

### Computational efficiency

RBIA uses bounded vectorised bootstrap resampling to
evaluate multiple replicates simultaneously.

For N observations, the nominal internal batch size is:

```math
B_{\mathrm{boot}}=\max\left(1,\left\lfloor\frac{131072}{N}\right\rfloor\right).
```

This reduces Python-level iteration overhead without
changing the underlying bootstrap estimator.

Large datasets exceeding the target index budget
are processed one replicate at a time.

!!! warning "Bootstrap assumptions"

    The bootstrap procedure assumes independent held-out
    observations and fixed prediction models.

    The confidence intervals are approximate and do not
    incorporate training or parameter uncertainty.

    Clustered observations, repeated measurements and pooled
    cross-validation predictions require alternative statistical
    treatment.

---

## 15. Process large datasets

RBIA supports batched posterior inference.

```python
for probabilities in model.iter_predict_proba(
    synthetic_data,
    batch_size=4096,
):
    print(probabilities.shape)
```

This interface avoids materialising the complete posterior
output matrix simultaneously.

Let N denote the number of observations, K the number of
candidate histories and D the number of measurement features.

Ordinary Gaussian inference requires approximately:

```math
O(NKD).
```

For an inference batch size B, ordinary intermediate
working memory is approximately:

```math
O(BD+BK).
```

These expressions exclude model storage, input conversion,
the complete output matrix and additional costs associated
with exact-rational numerical fallbacks.

[Explore computational complexity](16-complexity.md){ .md-button }

---

## 16. Recommended scientific workflow

```mermaid
flowchart TD
    A[Define scientific inverse problem] --> B[Specify candidate histories]
    B --> C[Establish historical signatures]
    C --> D[Construct forward model]
    D --> E[Specify priors and noise]
    E --> F[Calculate posterior probabilities]
    F --> G[Assess identifiability]
    F --> H[Quantify uncertainty]
    G --> I[Independent empirical evaluation]
    H --> I
    I --> J[Assess model adequacy]
    J --> K[Report findings and limitations]
```

A rigorous application of RBIA requires more than obtaining
posterior probabilities.

Historical event signatures, decay mechanisms and measurement
uncertainty should be established using independent scientific
or experimental evidence.

The model should be evaluated against appropriate statistical
baselines and known historical outcomes where available.

---

## 17. Important limitations

The current public implementation is restricted to finite,
explicitly specified historical hypotheses.

RBIA does not automatically:

- Discover unknown historical events.
- Learn unknown historical event signatures.
- Estimate continuous event ages.
- Learn unknown decay rates.
- Infer unknown event strengths.
- Model full covariance Gaussian measurement errors.
- Establish causal relationships.
- Guarantee validity under model misspecification.

Numerical reliability does not independently establish
scientific validity.

RBIA should not be treated as validated software for
clinical diagnosis or other high-stakes decisions.

---

## Continue exploring RBIA

<div class="grid cards" markdown>

-   **Mathematical Foundations**

    ---

    Explore the formal mathematical framework underlying
    historical forward modelling and Bayesian inference.

    [Read the mathematical foundations](theory.md)

-   **Public API**

    ---

    Review function signatures, model parameters and
    numerical constraints.

    [Explore the Python API](api.md)

-   **Numerical Verification**

    ---

    Examine regression tests, numerical audits and
    computational verification.

    [Read the verification report](verification.md)

-   **Empirical Evaluation**

    ---

    Investigate predictive performance and documented
    scientific limitations.

    [Explore empirical evaluation](empirical.md)

</div>

---

**Reverse Bayesian Imprinting Analysis (RBIA)**

Mathematical modelling · Bayesian inference · Numerical reliability ·
Statistical uncertainty · Reproducible scientific computation
