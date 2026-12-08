# Public API

All public functions are imported directly from `rbia`. Arrays use row-major conceptual shapes and float64 arithmetic. Input arrays must contain real numeric values, not strings, objects, Boolean values or complex numbers. Accepted containers are NumPy arrays (including memmaps), numeric lists or tuples, ranges and numeric scalars. Generic array providers such as pandas DataFrames and Series must be converted explicitly after validating their column types and precision; conversion can lose information outside RBIA. Values need not be normalised or standardised, but means, measurements and noise must use consistent feature units. Numeric lists and tuples are checked before NumPy coercion. Existing integer arrays and extended-precision floats that cannot be represented exactly as float64 are rejected. Loss that occurred before the input reached RBIA cannot be detected. Direct and nested NumPy masked arrays are rejected to avoid silently discarding their masks; explicitly convert observations to a floating array and fill masked entries with NaN first.

| Symbol | Meaning |
| --- | --- |
| K | Candidate histories |
| D | Observed features |
| E | Potential events |
| N | Independent entities |

## `exponential_means(baseline, signatures, ages, decay, strengths=None)`

Returns a `(K, D)` matrix of candidate expected observations.

- `baseline`: `(D,)` finite numeric vector.
- `signatures`: `(E, D)` finite, signed effects.
- `ages`: `(K, E)` finite, nonnegative ages.
- `decay`: scalar or `(E,)` nonnegative decay rates.
- `strengths`: `(K, E)` finite, nonnegative strengths. Defaults to ones. Use zero to represent an absent event.

All axes must be nonempty. The forward calculation uses 80-digit Decimal arithmetic and repeats severely cancelling rows at 1100 digits. It then rounds the means to float64. Extremely small final contributions may round to zero. A final value outside float64 range raises `FloatingPointError`; intermediate products can exceed that range if the final sum is representable. This is not a proof of correct rounding for every transcendental expression. Large candidate grids can be slow to construct.

## `ImprintModel(means, noise, prior=None, names=None)`

- `means`: nonempty `(K, D)` finite means matrix.
- `noise`: positive finite scalar or `(D,)` measurement standard deviations, not variances.
- `prior`: `(K,)` finite nonnegative weights; at least one positive. Normalised internally in log space. `None` uses equal probabilities.
- `names`: K unique, nonblank strings. Defaults to stringified zero-based indices. Supply an ordered sequence or one-dimensional string array; sets, mappings, masked arrays and one-shot iterators are rejected.

The constructor owns copies of its numerical parameters. The `means`, `noise`, `prior` and `log_prior` properties return independent arrays, and `names` returns an immutable tuple. Extremely small positive weights may round to zero in the displayed `prior` property; inference retains their finite log weights, accessible via `log_prior` (natural logarithms of normalised probabilities). Zero prior weight is represented by negative infinity. All probabilities are approximate float64 representations.

### `predict_proba(data, *, batch_size=4096)`

Returns `(N, K)` probabilities for `(N, D)` observations, with the same column order as the original candidate histories. Use `np.nan` for missing values. Empty arrays of shape `(0, D)` are accepted. The `batch_size` must be a positive integer. The full output is allocated; large callers should prefer the iterator.

### `iter_predict_proba(data, *, batch_size=4096)`

Returns an iterator of `(B, K)` arrays (the final batch may be smaller). Input shape and batch size are validated immediately; feature values are validated as the iterator is consumed. An invalid later batch can raise after earlier batches have been returned. Do not mutate input arrays during iteration. A memory-mapped numeric array supports out-of-core reads. The iterator does not accept arbitrary generators of rows; for streamed data call `predict_proba` separately on each chunk.

## `equivalent_histories(model, observed=None)`

Returns a tuple of name-tuples for groups of at least two histories with exactly equal means over the selected features. `observed` is a Boolean NumPy array or flat list or tuple of Booleans of shape `(D,)`; nested masked values and other implicit mask conversions are rejected; the default selects every feature. Zero-prior histories are included because this tests likelihood equivalence rather than posterior support. A mask containing no true values groups all candidates when K > 1. This is exact floating-point equality, not a test of near-identifiability.

## `prior_sensitivity(model, data, alternative_prior, *, batch_size=4096)`

Returns `(N,)` total variation distances between posteriors calculated using the original prior and a supplied alternative prior. Values lie in [0, 1]. This is sensitivity to one specified alternative, not a comprehensive robustness guarantee. Computation is batched, with one scalar output per row.

## `simulate(model, n, *, seed=None, missing_rate=0.0)`

Returns `(data, labels)` with shapes `(n, D)` and `(n,)`. Labels are zero-based candidate indices sampled from the model prior. Gaussian noise is independent across rows and features. Each value is independently set to NaN with probability `missing_rate`. The size and optional seed must be nonnegative integers. Rate must lie in [0, 1]. Sampling uses the float64 prior, so probabilities below the representable or RNG resolution limits will effectively never be sampled. Reproducibility is expected within compatible NumPy versions and the same input parameters, not guaranteed across all versions.


## `posterior_entropy(probabilities)`

Calculates the Shannon entropy of each historical posterior
probability distribution using natural logarithms.

$$
S(p)=-\sum_{h=1}^{K}p_h\log(p_h)
$$

Zero probabilities contribute zero to the entropy.

For an exactly normalised probability distribution over K
candidate histories,

$$
0\leq S(p)\leq\log(K).
$$

The lower bound corresponds to a probability distribution
concentrated entirely on one history.

The upper bound corresponds to a uniform distribution
over all candidate histories.

### Parameters

- `probabilities`: numerical array of shape `(N, K)`.
- Each probability must lie between zero and one.
- Each row must sum to one within an absolute tolerance
  of 1e-12.
- At least one candidate history is required.
- Empty observation arrays are permitted.

### Returns

A float64 array of shape `(N,)` containing one entropy
value per observation, measured in nats.

### Example

```python
from rbia import posterior_entropy

posterior = model.predict_proba(observations)
entropy = posterior_entropy(posterior)

print(entropy)
```

### Interpretation and Limitations

Lower entropy indicates greater concentration of posterior
probability among the supplied candidate histories.

Higher entropy indicates greater uncertainty within the
specified historical hypothesis space.

Entropy does not independently establish statistical
calibration, empirical validity or historical correctness.

A low-entropy posterior may still be incorrect when the
forward model is misspecified or the actual history is
absent from the candidate hypothesis space.

The function does not modify or renormalise its input.
Full-precision posterior probabilities should be supplied.

Computational complexity is O(NK). Large posterior
matrices can be analysed in batches.


## Errors and limitations

Shape and invalid-value failures ordinarily raise `ValueError`; nonrepresentable numerical results may raise `FloatingPointError` or an underlying conversion error. Ordinary likelihoods use vectorised float64 arithmetic. Large or nonfinite squared distances trigger exact rational evaluation of likelihood contrasts before log-space normalisation. The final probabilities still have float64 resolution. Extreme rows can be much slower than ordinary rows, particularly with many features. Rescale where physically appropriate and verify sensitive conclusions independently. Use known noise and independently established signatures; do not interpret probabilities as unconditional probabilities of real history or use unvalidated outputs for high-stakes decisions.
