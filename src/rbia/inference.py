
from collections.abc import Iterator, Sequence
from fractions import Fraction

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._validation import FloatArray, integer, log_prior, numeric, real


class ImprintModel:
    """Bayesian inference over a finite set of historical hypotheses.

    Estimate posterior probabilities for candidate historical events
    using their expected statistical imprints, feature-level measurement
    uncertainty and prior probabilities.

    The model assumes conditionally independent Gaussian observations
    with shared feature-specific standard deviations across histories.

    Parameters
    ----------
    means : array-like of shape (n_histories, n_features)
        Expected feature values conditional on each candidate history.

    noise : scalar or array-like of shape (n_features,)
        Positive Gaussian measurement standard deviations.
        A scalar applies the same standard deviation to every feature.

    prior : array-like of shape (n_histories,), optional
        Nonnegative prior weights assigned to candidate histories.
        Defaults to a uniform prior distribution.

    names : sequence of str, optional
        Distinct labels identifying candidate histories.
        Defaults to sequential numerical identifiers.

    Notes
    -----
    Missing observations represented by NaN are marginalised under
    the specified observation model.

    Posterior probabilities are conditional on the supplied candidate
    histories and modelling assumptions. The model does not discover
    unknown historical events or estimate their parameters automatically.

    Correlated features may produce overconfident posterior probabilities
    because the likelihood assumes conditional independence.
    """

    def __init__(
        self,
        means: ArrayLike,
        noise: ArrayLike,
        prior: ArrayLike | None = None,
        names: Sequence[str] | None = None,
    ) -> None:

        # Validate the expected feature matrix and establish
        # the dimensions of the historical hypothesis space.
        means = real(means, "means")
        if means.ndim != 2 or not all(means.shape):
            raise ValueError("means must have shape (histories, features)")

        histories, features = means.shape
        noise = real(noise, "noise")

        # Broadcast a shared measurement standard deviation
        # across all observed features when necessary.
        if noise.ndim == 0:
            noise = np.full(features, noise)

        if noise.shape != (features,) or np.any(noise <= 0):
            raise ValueError("noise must contain positive feature standard deviations")

        # Ensure historical hypotheses have valid, ordered
        # and uniquely identifiable labels.
        if names is not None and (
            isinstance(names, (str, bytes))
            or np.ma.isMaskedArray(names)
            or not isinstance(names, (Sequence, np.ndarray))
        ):
            raise ValueError("names must be a sequence of distinct strings")

        try:
            labels = tuple(str(i) for i in range(histories)) if names is None else tuple(names)
        except TypeError as error:
            raise ValueError("names must be a sequence of distinct strings") from error

        if (
            len(labels) != histories
            or any(not isinstance(label, str) or not label.strip() for label in labels)
            or len(set(labels)) != histories
        ):
            raise ValueError("names must be distinct nonempty strings, one per history")

        # Protect internal model parameters from external mutation.
        self._means = means.copy()
        self._noise = noise.copy()

        # Store prior probabilities in logarithmic space to preserve
        # numerical stability for extremely small prior weights.
        self._log_prior = log_prior(prior, histories)
        self._names = labels

        # Cache nonzero-prior history indices for reuse in every batch.
        self._supported = np.flatnonzero(np.isfinite(self._log_prior))
        supported = self._supported

        # Features with identical expected values across all supported
        # histories cannot distinguish between those histories.
        # Excluding them avoids redundant likelihood calculations.
        self._informative = np.any(
            self._means[supported] != self._means[supported[0]], axis=0
        )

    @property
    def means(self) -> FloatArray:
        """Return a copy of the expected historical feature matrix."""
        return self._means.copy()

    @property
    def noise(self) -> FloatArray:
        """Return a copy of the feature measurement standard deviations."""
        return self._noise.copy()

    @property
    def prior(self) -> FloatArray:
        """Return the prior probability distribution in linear space."""

        # Extremely small probabilities may legitimately underflow
        # when converted from logarithmic to linear space.
        with np.errstate(under="ignore"):
            return np.exp(self._log_prior)

    @property
    def log_prior(self) -> FloatArray:
        """Return a copy of the logarithmic prior probabilities."""
        return self._log_prior.copy()

    @property
    def names(self) -> tuple[str, ...]:
        """Return the ordered labels of candidate historical hypotheses."""
        return self._names

    def _data(self, data: ArrayLike) -> NDArray:
        """Validate the observation matrix and its feature dimensions."""

        array = numeric(data, "data")

        if array.ndim != 2 or array.shape[1] != self._means.shape[1]:
            raise ValueError("data must have shape (observations, features)")

        return array

    def _exact_contrasts(
        self,
        row: FloatArray,
        supported: NDArray,
        cache: dict[int, tuple[tuple[Fraction, Fraction], ...]],
    ) -> list[float]:
        """Evaluate centred Gaussian log-likelihood contrasts exactly.

        Use the first supported history as a reference. For each observed
        feature, the relative log-likelihood of history i is

            (mean_i - mean_ref) * (x - (mean_i + mean_ref) / 2) / sigma**2.

        Cache exact coefficients within the current inference batch.
        This avoids repeatedly converting fixed model parameters and
        squaring potentially enormous standardised residuals.
        """
        observed = np.flatnonzero(~np.isnan(row) & self._informative)
        contrasts = [Fraction(0) for _ in supported]

        for j in observed:
            feature = int(j)
            coefficients = cache.get(feature)

            if coefficients is None:
                sigma = Fraction(float(self._noise[j]))
                variance = sigma * sigma
                reference = Fraction(float(self._means[supported[0], j]))
                pairs = []

                for i in supported[1:]:
                    mean = Fraction(float(self._means[i, j]))
                    slope = (mean - reference) / variance
                    midpoint = (mean + reference) / 2
                    pairs.append((slope, midpoint))

                coefficients = tuple(pairs)
                cache[feature] = coefficients

            value = Fraction(float(row[j]))

            for k, (slope, midpoint) in enumerate(coefficients, start=1):
                if slope:
                    contrasts[k] += slope * (value - midpoint)

        # Centre before converting to float64. Keep the original
        # contrast floor and subsequent log-space prior normalisation.
        best = max(contrasts)

        return [float(max(-2300, contrast - best)) for contrast in contrasts]

    def _posterior(self, data: NDArray) -> FloatArray:
        """Calculate Bayesian posterior probabilities for one observation batch.

        Posterior weights are proportional to the product of the
        Gaussian likelihood and the prior probability of each history.

        Calculations are performed primarily in logarithmic space
        to minimise numerical overflow and underflow. Reusable working
        arrays reduce temporary memory allocations.
        """

        x = real(data, "data", missing=True)

        # Marginalise unavailable measurements by excluding NaN values
        # from the likelihood under the independent Gaussian model.
        observed = ~np.isnan(x) & self._informative

        supported = self._supported
        scores = np.full((len(x), len(self._names)), -np.inf)

        # A single supported hypothesis necessarily receives
        # posterior probability one within the specified model.
        if len(supported) == 1:
            scores.fill(0.0)
            scores[:, supported[0]] = 1.0
            return scores

        # Without informative measurements, every supported history
        # has the same likelihood. Normalise the prior once per batch.
        if not np.any(observed):
            weights = self._log_prior - np.max(self._log_prior)

            with np.errstate(under="ignore"):
                np.exp(weights, out=weights)
                weights /= weights.sum()

            scores[:] = weights
            return scores

        # Evaluate Gaussian log-likelihoods using vectorised arithmetic.
        # Shared normalisation constants are omitted because they cancel
        # when posterior probabilities are normalised across histories.
        # Allocate one residual buffer per batch. Entries excluded by
        # the observation mask remain zero for every candidate history.
        residual = np.zeros_like(x)
        difficult = np.zeros(len(x), dtype=bool)

        # Detect difficult rows during likelihood evaluation rather than
        # allocating temporary copies of the supported-history scores.
        with np.errstate(all="ignore"):
            for index in supported:
                np.subtract(
                    x, self._means[index], out=residual, where=observed
                )

                np.divide(residual, self._noise, out=residual)
                np.square(residual, out=residual)

                likelihood = -0.5 * np.sum(residual, axis=1)
                scores[:, index] = likelihood

                difficult |= (likelihood < -2048) | ~np.isfinite(likelihood)

        # Recalculate extreme or nonfinite likelihoods using the exact
        # rational arithmetic fallback before posterior normalisation.
        # Cache exact coefficients only for features encountered by
        # fallback rows. The cache is local to this batch and is discarded
        # afterwards, avoiding persistent state or cross-thread mutation.
        exact_cache: dict[int, tuple[tuple[Fraction, Fraction], ...]] = {}

        for row in np.flatnonzero(difficult):
            scores[row, supported] = self._exact_contrasts(
                x[row], supported, exact_cache
            )

        # Apply Bayes' theorem using stable log-space normalisation.
        # Subtracting row maxima preserves relative probabilities
        # while preventing overflow during exponentiation.
        with np.errstate(
            under="ignore", over="raise", invalid="raise", divide="raise"
        ):
            scores -= np.max(scores, axis=1, keepdims=True)

            # Combine the relative log-likelihood and log-prior.
            scores += self._log_prior

            scores -= np.max(scores, axis=1, keepdims=True)

            # Convert posterior log-weights into probabilities and
            # normalise each observation across candidate histories.
            # Reuse the score matrix for posterior probabilities.
            np.exp(scores, out=scores)
            scores /= scores.sum(axis=1, keepdims=True)

        return scores

    def iter_predict_proba(
        self, data: ArrayLike, *, batch_size: int = 4096
    ) -> Iterator[FloatArray]:
        """Generate posterior probability matrices in successive batches.

        Parameters
        ----------
        data : array-like of shape (n_observations, n_features)
            Observed feature measurements. Missing values may be
            represented by NaN.

        batch_size : int, default=4096
            Maximum number of observations processed per batch.

        Returns
        -------
        Iterator of numpy.ndarray
            Successive posterior probability matrices with one column
            per candidate historical hypothesis.

        Notes
        -----
        Batch iteration limits intermediate memory usage and avoids
        allocating the complete posterior output matrix at once.
        Input data validation or conversion may still require memory.
        """

        array = self._data(data)
        size = integer(batch_size, "batch_size", 1)

        # Evaluate successive observation slices lazily rather than
        # materialising every posterior probability simultaneously.
        return (
            self._posterior(array[i : i + size])
            for i in range(0, len(array), size)
        )

    def predict_proba(
        self, data: ArrayLike, *, batch_size: int = 4096
    ) -> FloatArray:
        """Calculate posterior probabilities for all observations.

        Parameters
        ----------
        data : array-like of shape (n_observations, n_features)
            Observed feature measurements used for historical inference.

        batch_size : int, default=4096
            Maximum number of observations evaluated per batch.

        Returns
        -------
        numpy.ndarray of shape (n_observations, n_histories)
            Posterior probabilities for each candidate history.
            Each nonempty observation row sums to one within
            floating-point precision.

        Notes
        -----
        When all features are missing, posterior probabilities reduce
        to the prior distribution.

        The complete output matrix is allocated in memory. Use
        iter_predict_proba for applications requiring streamed results.
        """

        array = self._data(data)
        size = integer(batch_size, "batch_size", 1)

        # Preallocate the complete posterior matrix to avoid
        # repeated allocation and concatenation of batch outputs.
        result = np.empty((len(array), len(self._names)))

        # Process observations in bounded batches to control
        # intermediate memory consumption during inference.
        for start in range(0, len(array), size):
            result[start : start + size] = self._posterior(
                array[start : start + size]
            )

        return result
