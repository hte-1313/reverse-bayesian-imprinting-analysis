
from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)

import numpy as np
from numpy.typing import ArrayLike

from ._validation import FloatArray, real

_MAX_CACHE_SIZE = 4096


def _decimal_row(
    baseline: list[Decimal],
    effects: list[list[Decimal]],
    times: list[Decimal],
    rates: list[Decimal],
    strengths: list[Decimal],
    precision: int,
    cache: dict[tuple[int, Decimal], Decimal],
) -> tuple[list[Decimal], bool]:
    """Evaluate one candidate history using adaptive decimal precision."""
    with localcontext(Context(
        prec=precision, rounding=ROUND_HALF_EVEN, Emin=-999999, Emax=999999,
        traps=[InvalidOperation, DivisionByZero, Overflow],
    )):
        amplitudes = []

        for age, rate, strength in zip(times, rates, strengths, strict=True):
            if not strength:
                amplitudes.append(Decimal(0))
                continue

            decay = age * rate

            if decay >= 2300:
                amplitudes.append(Decimal(0))
                continue

            if not decay:
                amplitudes.append(strength * Decimal(1))
                continue

            # Reuse decay factors only at the same arithmetic precision.
            key = (precision, decay)
            factor = cache.get(key)

            if factor is None:
                factor = (-decay).exp()
                if len(cache) < _MAX_CACHE_SIZE:
                    cache[key] = factor

            amplitudes.append(strength * factor)

        result = []
        uncertain = False

        for base, signature in zip(baseline, zip(*effects, strict=True), strict=True):
            terms = [
                base,
                *(a * e for a, e in zip(amplitudes, signature, strict=True)),
            ]
            total = sum(terms, Decimal(0))
            scale = max(map(abs, terms))

            # Preserve the existing severe-cancellation detection rule.
            uncertain |= bool(scale and abs(total) <= scale * Decimal("1e-40"))
            result.append(total)

        return result, uncertain


def exponential_means(
    baseline: ArrayLike,
    signatures: ArrayLike,
    ages: ArrayLike,
    decay: ArrayLike,
    strengths: ArrayLike | None = None,
) -> FloatArray:
    """Construct expected feature values for candidate historical hypotheses.

    Model the observable consequences of historical events as additive
    statistical imprints whose magnitudes decay exponentially with age.

    For each history h and feature j, the expected value is calculated as:

        mean[h, j] = baseline[j] + sum(
            strengths[h, k]
            * signatures[k, j]
            * exp(-decay[k] * ages[h, k])
        )

    Parameters
    ----------
    baseline : array-like of shape (n_features,)
        Expected feature values in the absence of historical events.

    signatures : array-like of shape (n_events, n_features)
        Signed feature-level effects associated with each historical event.

    ages : array-like of shape (n_histories, n_events)
        Nonnegative elapsed times since each event for every candidate
        historical hypothesis.

    decay : scalar or array-like of shape (n_events,)
        Nonnegative exponential decay rates. A scalar applies the same
        decay rate to every event.

    strengths : array-like of shape (n_histories, n_events), optional
        Nonnegative event strength coefficients. Defaults to unit
        strength for every event. Zero strength represents an absent
        or inactive event.

    Returns
    -------
    numpy.ndarray of shape (n_histories, n_features)
        Expected feature values for each candidate historical hypothesis,
        represented using float64 precision.

    Raises
    ------
    ValueError
        If inputs contain unsupported numerical values, incompatible
        dimensions or negative ages, decay rates or strengths.

    FloatingPointError
        If a computed imprint mean exceeds the representable float64 range.

    Notes
    -----
    Historical event effects are assumed to be additive and independently
    decaying. Interactions between events are not explicitly modelled.

    Decimal arithmetic with adaptive precision is used to mitigate
    numerical cancellation and intermediate overflow. A bounded local
    cache reuses exponential factors at matching decimal precision.

    The function constructs expected observations conditional on supplied
    historical hypotheses. It does not independently estimate event ages,
    signatures, decay rates or strengths from observed data.
    """
    base = real(baseline, "baseline")
    effects = real(signatures, "signatures")
    times = real(ages, "ages")
    rates = real(decay, "decay")

    if base.ndim != 1 or base.size == 0:
        raise ValueError("baseline must be a nonempty feature vector")

    if effects.ndim != 2 or effects.shape[1] != base.size or not effects.shape[0]:
        raise ValueError("signatures must have shape (events, features)")

    events = effects.shape[0]

    if times.ndim != 2 or times.shape[1] != events or not times.shape[0]:
        raise ValueError("ages must have shape (histories, events)")

    if rates.ndim == 0:
        rates = np.full(events, rates)

    if rates.shape != (events,) or np.any(rates < 0) or np.any(times < 0):
        raise ValueError("ages and decay rates must be nonnegative")

    amplitudes = (
        np.ones_like(times) if strengths is None else real(strengths, "strengths")
    )

    if amplitudes.shape != times.shape or np.any(amplitudes < 0):
        raise ValueError("strengths must be nonnegative with the same shape as ages")

    def decimals(row: FloatArray) -> list[Decimal]:
        return [Decimal.from_float(float(v)) for v in row]

    base_decimal = decimals(base)
    effects_decimal = [decimals(row) for row in effects]
    rates_decimal = decimals(rates)

    # The cache is local to this call; no shared mutable state persists.
    cache: dict[tuple[int, Decimal], Decimal] = {}
    means = np.empty((len(times), len(base)))

    for i, (ages_row, strengths_row) in enumerate(zip(times, amplitudes, strict=True)):
        args = (
            base_decimal,
            effects_decimal,
            decimals(ages_row),
            rates_decimal,
            decimals(strengths_row),
        )

        values, uncertain = _decimal_row(*args, 80, cache)

        if uncertain:
            values, _ = _decimal_row(*args, 1100, cache)

        means[i] = [float(v) for v in values]

    if not np.isfinite(means).all():
        raise FloatingPointError("imprint mean exceeds float64 range")

    return means
