"""Conjugate local-field prediction and an explicit discount-rate comparator.

Each registered physical/behavioral context has one rate per neuron. A rate draw
is shared over the whole sequence. This is a local constant-basis alternative,
not a Gaussian-prior approximation or a population map-state decoder. The discount
variant defines a Gamma predictive filter on declared visit clocks; it is not
silently substituted for the Brownian log-field reference.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import gammaln
from scipy.stats import gamma, nbinom

from state_space_practice.multi_map_comparison import (
    ComparisonVisits,
    ConditionalPrediction,
    panel_masks,
)

Context = tuple[int, ...]
FloatArray = NDArray[np.float64]


def sufficient_statistics(
    data: ComparisonVisits,
    contexts: tuple[NDArray[np.int64], ...],
    masks: tuple[NDArray[np.bool_], ...] | None = None,
) -> list[dict[Context, tuple[FloatArray, FloatArray, FloatArray]]]:
    """Exact Poisson statistics; observed zero counts still contribute seconds."""
    observed = data.masks if masks is None else masks
    if len(contexts) != len(data.design) or len(observed) != len(data.design):
        raise ValueError("One context and observation mask per real visit required")
    result = []
    for labels, counts, mask in zip(contexts, data.counts, observed, strict=True):
        if (
            len(labels) != len(counts)
            or mask.shape != counts.shape
            or mask.dtype != np.bool_
        ):
            raise ValueError("Context/count/mask axes must match")
        if np.any(np.any(labels < 0, axis=1) & np.asarray(mask.any(1))):
            raise ValueError("Unknown behavior contexts require masked neural entries")
        unique, inverse = np.unique(labels, axis=0, return_inverse=True)
        y = np.where(mask, counts, 0)
        sums = np.zeros((len(unique), data.n_neurons))
        seconds = np.zeros_like(sums)
        constants = np.zeros_like(sums)
        np.add.at(sums, inverse, y)
        np.add.at(seconds, inverse, data.dt * mask)
        np.add.at(
            constants, inverse, np.where(mask, y * np.log(data.dt) - gammaln(y + 1), 0)
        )
        result.append(
            {
                tuple(int(x) for x in key): (sums[i], seconds[i], constants[i])
                for i, key in enumerate(unique)
                if np.all(key >= 0)
            }
        )
    return result


@dataclass(frozen=True)
class GammaFieldReference:
    """Proper Gamma rates on measured local contexts, with exact count prediction."""

    n_neurons: int
    shape: float
    rate: float
    parameters: dict[Context, tuple[FloatArray, FloatArray]]
    clock: float
    discount_rate: float = 0.0
    observed_seconds: dict[Context, FloatArray] = field(default_factory=dict)

    @classmethod
    def fit(
        cls,
        data: ComparisonVisits,
        contexts: tuple[NDArray[np.int64], ...],
        *,
        shape: float = 0.5,
        rate: float = 0.1,
        discount_rate: float = 0,
    ) -> GammaFieldReference:
        if (
            not np.isfinite([shape, rate, discount_rate]).all()
            or min(shape, rate) <= 0
            or discount_rate < 0
        ):
            raise ValueError(
                "Proper Gamma prior and finite nonnegative discount rate required"
            )
        if np.any(np.diff(data.clocks) < 0):
            raise ValueError("Chronological visit clocks required")
        model = cls(
            data.n_neurons, shape, rate, {}, float(data.clocks[0]), discount_rate
        )
        return model.adapt(data, contexts)

    def at(
        self, key: Context, clock: float | None = None
    ) -> tuple[FloatArray, FloatArray]:
        a, b = self.parameters.get(
            key,
            (np.full(self.n_neurons, self.shape), np.full(self.n_neurons, self.rate)),
        )
        if clock is None:
            return a.copy(), b.copy()
        if clock < self.clock:
            raise ValueError("Cannot forecast before the saved posterior clock")
        if key not in self.parameters:
            return a.copy(), b.copy()
        rho = np.exp(-self.discount_rate * (clock - self.clock))
        if rho == 0:
            raise ValueError(
                "Discount horizon underflow: predictive model is numerically unresolved"
            )
        return rho * a, rho * b

    def adapt(
        self, data: ComparisonVisits, contexts: tuple[NDArray[np.int64], ...]
    ) -> GammaFieldReference:
        if data.n_neurons != self.n_neurons or data.clocks[0] < self.clock:
            raise ValueError(
                "Adaptation must follow the saved registered-cell posterior"
            )
        stats = sufficient_statistics(data, contexts)
        parameters = {
            key: (a.copy(), b.copy()) for key, (a, b) in self.parameters.items()
        }
        clock = self.clock
        exposure = {key: value.copy() for key, value in self.observed_seconds.items()}
        for when, visit in zip(data.clocks, stats, strict=True):
            rho = np.exp(-self.discount_rate * (float(when) - clock))
            if rho == 0:
                raise ValueError("Discount horizon underflow")
            parameters = {key: (rho * a, rho * b) for key, (a, b) in parameters.items()}
            for key, (counts, seconds, _) in visit.items():
                a, b = parameters.get(
                    key,
                    (
                        np.full(self.n_neurons, self.shape),
                        np.full(self.n_neurons, self.rate),
                    ),
                )
                parameters[key] = (a + counts, b + seconds)
                exposure[key] = exposure.get(key, np.zeros(self.n_neurons)) + seconds
            clock = float(when)
        for a, b in parameters.values():
            a.setflags(write=False)
            b.setflags(write=False)
        for value in exposure.values():
            value.setflags(write=False)
        return GammaFieldReference(
            self.n_neurons,
            self.shape,
            self.rate,
            parameters,
            clock,
            self.discount_rate,
            exposure,
        )

    def predict(
        self,
        data: ComparisonVisits,
        conditioning: tuple[int, ...],
        target: tuple[int, ...],
        *,
        contexts: tuple[NDArray[np.int64], ...],
        target_masks: tuple[NDArray[np.bool_], ...] | None = None,
    ) -> ConditionalPrediction:
        a_masks, union = panel_masks(
            data, conditioning, target, target_masks=target_masks
        )
        target_observed = tuple(mu & ~ma for ma, mu in zip(a_masks, union, strict=True))
        if data.clocks[0] < self.clock or data.n_neurons != self.n_neurons:
            raise ValueError("Prediction must follow the registered training posterior")
        stats = sufficient_statistics(data, contexts, target_observed)
        parameters = {
            key: (a.copy(), b.copy()) for key, (a, b) in self.parameters.items()
        }
        clock = self.clock
        score = 0.0
        for when, visit in zip(data.clocks, stats, strict=True):
            rho = np.exp(-self.discount_rate * (float(when) - clock))
            if rho == 0:
                raise ValueError("Discount horizon underflow")
            parameters = {key: (rho * a, rho * b) for key, (a, b) in parameters.items()}
            for key, (counts, seconds, constant) in visit.items():
                aa, bb = parameters.get(
                    key,
                    (
                        np.full(self.n_neurons, self.shape),
                        np.full(self.n_neurons, self.rate),
                    ),
                )
                terms = (
                    gammaln(aa + counts)
                    - gammaln(aa)
                    + aa * np.log(bb)
                    - (aa + counts) * np.log(bb + seconds)
                    + constant
                )
                score += float(terms[list(target)].sum())
                parameters[key] = (aa + counts, bb + seconds)
            clock = float(when)
        entries = sum(int(m.sum()) for m in target_observed)
        spikes = sum(
            int(np.where(m, y, 0).sum())
            for m, y in zip(target_observed, data.counts, strict=True)
        )
        return ConditionalPrediction(score, entries, spikes, ())

    def predictive_distribution(
        self, key: Context, exposure: float, *, clock: float | None = None
    ) -> dict[str, Any]:
        if not np.isfinite(exposure) or exposure <= 0:
            raise ValueError("Positive natural exposure required for a count forecast")
        a, b = self.at(key, clock)
        p = b / (b + exposure)
        return dict(
            shape=a,
            rate=b,
            field_mean=a / b,
            field_lower=gamma.ppf(0.025, a, scale=1 / b),
            field_upper=gamma.ppf(0.975, a, scale=1 / b),
            count_mean=exposure * a / b,
            count_lower=nbinom.ppf(0.025, a, p),
            count_upper=nbinom.ppf(0.975, a, p),
            directly_supported=self.observed_seconds.get(key, np.zeros(self.n_neurons))
            > 0,
        )
