# ruff: noqa: E402
"""Independent full-trajectory OU density and irregular-clock moment checks."""

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np
from scipy.special import gammaln, logsumexp, roots_hermitenorm

from state_space_practice.multi_map_comparison import ComparisonVisits
from state_space_practice.multi_map_field_uncertainty import (
    FieldDriftReference,
    propagate_deviations,
)
from state_space_practice.multi_map_place_field import MultiMapPlaceFieldModel


def data(ys, clocks):
    ys = tuple(np.asarray(y)[:, None] for y in ys)
    return ComparisonVisits(
        tuple(np.ones((len(y), 1)) for y in ys),
        ys,
        tuple(np.ones(y.shape, bool) for y in ys),
        0.2,
        np.array(clocks, float),
    )


D = data([[0, 1], [1, 1]], [0, 2])
Q = data([[0, 1], [2]], [3, 5])
M = MultiMapPlaceFieldModel.from_parameters(
    np.zeros((1, 1, 1)), [[1]], [1], 0.2, penalty=np.array([[2.0]])
)
q = 0.15
decay = 0.7
R = FieldDriftReference.fit(
    D,
    M,
    precision=np.array([[2.0]]),
    modes=np.ones((1, 1, 1, 1)),
    q=q,
    mean_reversion=decay,
)
exact = []
for n in (24, 32):
    z, p = roots_hermitenorm(n)
    x = np.stack([v.ravel() for v in np.meshgrid(*([z] * 4), indexing="ij")], 1)
    lw = sum(
        v.ravel()
        for v in np.meshgrid(
            *([np.log(p) - 0.5 * np.log(2 * np.pi)] * 4), indexing="ij"
        )
    )
    s = x[:, 0] / np.sqrt(2)
    deviation = np.zeros(len(x))
    tl = np.zeros(len(x))
    ql = np.zeros(len(x))
    for index, (dt, y) in enumerate(
        zip((0, 2, 1, 2), (*D.counts, *Q.counts), strict=True)
    ):
        if index:
            deviation = np.exp(-decay * dt) * deviation + x[:, index] * np.sqrt(
                q * (-np.expm1(-2 * decay * dt)) / (2 * decay)
            )
        eta = s + deviation
        ll = (
            y[:, 0][None] * (eta[:, None] + np.log(0.2))
            - 0.2 * np.exp(eta[:, None])
            - gammaln(y[:, 0][None] + 1)
        ).sum(1)
        if index < 2:
            tl += ll
        else:
            ql += ll
    exact.append(float(logsumexp(tl + ql + lw) - logsumexp(tl + lw)))
p = R.predict(Q, (), (0,), draws=8192, seed=187)
print(
    "OU whole trajectory quadrature",
    exact,
    "importance",
    p.log_likelihood,
    "SE",
    p.monte_carlo_se,
    "ESS",
    p.ess_conditioning,
    p.ess_joint,
)
assert abs(exact[0] - exact[1]) < 0.001
assert abs(p.log_likelihood - exact[1]) < max(0.01, 4 * p.monte_carlo_se)
# Independent Gaussian mean/covariance under irregular increments.
dts = np.array([0.1, 2, 10])
f = np.exp(-decay * dts)
v = q * (-np.expm1(-2 * decay * dts)) / (2 * decay)
L = np.zeros((3, 3))
for i in range(3):
    for k in range(i + 1):
        L[i, k] = np.sqrt(v[k]) * np.prod(f[k + 1 : i + 1])
rng = np.random.default_rng(991)
innov = rng.normal(size=(50000, 3, 1))
samples = np.asarray(
    jax.vmap(lambda e: propagate_deviations(e, dts, q, decay, np.array([0.3])))(innov)
)[:, :, 0]
assert np.max(abs(samples.mean(0) - 0.3 * np.cumprod(f))) < 0.004
assert np.max(abs(np.cov(samples, rowvar=False) - L @ L.T)) < 0.002
print(
    "OU irregular-clock empirical mean/covariance agree",
    samples.mean(0),
    np.diag(np.cov(samples, rowvar=False)),
)
