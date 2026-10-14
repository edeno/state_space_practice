# ruff: noqa: E402
"""Independent continuous K2 state average with split label boundaries.

Rotate the Gaussian prior onto the canonical-label contrast axis and separately
integrate each swap/ambiguity region. Tensor Hermite nodes can put spurious point
mass on those discontinuities; the split Gaussian-CDF quadrature avoids that.
"""

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np
from scipy.linalg import null_space
from scipy.special import (
    gammaln,
    logsumexp,
    ndtr,
    ndtri,
    roots_hermitenorm,
    roots_legendre,
)

from state_space_practice.multi_map_comparison import ComparisonVisits
from state_space_practice.multi_map_field_uncertainty import FieldDriftReference
from state_space_practice.multi_map_place_field import MultiMapPlaceFieldModel


def data(y, clock, metadata=None):
    y = np.asarray(y)
    return ComparisonVisits(
        (np.ones((len(y), 1)),),
        (y,),
        (np.ones(y.shape, bool),),
        0.2,
        np.array([clock], float),
        metadata or {},
    )


D = data([[0, 1], [1, 0]], 0)
Q = data([[1, 0], [0, 2]], 1, {"continues_training": True})
A = np.array([[0.9, 0.1], [0.2, 0.8]])
pi = np.array([0.7, 0.3])
reference = np.log([[0.5, 4], [4, 0.5]])
M = MultiMapPlaceFieldModel.from_parameters(
    reference[:, None, :], A, pi, 0.2, penalty=np.array([[2.0]])
)
R = FieldDriftReference.fit(D, M, precision=np.array([[2.0]]))


def emission(y, w, panels):
    y = np.asarray(y)[None, :, :, None]
    eta = w[:, None, :, :]
    t = y * (eta + np.log(0.2)) - 0.2 * np.exp(eta) - gammaln(y + 1)
    return t[:, :, panels, :].sum(2)


def fb(e, initial):
    f = np.empty_like(e)
    f[:, 0] = np.log(initial) + e[:, 0]
    for t in range(1, e.shape[1]):
        f[:, t] = e[:, t] + logsumexp(f[:, t - 1, :, None] + np.log(A)[None], axis=1)
    z = logsumexp(f[:, -1], axis=1)
    b = np.zeros_like(e)
    for t in range(e.shape[1] - 2, -1, -1):
        b[:, t] = logsumexp(
            np.log(A)[None] + e[:, t + 1, None, :] + b[:, t + 1, None, :], axis=2
        )
    g = np.exp(f + b - z[:, None, None])
    return z, np.exp(f[:, -1] - z[:, None]), g


answers = []
contrast = np.stack(
    [reference[:, 1] - reference[:, 0], reference[:, 0] - reference[:, 1]], 1
).ravel() / np.sqrt(2)
basis = np.column_stack(
    [contrast / np.linalg.norm(contrast), null_space(contrast[None])]
)
a = 0.04 / np.linalg.norm(contrast)
edges = [0, ndtr(-a), 0.5, ndtr(a), 1]
for n in (20, 28):
    z, p = roots_hermitenorm(n)
    rest = np.stack([v.ravel() for v in np.meshgrid(*([z] * 3), indexing="ij")], 1)
    rest_lw = sum(
        v.ravel()
        for v in np.meshgrid(
            *([np.log(p) - 0.5 * np.log(2 * np.pi)] * 3), indexing="ij"
        )
    )
    lg, lp = roots_legendre(n)
    x_parts = []
    lw_parts = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        first = ndtri(lo + (lg + 1) * (hi - lo) / 2)
        xx = np.c_[np.repeat(first, len(rest)), np.tile(rest, (n, 1))]
        x_parts.append(xx @ basis.T)
        lw_parts.append(
            np.repeat(np.log(lp * (hi - lo) / 2), len(rest)) + np.tile(rest_lw, n)
        )
    x = np.concatenate(x_parts)
    lw = np.concatenate(lw_parts)
    w = (x / np.sqrt(2)).reshape(-1, 2, 2)
    tl, term, _ = fb(emission(D.counts[0], w, [0, 1]), pi)
    al, _, g = fb(emission(Q.counts[0], w, [0]), term @ A)
    normal = 0.5 * np.sum((w - reference) ** 2, (1, 2))
    rev = 0.5 * np.sum((w[:, :, ::-1] - reference) ** 2, (1, 2))
    swap = rev < normal
    amb = np.abs(normal - rev) < 0.04
    g[swap] = g[swap, :, ::-1]
    weights = np.exp(tl + al + lw - logsumexp(tl + al + lw))
    answers.append((np.einsum("d,dtk->tk", weights, g), float(weights @ amb)))
p = R.predict(Q, (0,), (1,), draws=16384, seed=187, collect_state_probabilities=True)
print(
    "quadrature state means",
    answers,
    "importance states",
    p.conditioning_probabilities,
    "ambiguous",
    p.label_ambiguous_mass,
    "ESS",
    p.ess_conditioning,
)
assert np.max(abs(answers[0][0] - answers[1][0])) < 0.005
assert np.max(abs(p.conditioning_probabilities[0] - answers[1][0])) < 0.015
assert abs(p.label_ambiguous_mass - answers[1][1]) < 0.015
