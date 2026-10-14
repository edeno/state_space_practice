# ruff: noqa: E402
import jax

jax.config.update("jax_enable_x64", True)
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import gammaln, logsumexp, roots_hermitenorm

from state_space_practice.multi_map_comparison import ComparisonVisits, panel_masks
from state_space_practice.multi_map_field_uncertainty import (
    FieldDriftReference,
    gaussian_importance_integral,
    sequence_log_probability,
)
from state_space_practice.multi_map_place_field import MultiMapPlaceFieldModel


def data(ys, clocks, metadata=None, *, dt=0.2):
    ys = tuple(np.asarray(y) for y in ys)
    return ComparisonVisits(
        tuple(np.ones((len(y), 1)) for y in ys),
        ys,
        tuple(np.ones(y.shape, bool) for y in ys),
        dt,
        np.asarray(clocks, float),
        metadata or {},
    )


def nodes(d, n):
    z, p = roots_hermitenorm(n)
    grid = np.meshgrid(*([z] * d), indexing="ij")
    values = np.stack([a.ravel() for a in grid], 1)
    logs = np.meshgrid(*([np.log(p) - 0.5 * np.log(2 * np.pi)] * d), indexing="ij")
    return values, sum(a.ravel() for a in logs)


def ell(y, w):
    eta = w[:, None, :]
    return (
        np.asarray(y)[None] * (eta + np.log(0.2))
        - 0.2 * np.exp(eta)
        - gammaln(np.asarray(y)[None] + 1)
    ).sum((1, 2))


# Support-compatible weak training example from the initial review. The historical
# Gaussian-training estimates were -0.6617060555650163 and -27.77526885613402.
D = data([np.zeros((10, 2)), np.zeros((10, 2))], [0, 1], dt=0.1)
M = MultiMapPlaceFieldModel.from_parameters(
    np.zeros((2, 1, 1)), np.ones((1, 1)), np.ones(1), 0.1, penalty=np.array([[0.5]])
)
R = FieldDriftReference.fit(D, M, precision=np.array([[0.5]]))


def weak_training_exact(count):
    train_mode = brentq(lambda w: -2 * np.exp(w) - 0.5 * w, -40, 10)
    joint_mode = brentq(lambda w: 20 * count - 4 * np.exp(w) - 0.5 * w, -40, 10)

    def train_log(w):
        return -2 * np.exp(w) - 0.25 * w * w

    def joint_log(w):
        return (
            20 * count * (w + np.log(0.1))
            - 4 * np.exp(w)
            - 20 * gammaln(count + 1)
            - 0.25 * w * w
        )

    train_integral = quad(
        lambda w: np.exp(train_log(w) - train_log(train_mode)),
        -40,
        10,
        epsabs=1e-12,
        epsrel=1e-12,
    )[0]
    joint_integral = quad(
        lambda w: np.exp(joint_log(w) - joint_log(joint_mode)),
        -40,
        10,
        epsabs=1e-12,
        epsrel=1e-12,
    )[0]
    return (
        joint_log(joint_mode)
        + np.log(joint_integral)
        - train_log(train_mode)
        - np.log(train_integral)
    )


for count in (0, 1):
    Q = data([np.c_[np.zeros(20), np.full(20, count)]], [2], dt=0.1)
    exact = weak_training_exact(count)
    # Reconstruct the original incorrect target with current numerical routines:
    # query likelihood alone, treating the training Laplace Gaussian as its prior.
    a_masks, ab_masks = panel_masks(Q, (0,), (1,))

    def old_gaussian_integral(masks, seed, query=Q):
        return gaussian_importance_integral(
            lambda x: sequence_log_probability(
                query,
                R.query_weights(query, x),
                R.model.transition_matrix_,
                R.model.init_map_prob_,
                masks,
            ),
            len(R.posterior_mean),
            draws=4096,
            seed=seed,
        )

    old_a = old_gaussian_integral(a_masks, 911)
    old_ab = old_gaussian_integral(ab_masks, 912)
    old_value = old_ab.log_normalizer - old_a.log_normalizer
    old_expected = (-0.6617060555650163, -27.77526885613402)[count]
    assert abs(old_value - old_expected) < 1e-6
    print("historical incorrect Gaussian-training prediction", count, old_value)
    pred = R.predict(Q, (0,), (1,), draws=8192, seed=911)
    print(
        "supported weak-training prior quadrature",
        count,
        "exact",
        exact,
        "importance",
        pred.log_likelihood,
        "se",
        pred.monte_carlo_se,
        "ess",
        pred.ess_conditioning,
        pred.ess_joint,
        "resolved",
        pred.resolved,
    )
    assert abs(pred.log_likelihood - exact) < max(0.02, 4 * pred.monte_carlo_se)


D = data([[[0, 1], [1, 0], [0, 0]]], [0])
Q = data([[[0, 1], [1, 0]], [[2, 1]]], [1, 3])
M = MultiMapPlaceFieldModel.from_parameters(
    np.zeros((2, 1, 1)), np.ones((1, 1)), np.ones(1), 0.2, penalty=np.array([[2.0]])
)
R = FieldDriftReference.fit(
    D, M, precision=np.array([[2.0]]), modes=np.ones((2, 1, 1, 1)), q=0.15
)
exact = []
for n in [24, 32]:
    x, lw = nodes(4, n)
    static = x[:, :2] / np.sqrt(2)
    a = ell(D.counts[0], static)
    ab = a.copy()
    deviation = np.cumsum(x[:, 2:] * np.sqrt([0.15, 0.3]), axis=1)
    for v, y in enumerate(Q.counts):
        w = static + deviation[:, v, None]
        a += ell(y[:, :1], w[:, :1])
        ab += ell(y, w)
    val = logsumexp(ab + lw) - logsumexp(a + lw)
    exact.append(float(val))
pred = R.predict(Q, (0,), (1,), draws=8192, seed=177)
print(
    "Q>0 independent prior quadrature",
    exact,
    "importance",
    pred.log_likelihood,
    "se",
    pred.monte_carlo_se,
    "ess",
    pred.ess_conditioning,
    pred.ess_joint,
    "resolved",
    pred.resolved,
)
assert abs(exact[1] - exact[0]) < 0.001
assert abs(pred.log_likelihood - exact[1]) < max(0.01, 4 * pred.monte_carlo_se)

# Independent vectorized HMM marginal and training terminal state under every prior draw.
D = data([[[0, 1], [1, 0]]], [0])
Q = data([[[1, 0], [0, 2]]], [1], {"continues_training": True})
A = np.array([[0.9, 0.1], [0.2, 0.8]])
pi = np.array([0.7, 0.3])
M = MultiMapPlaceFieldModel.from_parameters(
    np.zeros((2, 1, 2)), A, pi, 0.2, penalty=np.array([[2.0]])
)
R = FieldDriftReference.fit(D, M, precision=np.array([[2.0]]))


def emissions(y, w, panels):
    yy = np.asarray(y)[None, :, :, None]
    eta = w[:, None, :, :]
    t = yy * (eta + np.log(0.2)) - 0.2 * np.exp(eta) - gammaln(yy + 1)
    return t[:, :, panels, :].sum(2)


def forward(e, initial):
    f = np.broadcast_to(np.log(initial), (len(e), 2)).copy() + e[:, 0]
    for t in range(1, e.shape[1]):
        f = e[:, t] + logsumexp(f[:, :, None] + np.log(A)[None], axis=1)
    z = logsumexp(f, axis=1)
    return z, np.exp(f - z[:, None])


exact = []
for n in [20, 28]:
    x, lw = nodes(4, n)
    w = (x / np.sqrt(2)).reshape(-1, 2, 2)
    tl, terminal = forward(emissions(D.counts[0], w, [0, 1]), pi)
    initial = terminal @ A
    fa, _ = forward(emissions(Q.counts[0], w, [0]), initial)
    fab, _ = forward(emissions(Q.counts[0], w, [0, 1]), initial)
    val = logsumexp(tl + fab + lw) - logsumexp(tl + fa + lw)
    exact.append(float(val))
pred = R.predict(Q, (0,), (1,), draws=16384, seed=187)
print(
    "continuous K2 independent prior quadrature",
    exact,
    "importance",
    pred.log_likelihood,
    "se",
    pred.monte_carlo_se,
    "ess",
    pred.ess_conditioning,
    pred.ess_joint,
    "modes",
    pred.proposal_modes_conditioning,
    pred.proposal_modes_joint,
    "resolved",
    pred.resolved,
)
assert abs(exact[1] - exact[0]) < 0.001
assert abs(pred.log_likelihood - exact[1]) < max(0.01, 4 * pred.monte_carlo_se)
