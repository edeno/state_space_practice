"""Independent continuous OU integration, path enumeration and leakage controls."""

from itertools import product

import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.testing import assert_allclose
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import poisson

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_comparison import ComparisonVisits
from state_space_practice.multi_map_gain_grid import (
    GainGridReference,
    gain_emissions,
    gain_field_update,
    gain_smooth,
    ou_grid,
)


def test_native_gain_grid_converges_to_continuous_ou_integral():
    y = np.array([[1, 0], [0, 1], [1, 1]])
    dt, tau, sigma = 0.2, 1.0, 0.5
    w = np.log(np.array([2.0, 4.0]))[:, None, None]
    z, m = np.ones((3, 1)), np.ones(y.shape, bool)
    h, hw = hermgauss(24)
    nodes = np.array(list(product(range(24), repeat=3)))
    cov = sigma**2 * np.exp(-dt * np.abs(np.arange(3)[:, None] - np.arange(3)) / tau)
    gains = np.sqrt(2) * h[nodes] @ np.linalg.cholesky(cov).T
    ll = poisson.logpmf(
        y[None], dt * np.array([2.0, 4.0])[None, None] * np.exp(gains[..., None])
    ).sum((1, 2))
    exact = logsumexp(ll + np.log(hw[nodes] / np.sqrt(np.pi)).sum(1))
    errors = []
    for size in (32, 64, 128):
        grid, pi, q = ou_grid(dt, tau, sigma, size)
        assert_allclose(q.sum(1), 1, atol=1e-14)
        assert_allclose(pi.sum(), 1, atol=1e-14)
        score, g, _ = gain_smooth(
            np.ones(1), np.ones((1, 1)), pi, q, gain_emissions(z, y, m, w, dt, grid)
        )
        assert_allclose(g.sum((1, 2)), 1, atol=1e-14)
        errors.append(abs(score - exact))
    assert errors[-1] < 0.002 * y.size
    assert errors[-1] < errors[0] / 8


def test_gain_factorized_smoothing_matches_independent_path_sum():
    pi, ac = np.array([0.7, 0.3]), np.array([[0.8, 0.2], [0.1, 0.9]])
    gp, gq = np.array([0.2, 0.8]), np.array([[0.4, 0.6], [0.3, 0.7]])
    ell = np.array(
        [
            [[0.0, -2.0], [-1.0, 0.5]],
            [[-0.1, 0.0], [-2.0, 0.1]],
            [[-0.3, -0.6], [-1.0, -2.0]],
        ]
    )
    scores = []
    paths = list(product(range(4), repeat=3))
    for path in paths:
        ks, gs = np.array(path) // 2, np.array(path) % 2
        scores.append(
            np.log(pi[ks[0]] * gp[gs[0]])
            + sum(ell[t, ks[t], gs[t]] for t in range(3))
            + sum(np.log(ac[ks[t - 1], ks[t]] * gq[gs[t - 1], gs[t]]) for t in (1, 2))
        )
    exact = logsumexp(scores)
    score, smooth, _ = gain_smooth(pi, ac, gp, gq, ell)
    assert_allclose(score, exact, atol=1e-13)
    posterior = np.zeros_like(smooth)
    for path, value in zip(paths, scores, strict=True):
        for t, state in enumerate(path):
            posterior[t, state // 2, state % 2] += np.exp(value - exact)
    assert_allclose(smooth, posterior, atol=1e-13)


def test_gain_count_fit_and_conditioning_invariance():
    rng = np.random.default_rng(12)
    y = tuple(
        rng.poisson(0.4 * np.exp(rng.normal(0, 0.5, (60, 1))), (60, 2))
        for _ in range(4)
    )
    data = ComparisonVisits(
        tuple(np.ones((60, 1)) for _ in y),
        y,
        tuple(np.ones(x.shape, bool) for x in y),
        0.2,
        np.arange(4.0),
    )
    z, counts, mask = data.dense_fit_inputs()
    base = MultiMapPlaceFieldModel(1, 0.2, penalty=0.5).fit(z, counts, obs_mask=mask)
    model = GainGridReference.fit(data, base, precision=np.eye(1), size=32, max_iter=40)
    assert model.converged
    assert np.all(np.diff(model.objectives) >= -1e-5)
    # A truncated fit records the objective of the weights it returns.
    truncated = GainGridReference.fit(
        data, base, precision=np.eye(1), size=32, max_iter=2
    )
    assert not truncated.converged and len(model.objectives) > 3
    assert_allclose(truncated.objectives, model.objectives[:3], rtol=1e-12)
    first = model.predict(data, (0,), (1,))
    changed = ComparisonVisits(
        data.design, tuple(x + [0, 20] for x in y), data.masks, data.dt, data.clocks
    )
    second = model.predict(changed, (0,), (1,))
    for a, b in zip(
        first.conditioning_probabilities, second.conditioning_probabilities, strict=True
    ):
        assert_allclose(a, b)
    assert first.log_likelihood != second.log_likelihood


def test_gain_field_update_matches_direct_minimization():
    rng = np.random.default_rng(3)
    n_time, n_basis, n_neurons, n_maps = 200, 4, 3, 2
    z = rng.normal(0, 0.5, (n_time, n_basis))
    y = rng.poisson(2.0, (n_time, n_neurons)).astype(float)
    observed = rng.random((n_time, n_neurons, 1)) > 0.1
    map_mass = observed * rng.dirichlet(np.ones(n_maps), n_time)[:, None]
    gain_mass = map_mass * rng.uniform(0.5, 2.0, (n_time, 1, n_maps))
    precision = np.eye(n_basis) + 0.5
    start = np.zeros((n_neurons, n_basis, n_maps))
    solved, done = gain_field_update(
        z, np.where(observed[..., 0], y, 0), map_mass, gain_mass, precision, start, 0.2
    )
    assert np.all(np.asarray(done))
    for n, k in product(range(n_neurons), range(n_maps)):
        a, b = 0.2 * gain_mass[:, n, k], y[:, n] * map_mass[:, n, k]

        def loss(w, a=a, b=b):
            return np.sum(a * np.exp(z @ w) - b * (z @ w)) + 0.5 * w @ precision @ w

        reference = minimize(loss, np.zeros(n_basis), method="BFGS", tol=1e-12).x
        assert np.linalg.norm(reference) > 0.1  # the optimum is away from the start
        assert_allclose(np.asarray(solved)[n, :, k], reference, atol=1e-6)
