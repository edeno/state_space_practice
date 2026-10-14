"""Independent dynamic-cache algebra, fit, masks and per-trial initialization."""

# ruff: noqa: E402 -- Configure JAX before package imports.
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
PATHS = [
    "src/state_space_practice/multi_map_field_uncertainty.py",
    "src/state_space_practice/multi_map_local_fields.py",
    "src/state_space_practice/multi_map_gamma_fields.py",
    "src/state_space_practice/multi_map_diagnostics.py",
]
BEFORE = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in PATHS}

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_comparison import ComparisonVisits
from state_space_practice.multi_map_field_uncertainty import (
    FieldDriftReference,
    _mode_hessian,
    _mode_value_grad,
)
from state_space_practice.multi_map_gamma_fields import GammaFieldReference
from state_space_practice.multi_map_local_fields import TrialPatternReference


def exact_objective(
    x, rows, counts, masks, ids, transform, directions, rho, sd, transition, initial, dt
):
    shape = directions.shape[:3]
    size = np.prod(shape)
    static = jnp.einsum("bc,nck->nbk", transform, x[:size].reshape(shape))
    innovations = x[size:].reshape(len(rho), directions.shape[-1])
    deviations = [jnp.zeros(directions.shape[-1])]
    for i in range(len(rho)):
        deviations.append(rho[i] * deviations[-1] + sd[i] * innovations[i])
    weights = static[None] + jnp.einsum(
        "nbkr,sr->snbk", directions, jnp.stack(deviations)
    )
    total = 0.0
    for z, y, mask, blocks in zip(rows, counts, masks, ids, strict=True):
        eta = jnp.einsum("tb,tnbk->tnk", z, weights[blocks])
        yy = jnp.where(mask, y, 0)
        ell = jnp.sum(
            jnp.where(
                mask[..., None],
                yy[..., None] * (eta + jnp.log(dt))
                - dt * jnp.exp(eta)
                - jax.scipy.special.gammaln(yy[..., None] + 1),
                0,
            ),
            1,
        )
        terms = []
        for states in product(range(shape[2]), repeat=len(z)):
            p = initial[states[0]]
            for t in range(1, len(z)):
                p = p * transition[states[t - 1], states[t]]
            lp = jnp.where(p > 0, jnp.log(jnp.where(p > 0, p, 1)), -jnp.inf)
            terms.append(lp + sum(ell[t, state] for t, state in enumerate(states)))
        total += jax.scipy.special.logsumexp(jnp.stack(terms))
    return -total + 0.5 * jnp.sum(x * x)


def dynamic_arrays():
    rng = np.random.default_rng(4182)
    rows = tuple(jnp.asarray(rng.normal(0, 0.5, (3, 2))) for _ in range(2))
    masks = (jnp.array([[1, 1], [1, 0], [0, 1]], bool), jnp.ones((3, 2), bool))
    counts = (
        jnp.array([[0.0, 1.0], [1.0, 0.0], [0.0, 2.0]]),
        jnp.array([[2.0, 0.0], [0.0, 1.0], [1.0, 0.0]]),
    )
    ids = (jnp.array([0, 0, 1]), jnp.array([2, 3, 3]))
    transform = jnp.array([[1.0, 0.2], [0.0, 0.8]])
    directions = jnp.asarray(rng.normal(0, 0.1, (2, 2, 2, 2)))
    delta = np.array([0.3, 1.7, 5.0])
    rho = jnp.exp(-0.7 * delta)
    sd = jnp.sqrt(0.2 * (-jnp.expm1(-1.4 * delta)) / 1.4)
    transition = jnp.array([[1.0, 0.0], [0.2, 0.8]])
    initial = jnp.array([0.4, 0.6])
    x = jnp.asarray(rng.normal(0, 0.3, 14))
    args = (
        rows,
        counts,
        masks,
        ids,
        transform,
        directions,
        rho,
        sd,
        transition,
        initial,
        0.2,
    )
    outputs = []
    for algorithm in ("sequential", "parallel"):
        value, grad = _mode_value_grad(x, *args, blocked=True, algorithm=algorithm)
        hessian = _mode_hessian(x, *args, blocked=True, algorithm=algorithm)
        expected, eg = jax.value_and_grad(exact_objective)(x, *args)
        eh = jax.hessian(exact_objective)(x, *args)
        assert_allclose(value, expected, atol=1e-12)
        assert_allclose(grad, eg, atol=1e-12)
        assert_allclose(hessian, eh, atol=1e-11)
        cache_before = _mode_value_grad._cache_size()
        changed = list(args)
        changed[1] = tuple(y + 1 for y in counts)
        changed[8] = jnp.array([[0.9, 0.1], [0.0, 1.0]])
        changed[9] = jnp.array([1.0, 0.0])
        changed[10] = 0.3
        cv, cg = _mode_value_grad(x, *changed, blocked=True, algorithm=algorithm)
        ce, ceg = jax.value_and_grad(exact_objective)(x, *changed)
        assert_allclose(cv, ce, atol=1e-12)
        assert_allclose(cg, ceg, atol=1e-12)
        assert abs(float(cv - value)) > 1
        assert _mode_value_grad._cache_size() == cache_before
        outputs.append(
            dict(
                algorithm=algorithm,
                objective=float(value),
                changed_objective=float(cv),
                gradient_error=float(jnp.max(abs(grad - eg))),
                hessian_error=float(jnp.max(abs(hessian - eh))),
                dynamic_input_cache_reused=True,
            )
        )
    return outputs


def old_fit_parity():
    old_source = subprocess.run(
        [
            "git",
            "show",
            "099e97a:src/state_space_practice/multi_map_field_uncertainty.py",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    path = Path("/private/tmp/ssp-independent-pre-cache-fields.py")
    path.write_text(old_source)
    spec = importlib.util.spec_from_file_location(
        "ssp_independent_pre_cache_fields", path
    )
    old = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = old
    spec.loader.exec_module(old)
    counts = tuple(
        np.array(v, float)
        for v in [
            [[0, 0], [1, 2], [0, 1], [1, 0]],
            [[2, 2], [1, 3], [1, 1], [2, 1]],
            [[0, 1], [0, 0], [1, 0], [0, 1]],
        ]
    )
    data = ComparisonVisits(
        (np.ones((4, 1)),) * 3,
        counts,
        tuple(np.ones(y.shape, bool) for y in counts),
        0.2,
        np.array([0.0, 2.0, 7.0]),
    )
    base = MultiMapPlaceFieldModel.from_parameters(
        np.log(np.array([2.0, 3.0]))[:, None, None], [[1.0]], [1.0], 0.2
    )
    modes = np.zeros((2, 1, 1, 2))
    modes[0, :, :, 0] = 1
    modes[1, :, :, 1] = 1
    kw = dict(precision=np.array([[1.3]]), modes=modes, q=0.2, mean_reversion=0.3)
    before = old.FieldDriftReference.fit(data, base, **kw)
    after = FieldDriftReference.fit(data, base, **kw)
    assert_allclose(before.posterior_mean, after.posterior_mean, atol=1e-9)
    assert_allclose(before.posterior_covariance, after.posterior_covariance, atol=1e-9)
    assert_allclose(before.objective, after.objective, atol=1e-10)
    query = replace(data.take_visits((2,)), clocks=np.array([10.0]))
    a = before.predict(query, (0,), (1,), draws=128, seed=4184)
    b = after.predict(query, (0,), (1,), draws=128, seed=4184)
    assert_allclose(a.log_likelihood, b.log_likelihood, atol=1e-8)
    return dict(
        pre_refactor_source_sha256=hashlib.sha256(old_source.encode()).hexdigest(),
        posterior_mean_max_error=float(
            abs(before.posterior_mean - after.posterior_mean).max()
        ),
        covariance_max_error=float(
            abs(before.posterior_covariance - after.posterior_covariance).max()
        ),
        objective_difference=float(after.objective - before.objective),
        integrated_score_difference=float(b.log_likelihood - a.log_likelihood),
    )


def gamma_unknown_mask():
    mask = (np.zeros((2, 2), bool), np.ones((1, 2), bool))
    data = ComparisonVisits(
        (np.ones((2, 1)), np.ones((1, 1))),
        (np.full((2, 2), np.nan), np.array([[0.0, 1.0]])),
        mask,
        0.2,
        np.array([0.0, 1.0]),
    )
    contexts = (np.full((2, 6), -1), np.zeros((1, 6), int))
    gamma = GammaFieldReference.fit(data, contexts, discount_rate=0.5)
    assert list(gamma.parameters) == [(0,) * 6]
    assert_allclose(gamma.parameters[(0,) * 6][0], [0.5, 1.5], atol=0)
    assert_allclose(gamma.parameters[(0,) * 6][1], [0.3, 0.3], atol=1e-15)
    return dict(
        contexts=list(gamma.parameters),
        unknown_context_births=0,
        observed_zero_seconds=float(gamma.observed_seconds[(0,) * 6][0]),
    )


def trial_residual_initialization():
    y = np.r_[np.full(18, 2.0), np.ones(2), np.ones(2), np.zeros(18)][:, None]
    data = ComparisonVisits(
        (np.ones((40, 1)),),
        (y,),
        (np.ones(y.shape, bool),),
        1.0,
        np.array([0.0]),
        dict(trial_blocks=[np.repeat([0, 1], 20)]),
    )
    base = MultiMapPlaceFieldModel.from_parameters(
        np.zeros((1, 1, 1)), [[1.0]], [1.0], 1.0
    )
    flat = TrialPatternReference(
        base, np.zeros((1, 1, 1)), np.zeros(1), np.array([0.5])
    )
    fitted = TrialPatternReference.fit(data, base, max_iter=300)
    gain = float(
        fitted._log_probability(data, data.masks)
        - flat._log_probability(data, data.masks)
    )
    assert fitted.converged and gain > 10 and abs(fitted.contrast).max() > 0.5
    return dict(
        overall_residual_sum=float((y - 1).sum()),
        learned_contrast=np.asarray(fitted.contrast).tolist(),
        log_likelihood_gain=gain,
        converged=fitted.converged,
    )


def main():
    result = dict(
        reviewer="/root/phase2_independent_review", source_sha256=BEFORE, checks={}
    )
    for check in (
        dynamic_arrays,
        old_fit_parity,
        gamma_unknown_mask,
        trial_residual_initialization,
    ):
        try:
            result["checks"][check.__name__] = dict(passed=True, evidence=check())
        except Exception as e:
            result["checks"][check.__name__] = dict(
                passed=False, error=f"{type(e).__name__}: {e}"
            )
    result["source_changed_during_checks"] = [
        p
        for p in PATHS
        if hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != BEFORE[p]
    ]
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
