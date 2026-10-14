"""Independent density/derivative and bounded CPU timing checks of exact scans."""

# ruff: noqa: E402 -- Configure JAX before package imports.
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SOURCES = [
    "src/state_space_practice/multi_map_field_uncertainty.py",
    "src/state_space_practice/utils.py",
]
BEFORE = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in SOURCES}

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")
import numpy as np
from numpy.testing import assert_allclose
from scipy.special import logsumexp
from scipy.stats import poisson

from state_space_practice.multi_map_comparison import ComparisonVisits
from state_space_practice.multi_map_field_uncertainty import (
    _sequence_statistics,
    sequence_log_probability,
)


def independent_forward(data, weights, transition, initial):
    total = 0.0
    for v, (z, y, m) in enumerate(
        zip(data.design, data.counts, data.masks, strict=True)
    ):
        ids = data.metadata["drift_blocks"][v]
        fields = weights[ids]
        safe = np.where(data.masks[v].any(1)[:, None], z, 0)
        rates = data.dt * np.exp(np.einsum("tb,tnbk->tnk", safe, fields))
        ell = np.where(
            m[..., None], poisson.logpmf(np.where(m, y, 0)[..., None], rates), 0
        ).sum(1)
        alpha = (
            np.where(initial > 0, np.log(np.where(initial > 0, initial, 1)), -np.inf)
            + ell[0]
        )
        loga = np.where(
            transition > 0, np.log(np.where(transition > 0, transition, 1)), -np.inf
        )
        for emission in ell[1:]:
            alpha = logsumexp(alpha[:, None] + loga, axis=0) + emission
        total += logsumexp(alpha)
    return total, np.exp(alpha - logsumexp(alpha))


def numerical_cases():
    rng = np.random.default_rng(2574)
    lengths = (1, 17, 129)
    design = tuple(rng.normal(size=(t, 2)) for t in lengths)
    counts = tuple(rng.poisson(0.4, (t, 2)) for t in lengths)
    masks = tuple(rng.random((t, 2)) > 0.2 for t in lengths)
    masks[1][:] = False
    design[1][:] = np.nan
    counts[1][:] = 999
    ids = (np.zeros(1, int), np.repeat([1, 2, 3], [5, 6, 6]), np.repeat([4, 5, 6], 43))
    data = ComparisonVisits(
        design,
        counts,
        masks,
        0.2,
        np.array([0.0, 3.0, 10.0]),
        dict(drift_blocks=ids, drift_clocks=np.arange(7.0)),
    )
    parallel = replace(
        data, metadata=data.metadata | dict(field_probability_algorithm="parallel")
    )
    cases = []
    for k in (1, 2, 3):
        cycle = 0.8 * np.eye(k) + 0.2 * np.roll(np.eye(k), 1, axis=1)
        initial = np.eye(k)[0]
        delta = rng.normal(0, 0.05, (7, 2, 2, k))
        for name, transition in (("cycle_zeros", cycle), ("identity", np.eye(k))):
            shape = (2, 2, k)
            point = rng.normal(0, 0.3, np.prod(shape))

            def density(
                x,
                dataset,
                shape=shape,
                delta=delta,
                transition=transition,
                initial=initial,
            ):
                return sequence_log_probability(
                    dataset, x.reshape(shape)[None] + delta, transition, initial
                )

            seq = jax.jit(lambda x: density(x, data))
            par = jax.jit(lambda x: density(x, parallel))
            vs, vp = float(seq(point)), float(par(point))
            gs, gp = np.asarray(jax.grad(seq)(point)), np.asarray(jax.grad(par)(point))
            hs, hp = (
                np.asarray(jax.hessian(seq)(point)),
                np.asarray(jax.hessian(par)(point)),
            )
            exact, exact_terminal = independent_forward(
                data, point.reshape(shape)[None] + delta, transition, initial
            )
            actual_terminal = np.asarray(
                _sequence_statistics(
                    parallel, point.reshape(shape)[None] + delta, transition, initial
                )[1]
            )
            assert_allclose(vp, exact, atol=1e-10)
            assert_allclose(vp, vs, atol=1e-10)
            assert_allclose(gp, gs, atol=1e-10)
            assert_allclose(hp, hs, atol=1e-9)
            assert_allclose(actual_terminal, exact_terminal, atol=1e-12)
            cases.append(
                dict(
                    k=k,
                    transition=name,
                    density_error=vp - exact,
                    gradient_max_error=float(abs(gp - gs).max()),
                    hessian_max_error=float(abs(hp - hs).max()),
                    terminal_max_error=float(
                        abs(actual_terminal - exact_terminal).max()
                    ),
                )
            )
    return cases


def bounded_cpu_timings():
    rng = np.random.default_rng(2575)
    data = ComparisonVisits(
        (rng.normal(size=(2048, 2)),),
        (rng.poisson(0.3, (2048, 2)),),
        (np.ones((2048, 2), bool),),
        0.1,
        np.array([0.0]),
    )
    parallel = replace(data, metadata=dict(field_probability_algorithm="parallel"))
    points = rng.normal(0, 0.3, (32, 12))
    transition = 0.95 * np.eye(3) + 0.05 * np.ones((3, 3)) / 3
    initial = np.array([0.6, 0.3, 0.1])
    rows, outputs = [], []
    for name, dataset in (("sequential", data), ("parallel", parallel)):

        def probability(x, dataset=dataset):
            return sequence_log_probability(
                dataset, x.reshape(2, 2, 3), transition, initial
            )

        fn = jax.jit(jax.vmap(probability))
        started = time.perf_counter()
        fn(points).block_until_ready()
        compile_and_first = time.perf_counter() - started
        samples = []
        for _ in range(3):
            started = time.perf_counter()
            value = fn(points).block_until_ready()
            samples.append(time.perf_counter() - started)
        outputs.append(np.asarray(value))
        rows.append(
            dict(
                algorithm=name,
                compile_and_first_seconds=compile_and_first,
                median_warm_seconds=float(np.median(samples)),
                draws=32,
                bins=2048,
                scope="Bounded CPU count-density timing, not A100 performance/resource qualification",
            )
        )
    assert_allclose(outputs[0], outputs[1], atol=1e-8)
    return dict(
        rows=rows, maximum_density_difference=float(abs(outputs[0] - outputs[1]).max())
    )


def main():
    result = dict(
        reviewer="/root/phase2_independent_review",
        source_sha256=BEFORE,
        jax_x64=bool(jax.config.read("jax_enable_x64")),
        devices=[str(d) for d in jax.devices()],
        cases=numerical_cases(),
        timings=bounded_cpu_timings(),
    )
    result["source_changed_during_checks"] = [
        p
        for p in SOURCES
        if hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != BEFORE[p]
    ]
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
