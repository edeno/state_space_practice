# ruff: noqa: E402
"""Independent proper-prior integral control at pilot field dimensions.

JAX x64 is deliberately enabled before package imports. The factorized one-state
control uses exactly the training-Hessian reference coordinates used by
FieldDriftReference. Its ten-percent defensive Gaussian is therefore a reference
Gaussian, not the original field prior. Independent scalar quadrature supplies the
whole-sequence oracle. This checks numerical integration, not place-field recovery.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from functools import cache
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")
import jax.numpy as jnp
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from state_space_practice.multi_map_comparison import ComparisonVisits
from state_space_practice.multi_map_field_uncertainty import (
    FieldDriftReference,
    gaussian_importance_integral,
)
from state_space_practice.multi_map_place_field import MultiMapPlaceFieldModel


@cache
def scalar_integral(count: float, exposure: float, precision: float) -> float:
    """Independent one-dimensional proper-normal-prior Poisson normalizer."""
    if exposure == 0 and count == 0:
        return 0.0
    mode = brentq(lambda w: count - exposure * np.exp(w) - precision * w, -40, 20)

    def log_density(w):
        return count * w - exposure * np.exp(w) - 0.5 * precision * w * w

    offset = log_density(mode)
    integral, error = quad(
        lambda w: np.exp(log_density(w) - offset),
        -40,
        20,
        epsabs=1e-12,
        epsrel=1e-12,
    )
    assert error < 1e-8
    return float(offset + np.log(integral) + 0.5 * np.log(precision / (2 * np.pi)))


def fixture(neurons: int, kind: str):
    basis = 17
    dimension = neurons * basis
    if kind == "moderate":
        precision = np.full(dimension, 2.0)
        train_count = np.full(dimension, 20.0)
        query_count = np.full(dimension, 5.0)
    elif kind == "weak_silence":
        precision = np.full(dimension, 0.5)
        train_count = np.zeros(dimension)
        query_count = np.zeros(dimension)
    elif kind == "pilot_prior":
        precision = np.tile(np.r_[np.full(4, 0.5), np.full(13, 2.0)], neurons)
        train_count = np.tile(np.r_[np.zeros(4), np.full(13, 4.0)], neurons)
        query_count = np.tile(np.r_[np.zeros(4), np.ones(13)], neurons)
    elif kind == "pilot_spectrum":
        # Eigenvalue scales of the rank-four proper ring/heading precision. The
        # independent coordinates are an eigenbasis numerical control; their
        # one-hot designs are deliberately not a physical position/heading path.
        precision = np.tile(
            np.r_[0.5 * np.array([1, 3, 3, 5]), np.tile([2, 6, 6, 10], 3), 6],
            neurons,
        )
        train_count = np.tile(np.r_[np.zeros(4), np.full(13, 4.0)], neurons)
        query_count = np.tile(np.r_[np.zeros(4), np.ones(13)], neurons)
    else:
        raise ValueError(kind)
    train_exposure = np.full(dimension, 4.0)
    train_mode = np.array(
        [
            brentq(lambda w, s=s, p=p: s - 4 * np.exp(w) - p * w, -40, 20)
            for s, p in zip(train_count, precision, strict=True)
        ]
    )
    curvature = precision + train_exposure * np.exp(train_mode)
    affine_scale = 1 / np.sqrt(curvature)
    log_jacobian = 0.5 * np.log(precision / curvature).sum()
    conditioning = np.repeat(np.arange(neurons) < neurons // 2, basis)

    def likelihood(mask):
        ss = jnp.asarray(query_count * mask)
        ee = jnp.asarray(mask, dtype=float)

        def evaluate(x):
            theta = jnp.asarray(train_mode) + jnp.asarray(affine_scale) * x
            training_ll = jnp.sum(
                jnp.asarray(train_count) * theta
                - jnp.asarray(train_exposure) * jnp.exp(theta)
            )
            correction = (
                training_ll
                - 0.5 * jnp.sum(jnp.asarray(precision) * theta**2)
                + 0.5 * jnp.sum(x * x)
                + log_jacobian
            )
            return correction + jnp.sum(
                ss * (theta + np.log(0.1)) - ee * jnp.exp(theta)
            )

        return evaluate

    exact = sum(
        scalar_integral(s + sq, e + 1, p) - scalar_integral(s, e, p) + sq * np.log(0.1)
        for s, e, p, sq, active in zip(
            train_count,
            train_exposure,
            precision,
            query_count,
            ~conditioning,
            strict=True,
        )
        if active
    )
    return dict(
        neurons=neurons,
        basis=basis,
        dimension=dimension,
        conditioning=likelihood(conditioning),
        joint=likelihood(np.ones(dimension, bool)),
        exact=float(exact),
        entries=int((~conditioning).sum() * 10),
        train_mode=train_mode,
        precision=precision,
        per_visit_counts=train_count / 4,
        query_counts=query_count,
    )


def estimate(control, draws, seed):
    first = gaussian_importance_integral(
        control["conditioning"], control["dimension"], draws=draws, seed=seed
    )
    joint = gaussian_importance_integral(
        control["joint"], control["dimension"], draws=draws, seed=seed + 1
    )
    value = joint.log_normalizer - first.log_normalizer
    error = float(np.hypot(first.relative_se, joint.relative_se))
    return dict(
        estimate=float(value),
        exact=control["exact"],
        entries=control["entries"],
        error_nats=float(value - control["exact"]),
        error_per_entry=float((value - control["exact"]) / control["entries"]),
        reported_se=error,
        reported_se_per_entry=error / control["entries"],
        ess_a=first.ess,
        ess_ab=joint.ess,
        qualified=bool(
            min(first.ess, joint.ess) >= 16 and error / control["entries"] <= 0.001
        ),
    )


def actual_reference(control, draws, seed):
    """Exercise the actual full-data fitter/predictor, not only its integrator."""
    neurons, basis = control["neurons"], control["basis"]
    design = np.repeat(np.eye(basis), 10, axis=0)

    def counts(values):
        values = values.reshape(neurons, basis).T
        y = np.zeros((basis, 10, neurons), dtype=int)
        for b in range(basis):
            for n in range(neurons):
                # All fixtures use <=5 one-count bins, so constants are exact.
                y[b, : int(values[b, n]), n] = 1
        return y.reshape(basis * 10, neurons)

    train_y = counts(control["per_visit_counts"])
    query_y = counts(control["query_counts"])
    train = ComparisonVisits(
        tuple(design.copy() for _ in range(4)),
        tuple(train_y.copy() for _ in range(4)),
        tuple(np.ones_like(train_y, bool) for _ in range(4)),
        0.1,
        np.arange(4, dtype=float),
    )
    query = ComparisonVisits(
        (design.copy(),),
        (query_y,),
        (np.ones_like(query_y, bool),),
        0.1,
        np.array([4.0]),
    )
    warm = MultiMapPlaceFieldModel.from_parameters(
        control["train_mode"].reshape(neurons, basis, 1),
        np.ones((1, 1)),
        np.ones(1),
        0.1,
    )
    model = FieldDriftReference.fit(
        train,
        warm,
        precision=np.diag(control["precision"][:basis]),
        max_parameters=768,
    )
    result = model.predict(
        query,
        tuple(range(neurons // 2)),
        tuple(range(neurons // 2, neurons)),
        draws=draws,
        seed=seed,
    )
    generic = estimate(control, draws, seed)
    # Sufficient-statistic and real sequence paths must agree using the same RNG.
    assert abs(result.log_likelihood - generic["estimate"]) < 1e-5
    assert abs(result.ess_conditioning - generic["ess_a"]) < 1e-4
    assert abs(result.ess_joint - generic["ess_ab"]) < 1e-4
    return dict(
        **generic,
        actual_log_likelihood=result.log_likelihood,
        actual_ess_a=result.ess_conditioning,
        actual_ess_ab=result.ess_joint,
        actual_ess_qualified=result.resolved,
        actual_model_converged=model.converged,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--draws", type=int, nargs="+", default=[256, 1024, 4096])
    args = parser.parse_args()
    root = (
        Path(sys.modules[FieldDriftReference.__module__].__file__).resolve().parents[2]
    )
    sources = [
        "src/state_space_practice/multi_map_field_uncertainty.py",
        "src/state_space_practice/multi_map_comparison.py",
        "src/state_space_practice/multi_map_place_field.py",
    ]
    hashes = {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in sources}
    output = dict(
        reviewer="/root/phase2_independent_review",
        review_id="phase3-dimensional-probe-20261014",
        source_hashes=hashes,
        numerical_scope="Factorized K1 proper-prior Poisson fields, no OU/HMM modes",
        proposal_reference="Training-Hessian affine coordinates; defensive component is reference normal",
        unchanged_frozen_settings=True,
        jax_version=jax.__version__,
        x64=bool(jax.config.jax_enable_x64),
        records=[],
    )
    start = time.perf_counter()

    def save():
        output["elapsed_seconds"] = time.perf_counter() - start
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2) + "\n")

    for neurons, kind in [
        (8, "moderate"),
        (16, "moderate"),
        (8, "weak_silence"),
        (8, "pilot_prior"),
        (16, "pilot_prior"),
        (8, "pilot_spectrum"),
    ]:
        control = fixture(neurons, kind)
        for draws in args.draws:
            for seed in range(27100, 27100 + args.seeds):
                record = dict(
                    kind=kind,
                    neurons=neurons,
                    basis=control["basis"],
                    dimension=control["dimension"],
                    draws=draws,
                    seed=seed,
                    path="sufficient_statistics",
                )
                try:
                    record.update(status="estimated", **estimate(control, draws, seed))
                except Exception as exc:
                    record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                output["records"].append(record)
                save()
            print(
                f"{kind}: N={neurons}, dimension={control['dimension']}, draws={draws}",
                flush=True,
            )
    for neurons, kind in ((8, "moderate"), (8, "weak_silence"), (16, "pilot_prior")):
        control = fixture(neurons, kind)
        record = dict(
            kind=kind,
            neurons=neurons,
            basis=17,
            dimension=control["dimension"],
            draws=256,
            seed=27100,
            path="actual_FieldDriftReference",
        )
        try:
            record.update(status="estimated", **actual_reference(control, 256, 27100))
        except Exception as exc:
            record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        output["records"].append(record)
        save()
        print(json.dumps(record), flush=True)
    assert hashes == {
        p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in sources
    }
    output["source_changed_during_run"] = False
    save()


if __name__ == "__main__":
    main()
