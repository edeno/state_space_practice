# ruff: noqa: E402
"""Independent corrected-prior proposal checks; retain historical v1 separately.

Use the existing one-state scalar-quadrature fixtures, now with the original proper
field prior transformed into the integration coordinates. Complete training dt
constants are included so unnormalized importance weights have the stated bound.
No model selection, frozen output replacement, or implementation edit is performed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")
import dimensional_probe as controls
import jax.numpy as jnp
import numpy as np

from state_space_practice.multi_map_field_uncertainty import (
    affine_prior_proposal,
    gaussian_importance_integral,
)


def maximum_log_weight(integral, draws):
    return float(
        np.log(integral.normalized_weights.max())
        + np.log(draws)
        + integral.log_normalizer
    )


def proper_estimate(control, draws, seed):
    p = control["precision"]
    mode = control["train_mode"]
    curvature = p + 4 * np.exp(mode)
    center = -mode * np.sqrt(curvature)
    factor = np.diag(np.sqrt(curvature / p))
    training_dt_constant = float(np.sum(4 * control["per_visit_counts"]) * np.log(0.1))
    first = gaussian_importance_integral(
        lambda x: control["conditioning"](x) + training_dt_constant,
        control["dimension"],
        draws=draws,
        seed=seed,
        defensive_mean=center,
        defensive_cholesky=factor,
    )
    joint = gaussian_importance_integral(
        lambda x: control["joint"](x) + training_dt_constant,
        control["dimension"],
        draws=draws,
        seed=seed + 1,
        defensive_mean=center,
        defensive_cholesky=factor,
    )
    maximum = max(maximum_log_weight(first, draws), maximum_log_weight(joint, draws))
    assert maximum <= np.log(10) + 1e-8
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
        maximum_log_unnormalized_weight=maximum,
        proper_prior_weight_bound_passed=True,
        qualified=bool(
            min(first.ess, joint.ess) >= 16 and error / control["entries"] <= 0.001
        ),
    )


def correlated_affine_control():
    mean = np.array([2.0, -1.0])
    training_factor = np.array([[0.2, 0.0], [0.15, 0.8]])
    # Derive the proper proposal independently of the implementation helper.
    inverse = np.linalg.inv(training_factor)
    center = np.r_[-inverse @ mean, np.zeros(2)]
    factor = np.eye(4)
    factor[:2, :2] = inverse
    actual_mean, actual_factor = affine_prior_proposal(mean, training_factor, 4)
    np.testing.assert_allclose(actual_mean, center, atol=1e-14)
    np.testing.assert_allclose(actual_factor, factor, atol=1e-14)
    c = np.array([1.0, -0.5, 0.7, -0.2])
    variance, observed = 0.8**2, 0.3

    def transformed_likelihood(x):
        theta = jnp.concatenate(
            [jnp.asarray(mean) + jnp.asarray(training_factor) @ x[:2], x[2:]]
        )
        return (
            -0.5 * (jnp.asarray(c) @ theta - observed) ** 2 / variance
            - 0.5 * jnp.sum(theta[:2] ** 2)
            + 0.5 * jnp.sum(x[:2] ** 2)
            + np.log(np.linalg.det(training_factor))
        )

    result = gaussian_importance_integral(
        transformed_likelihood,
        4,
        draws=8192,
        seed=28200,
        defensive_mean=center,
        defensive_cholesky=factor,
    )
    exact = -0.5 * np.log1p(c @ c / variance) - 0.5 * observed**2 / (variance + c @ c)
    max_log_weight = maximum_log_weight(result, 8192)
    assert abs(result.log_normalizer - exact) <= 4 * result.relative_se
    assert max_log_weight <= np.log(10) + 1e-10
    return dict(
        exact_log_normalizer=float(exact),
        estimate=result.log_normalizer,
        reported_se=result.relative_se,
        ess=result.ess,
        maximum_log_unnormalized_weight=max_log_weight,
        dimension=4,
        training_dimension=2,
        future_innovation_dimension=2,
        independent_mean=center.tolist(),
        independent_factor=factor.tolist(),
        status="passed",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--draws", type=int, nargs="+", default=[256, 1024, 4096])
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[4]
    sources = [
        "src/state_space_practice/multi_map_field_uncertainty.py",
        "src/state_space_practice/multi_map_comparison.py",
        "src/state_space_practice/multi_map_place_field.py",
        "notebooks/multi_map_field_calibration.py",
    ]
    hashes = {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in sources}
    output = dict(
        reviewer="/root/phase2_independent_review",
        review_id="phase3-proper-prior-probe-20261014",
        source_hashes=hashes,
        proposal="90% optimized modes +10% transformed original proper prior",
        numerical_scope="Independent K1 scalar Poisson quadrature plus correlated affine/future Gaussian control",
        settings_audit_only=True,
        records=[],
    )
    start = time.perf_counter()

    def save():
        output["elapsed_seconds"] = time.perf_counter() - start
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2) + "\n")

    output["correlated_affine_control"] = correlated_affine_control()
    save()
    for neurons, kind in [
        (8, "moderate"),
        (16, "moderate"),
        (8, "weak_silence"),
        (8, "pilot_prior"),
        (16, "pilot_prior"),
        (8, "pilot_spectrum"),
    ]:
        control = controls.fixture(neurons, kind)
        for draws in args.draws:
            for seed in range(27100, 27100 + args.seeds):
                record = dict(
                    kind=kind,
                    neurons=neurons,
                    dimension=control["dimension"],
                    draws=draws,
                    seed=seed,
                    path="sufficient_statistics",
                )
                try:
                    record.update(
                        status="estimated", **proper_estimate(control, draws, seed)
                    )
                except Exception as exc:
                    record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                output["records"].append(record)
                save()
            print(f"{kind}:N={neurons},draws={draws}", flush=True)
    # The historical helper's construction of full ComparisonVisits remains useful;
    # replace only this audit module's estimator, leaving package code untouched.
    controls.estimate = proper_estimate
    for neurons, kind in ((8, "moderate"), (8, "weak_silence"), (16, "pilot_prior")):
        control = controls.fixture(neurons, kind)
        record = dict(
            kind=kind,
            neurons=neurons,
            dimension=control["dimension"],
            draws=256,
            seed=27100,
            path="actual_FieldDriftReference",
        )
        try:
            record.update(
                status="estimated", **controls.actual_reference(control, 256, 27100)
            )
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
