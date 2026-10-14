"""Independent-recording supported/first-location field-uncertainty controls.

The proper-prior two-location fixture tests posterior integration, not place-cell
realism. A physical Gaussian place-field mismatch control shows its practical limit.
The separate mechanism ensemble supplies physical movement and field scenarios.
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_comparison import ComparisonVisits
from state_space_practice.multi_map_field_uncertainty import (
    FieldDriftReference,
    affine_prior_proposal,
    gaussian_importance_integral,
    sequence_log_probability,
)


def quantile(values, weights, probability):
    indices = np.argsort(values)
    return np.interp(probability, np.cumsum(weights[indices]), values[indices])


def calibrate(seed, mismatch):
    rng = np.random.default_rng(seed)
    precision = np.array([[1.5, -0.5], [-0.5, 1.5]])
    n = 8
    if mismatch:
        # Training node0, newly sampled node40cm. Fields peak near the new node.
        centers = rng.uniform(25, 50, n)
        width = 14.0
        truth = np.log(
            0.1
            + 18
            * np.exp(
                -0.5 * ((np.array([0.0, 40.0])[None] - centers[:, None]) / width) ** 2
            )
        )
    else:
        truth = rng.multivariate_normal(np.zeros(2), np.linalg.inv(precision), size=n)
    dt = 0.1
    z = (np.tile([1.0, 0.0], (200, 1)),) * 4
    counts = tuple(
        rng.poisson(dt * np.exp(truth[:, 0]), size=(len(visit), n)) for visit in z
    )
    data = ComparisonVisits(
        z,
        counts,
        tuple(np.ones(c.shape, bool) for c in counts),
        dt,
        np.arange(4, dtype=float),
    )
    warm = MultiMapPlaceFieldModel(1, dt, penalty=precision).fit(
        *data.dense_fit_inputs()[:2], obs_mask=data.dense_fit_inputs()[2]
    )
    ref = FieldDriftReference.fit(data, warm, precision=precision)
    factor = np.linalg.cholesky(ref.posterior_covariance)
    jacobian = float(np.log(np.diag(factor)).sum())

    def correction(x):
        theta = jnp.asarray(ref.posterior_mean) + jnp.asarray(factor) @ x
        fields = ref.training_draw_weights(x)
        return (
            sequence_log_probability(data, fields, [[1.0]], [1.0])
            - 0.5 * jnp.sum(theta**2)
            + 0.5 * jnp.sum(x * x)
            + jacobian
        )

    defensive_mean, defensive_factor = affine_prior_proposal(
        ref.posterior_mean, factor, len(ref.posterior_mean)
    )
    integral = gaussian_importance_integral(
        correction,
        len(ref.posterior_mean),
        draws=4096,
        seed=seed + 991,
        defensive_mean=defensive_mean,
        defensive_cholesky=defensive_factor,
    )
    samples = ref.posterior_mean[None] + integral.samples @ factor.T
    coefficients = np.einsum(
        "bc,dnc->dnb", ref.field_transform, samples.reshape(len(samples), n, 2)
    )
    result = dict(
        seed=seed,
        mechanism="physical_place_field_prior_mismatch"
        if mismatch
        else "proper_prior_two_location_control",
        ess=integral.ess,
        observed_training_seconds_per_cell=80.0,
        independent_training_visits=4,
        unvisited_location_training_seconds=0.0,
        target_neurons=n,
    )
    for index, label in ((0, "supported"), (1, "first_location")):
        lower = np.array(
            [
                quantile(
                    coefficients[:, neuron, index], integral.normalized_weights, 0.025
                )
                for neuron in range(n)
            ]
        )
        upper = np.array(
            [
                quantile(
                    coefficients[:, neuron, index], integral.normalized_weights, 0.975
                )
                for neuron in range(n)
            ]
        )
        result[label] = dict(
            coverage=float(
                np.mean((truth[:, index] >= lower) & (truth[:, index] <= upper))
            ),
            mean_log_rate_interval_width=float(np.mean(upper - lower)),
            truth_log_rates=truth[:, index].tolist(),
            lower=lower.tolist(),
            upper=upper.tolist(),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-seed", type=int, default=1400)
    args = parser.parse_args()
    results = []
    for seed in range(args.first_seed, args.first_seed + 6):
        for mismatch in (False, True):
            try:
                result = calibrate(seed, mismatch)
                result["status"] = (
                    "resolved" if result["ess"] >= 256 else "unresolved_low_ess"
                )
            except Exception as error:
                result = dict(
                    seed=seed,
                    mechanism="physical_place_field_prior_mismatch"
                    if mismatch
                    else "proper_prior_two_location_control",
                    status="failed",
                    error=f"{type(error).__name__}: {error}",
                )
            results.append(result)
    sources = [
        Path(__file__),
        Path("src/state_space_practice/multi_map_field_uncertainty.py"),
    ]
    report = dict(
        results=results,
        replication="recording seed; neuron fields are not independent recording replicates",
        prior_precision=[[1.5, -0.5], [-0.5, 1.5]],
        draws=4096,
        nominal_interval=0.95,
        defensive_proposal="original proper training prior in affine reference coordinates",
        source_hashes={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
        },
        attempted_records=12,
        qualification="ESS >=256 for interval diagnostic; six independent recording seeds per mechanism; field-rate intervals, not future-count intervals",
        limitation="Tiny two-location calibration reference; a passing matched prior does not calibrate physical new-space extrapolation.",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
