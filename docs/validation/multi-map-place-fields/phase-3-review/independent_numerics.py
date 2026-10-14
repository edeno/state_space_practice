# ruff: noqa: E402
"""Stationarity, correlated numerical error and actual toy-runner checks.

These are integration/assembly controls, not evidence of place-field recovery.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

from state_space_practice.multi_map_field_uncertainty import (
    checked_covariance,
    qualified_stationarity,
)

covariance = checked_covariance(np.diag([0.5, 2.0]))
roundoff = SimpleNamespace(success=False, fun=0.0, jac=np.array([1.579e-6, 0.0]))
assert qualified_stationarity(roundoff, covariance)
assert not qualified_stationarity(
    SimpleNamespace(success=False, fun=0.0, jac=np.array([0.01, 0.0])), covariance
)
assert not qualified_stationarity(
    SimpleNamespace(success=False, fun=0.0, jac=np.array([np.nan, 0.0])), covariance
)
try:
    checked_covariance(np.diag([-1.0, 2.0]))
except ValueError:
    pass
else:
    raise AssertionError("A saddle Hessian was accepted")
print("Roundoff residual passes; nonstationary, nonfinite and saddle controls reject")

# The exact normalizer of exp(+/-x) under N(0,1) is exp(1/2) in both arms.
# Their normalized 90% Laplace + 10% reference mixtures match the integrator.
# Reusing normals and mixture choices gives potentially negative error covariance.
rng = np.random.default_rng(321)
noise = rng.normal(size=(10000, 256))
choose_mode = rng.random(noise.shape) < 0.9
values, errors = [], []
for center in (1.0, -1.0):
    samples = np.where(choose_mode, center + np.sqrt(1.05) * noise, noise)
    log_prior = -0.5 * samples**2 - 0.5 * np.log(2 * np.pi)
    log_proposal = logsumexp(
        np.stack(
            [
                np.log(0.9) + norm.logpdf(samples, loc=center, scale=np.sqrt(1.05)),
                np.log(0.1) + log_prior,
            ]
        ),
        axis=0,
    )
    log_weights = center * samples + log_prior - log_proposal
    values.append(logsumexp(log_weights, axis=1) - np.log(256))
    normalized = np.exp(log_weights - logsumexp(log_weights, axis=1)[:, None])
    ess = 1 / np.sum(normalized**2, axis=1)
    errors.append(np.sqrt((256 / ess - 1) / 255))
values, errors = np.asarray(values), np.asarray(errors)
correlation = np.corrcoef(values)[0, 1]
empirical_sd = np.std(values[0] - values[1])
independent_se = np.sqrt(np.sum(errors**2, axis=0)).mean()
sum_se = np.sum(errors, axis=0).mean()
assert correlation < -0.1
assert empirical_sd > 1.04 * independent_se
assert sum_se > empirical_sd
print(
    "Common-seed numerical error correlation",
    correlation,
    "difference SD",
    empirical_sd,
    "zero-covariance SE",
    independent_se,
    "sum SE",
    sum_se,
)

# Run the actual model-fit/score assembly, without estimator stubs. Tiny support
# correctly makes this fixture unresolved; it is not a scientific positive control.
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "notebooks"))
from multi_map_mechanism_validation import MechanismConfig, evaluate_record

report = evaluate_record(
    MechanismConfig(seed=1000, n_neurons=2, spatial_rank=1, bins_per_visit=30),
    continuous=False,
)
assert len(report["attempts"]) == 24
assert all("validation" in result for result in report["attempts"])
assert all("NameError" not in result.get("error", "") for result in report["attempts"])
assert all(result["status"] == "unresolved_validation" for result in report["attempts"])
assert report["supported_recurrence_call"] is None
print(
    "Actual toy runner: 24 validation scores; insufficient support remains unresolved"
)
