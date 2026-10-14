"""Oracle-state calibration under physical fields and omitted shared/count noise."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import poisson

from state_space_practice.simulate.recurrence_mechanisms import (
    MechanismConfig,
    simulate_mechanism,
)


def posterior(ell: np.ndarray) -> np.ndarray:
    loga = np.log([[0.98, 0.02], [0.02, 0.98]])
    f = np.empty_like(ell)
    f[0] = np.log(0.5) + ell[0]
    for t in range(1, len(ell)):
        f[t] = ell[t] + logsumexp(f[t - 1, :, None] + loga, axis=0)
    b = np.zeros_like(f)
    for t in range(len(ell) - 2, -1, -1):
        b[t] = logsumexp(loga + ell[t + 1][None] + b[t + 1][None], axis=1)
    return np.exp(f + b - logsumexp(f + b, axis=1, keepdims=True))


def calibrate(seed: int, n: int, noisy: bool) -> dict:
    config = MechanismConfig(
        scenario="markov_shared_noise" if noisy else "markov_oracle",
        seed=seed,
        n_neurons=n,
        bins_per_visit=1000,
    )
    experiment = simulate_mechanism(config)
    probabilities, correct, log_scores, sizes, covered = [], [], [], [], []
    for rates, y, m, states in zip(
        experiment.truth.map_rates,
        experiment.observations.counts,
        experiment.observations.masks,
        experiment.truth.states,
        strict=True,
    ):
        # Fields and true transition law are given to this evaluator. Shared gain and
        # Gamma-Poisson noise remain unknown to the misspecified decoder.
        ell = np.where(
            m[..., None],
            poisson.logpmf(np.where(m, y, 0)[..., None], config.dt * rates),
            0,
        ).sum(1)
        gamma = posterior(ell)
        observed = m.any(1)
        confidence = gamma.max(1)
        truth_prob = gamma[np.arange(len(states)), states]
        order = np.argsort(-gamma, axis=1)
        cumulative = np.cumsum(np.take_along_axis(gamma, order, axis=1), axis=1)
        needed = (cumulative < 0.95).sum(1) + 1
        contain = np.any(
            (order == states[:, None]) & (np.arange(2)[None] < needed[:, None]), axis=1
        )
        probabilities.extend(confidence[observed])
        correct.extend((gamma.argmax(1) == states)[observed])
        log_scores.extend(
            -np.log(np.maximum(truth_prob[observed], np.finfo(float).tiny))
        )
        sizes.extend(needed[observed])
        covered.extend(contain[observed])
    confidence, accuracy = np.asarray(probabilities), np.asarray(correct)
    bins = []
    for lower, upper in zip(
        np.linspace(0.5, 1, 6)[:-1], np.linspace(0.5, 1, 6)[1:], strict=True
    ):
        selected = (confidence >= lower) & (
            confidence <= upper if upper == 1 else confidence < upper
        )
        bins.append(
            dict(
                lower=lower,
                upper=upper,
                count=int(selected.sum()),
                confidence=float(confidence[selected].mean())
                if selected.any()
                else None,
                accuracy=float(accuracy[selected].mean()) if selected.any() else None,
            )
        )
    return dict(
        config=asdict(config),
        observed_bins=len(confidence),
        accuracy=float(accuracy.mean()),
        confidence=float(confidence.mean()),
        overconfidence=float(confidence.mean() - accuracy.mean()),
        negative_log_state_probability=float(np.mean(log_scores)),
        credible_set_95_coverage=float(np.mean(covered)),
        credible_set_mean_size=float(np.mean(sizes)),
        reliability=bins,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-seed", type=int, default=1400)
    args = parser.parse_args()
    results = [
        calibrate(seed, n, noisy)
        for seed in range(args.first_seed, args.first_seed + 6)
        for n in (4, 16, 32)
        for noisy in (False, True)
    ]
    sources = [
        Path(__file__),
        Path("src/state_space_practice/simulate/recurrence_mechanisms.py"),
    ]
    report = dict(
        results=results,
        independent_replication="recording seed, not time bins or neuron counts",
        declared_prior=[0.5, 0.5],
        transition=[[0.98, 0.02], [0.02, 0.98]],
        source_hashes={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
        },
        limitation="Known fields oracle isolates observation-model calibration; this is not fitted-map recovery.",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
