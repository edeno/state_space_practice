"""Reproduce small covariate-transition controls; outputs stay in this repository."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import time
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/ssp-mpl")

import jax

jax.config.update("jax_enable_x64", True)

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "multi-map-transitions"
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.discrete_transitions import transition_matrix_stack
from state_space_practice.simulate.transition_multi_map import (
    simulate_transition_session,
)
from state_space_practice.transition_covariates import (
    TransitionCovariateScaling,
    lagged_reward_history,
)

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = dict(
    n_time=8000,
    n_neurons=12,
    training_stop=4000,
    validation_stop=6000,
    dt=0.1,
    seeds=[1001, 1002, 1003],
    starts=[0, 1],
    max_iter=50,
    transition_regularization=1e-5,
    spatial_penalty=0.03,
)


def boundary_prior(model, filtered_last, first_covariate):
    if first_covariate is None:
        matrix = np.asarray(model.transition_matrix_)
    else:
        matrix = np.asarray(
            transition_matrix_stack(
                model.transition_matrix_,
                np.vstack([np.zeros_like(first_covariate), first_covariate]),
                model.transition_weights_,
            )
        )[1]
    return np.asarray(filtered_last) @ matrix


def predictive_behavior_check(rewards, history, speed, filtered, split, test_start):
    """Predict reward t+1 from behavior through t and filtered neural state t.

    This synthetic negative control has no planted neural effect on outcomes.
    The additional state predictor is filtered, never smoothed. Fit regressions
    on training transitions only; untouched test bins report log-score gain.
    """
    y = rewards[1:]
    base = np.column_stack([np.ones(len(y)), rewards[:-1], history[:-1], speed[:-1]])
    augmented = np.column_stack([base, filtered[:-1, 0]])
    scores = []
    for x in (base, augmented):

        def objective(w, x=x):
            eta = x[: split - 1] @ w
            return np.sum(np.logaddexp(0, eta) - y[: split - 1] * eta) + 0.01 * np.sum(
                w[1:] ** 2
            )

        fit = minimize(objective, np.zeros(x.shape[1]), method="BFGS")
        eta = x[test_start:] @ fit.x
        scores.append(float(np.sum(y[test_start:] * eta - np.logaddexp(0, eta))))
    return dict(
        history_test_log_score=scores[0],
        with_filtered_neural_test_log_score=scores[1],
        added_test_nats=scores[1] - scores[0],
        interpretation="Synthetic behavioral negative control; correlated bins are not independent replicates",
    )


def run_case(scenario, seed, output):
    s = SETTINGS
    obs, truth = simulate_transition_session(
        scenario,
        seed,
        n_time=s["n_time"],
        n_neurons=s["n_neurons"],
        training_stop=s["training_stop"],
    )
    train, validation = s["training_stop"], s["validation_stop"]
    names = list(obs.names)
    candidates = {"constant": [], "speed": ["speed"]}
    if scenario == "encounter":
        candidates["event"] = ["speed", "insertion", "encounter", "lagged_reward"]
    if scenario in ("null", "coverage"):
        candidates["event"] = ["speed", "insertion", "encounter", "lagged_reward"]
    if scenario == "history":
        candidates["history"] = ["speed", "success_index"]
        candidates["history_q10"] = ["speed", "success_index"]
        candidates["history_q90"] = ["speed", "success_index"]
    payload = dict(
        design=obs.design,
        spikes=obs.spikes,
        raw_covariates=obs.covariates,
        rewards=obs.rewards,
        true_states=truth.states,
        true_hazard=truth.hazard,
    )
    rows = []
    for arm, selected in candidates.items():
        raw = obs.covariates[:, [names.index(name) for name in selected]].copy()
        if arm in ("history_q10", "history_q90"):
            raw[:, 1] = lagged_reward_history(
                obs.rewards,
                discount=obs.metadata["behavior_discount"],
                quantile=0.1 if arm.endswith("10") else 0.9,
            )[:, 1]
        scaler = TransitionCovariateScaling.fit(raw, train) if selected else None
        u = None if scaler is None else scaler.transform(raw)
        attempts = []
        models = []
        started = time.perf_counter()
        for start in s["starts"]:
            model = MultiMapPlaceFieldModel(
                2,
                s["dt"],
                penalty=s["spatial_penalty"],
                seed=start,
                init_window_bins=12,
                init_transition_diag=0.95,
                transition_regularization=s["transition_regularization"],
            )
            try:
                model.fit(
                    obs.design[:train],
                    obs.spikes[:train],
                    transition_covariates=None if u is None else u[:train],
                    max_iter=s["max_iter"],
                )
                objective = model.log_likelihood_history_[-1]
                attempts.append(
                    dict(
                        seed=start,
                        objective=objective,
                        converged=model.converged_,
                        iterations=model.n_iter_,
                        failure=None,
                    )
                )
                models.append(model)
            except Exception as error:
                attempts.append(
                    dict(
                        seed=start,
                        objective=None,
                        failure=f"{type(error).__name__}: {error}",
                    )
                )
        if not models:
            rows.append(dict(arm=arm, failed=True, starts=attempts))
            continue
        model = max(models, key=lambda fit: fit.log_likelihood_history_[-1])
        train_filtered = model.filtered_map_prob_[-1]
        val_prior = boundary_prior(
            model, train_filtered, None if u is None else u[train]
        )
        val_posterior = model.predict_map_posterior(
            obs.design[train:validation],
            obs.spikes[train:validation],
            transition_covariates=None if u is None else u[train:validation],
            initial_probs=val_prior,
        )
        test_prior = boundary_prior(
            model, val_posterior.filtered_prob[-1], None if u is None else u[validation]
        )
        test_posterior = model.predict_map_posterior(
            obs.design[validation:],
            obs.spikes[validation:],
            transition_covariates=None if u is None else u[validation:],
            initial_probs=test_prior,
        )
        predicted = np.argmax(model.smoothed_map_prob_, axis=1)
        reverse = np.mean(1 - predicted == truth.states[:train]) > np.mean(
            predicted == truth.states[:train]
        )
        test_states = np.argmax(test_posterior.smoothed_prob, axis=1)
        accuracy = (
            float(
                np.mean(
                    (1 - test_states if reverse else test_states)
                    == truth.states[validation:]
                )
            )
            if scenario != "coverage"
            else None
        )
        row = dict(
            arm=arm,
            n_maps=2,
            failed=False,
            starts=attempts,
            selected_start=model.seed,
            val_nats=float(val_posterior.log_likelihood),
            test_nats=float(test_posterior.log_likelihood),
            test_state_accuracy=accuracy,
            seconds=time.perf_counter() - started,
            columns=selected,
            mean=None if scaler is None else scaler.mean.tolist(),
            scale=None if scaler is None else scaler.scale.tolist(),
            baseline=np.asarray(model.transition_matrix_).tolist(),
            transition_weights=None
            if u is None
            else np.asarray(model.transition_weights_).tolist(),
            raw_switch_logit_slopes=None
            if u is None
            else (
                -np.asarray(model.transition_weights_)[:, 0, 0] / scaler.scale
            ).tolist(),
            objective_min_increment=float(
                np.min(np.diff(model.log_likelihood_history_))
            )
            if len(model.log_likelihood_history_) > 1
            else None,
        )
        rows.append(row)
        payload[f"{arm}_weights"] = np.asarray(model.weights_)
        payload[f"{arm}_baseline"] = np.asarray(model.transition_matrix_)
        payload[f"{arm}_pi"] = np.asarray(model.init_map_prob_)
        payload[f"{arm}_test_prob"] = np.asarray(test_posterior.smoothed_prob)
        payload[f"{arm}_test_prior"] = test_prior
        payload[f"{arm}_penalty_reference"] = model._transition_penalty_reference
        payload[f"{arm}_objective_history"] = np.asarray(model.log_likelihood_history_)
        if u is not None:
            payload[f"{arm}_covariates"] = u
            payload[f"{arm}_transition_weights"] = np.asarray(model.transition_weights_)
        if arm in ("event", "history"):
            full_filtered = np.vstack(
                [
                    model.filtered_map_prob_,
                    val_posterior.filtered_prob,
                    test_posterior.filtered_prob,
                ]
            )
            row["behavior_prediction"] = predictive_behavior_check(
                obs.rewards,
                obs.covariates[:, names.index("success_index")],
                obs.covariates[:, 0],
                full_filtered,
                train,
                validation,
            )
    file = output / f"{scenario}-{seed}.npz"
    np.savez_compressed(file, **payload)
    return dict(
        scenario=scenario,
        seed=seed,
        metadata=obs.metadata,
        stationary_bins=int(np.sum(obs.movement == 0)),
        starts_per_arm=len(s["starts"]),
        rows=rows,
        artifact=str(file.relative_to(ROOT)),
        artifact_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        truth_interpretation="Evaluator-only; coverage has no shared switching truth",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "output/multi-map-place-fields/event-transitions",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=ROOT / "docs/validation/multi-map-place-fields/event-transitions",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    cases = []
    for scenario in ("speed", "encounter", "history", "null", "coverage"):
        for seed in SETTINGS["seeds"]:
            result = run_case(scenario, seed, args.output_dir)
            cases.append(result)
            rows = {row["arm"]: row for row in result["rows"] if not row["failed"]}
            print(
                f"{scenario} seed={seed}: "
                + ", ".join(
                    f"{name} test={row['test_nats']:.2f}" for name, row in rows.items()
                ),
                flush=True,
            )
    source_paths = [
        Path(__file__),
        ROOT / "src/state_space_practice/discrete_transitions.py",
        ROOT / "src/state_space_practice/multi_map_place_field.py",
        ROOT / "src/state_space_practice/transition_covariates.py",
        ROOT / "src/state_space_practice/simulate/transition_multi_map.py",
        ROOT / "src/state_space_practice/movement_condition.py",
    ]
    summary = dict(
        settings=SETTINGS,
        cases=cases,
        source_sha256={
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in source_paths
        },
        elapsed_seconds=time.perf_counter() - started,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024**2 if platform.system() == "Darwin" else 1024),
        devices=[str(d) for d in jax.devices()],
        precision="float64",
        evaluation="Training objectives choose starts; every arm frozen before validation/test; boundary prior includes the transition into the first target bin; no test tuning",
    )
    (args.report_dir / "results.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    groups = []
    for scenario, arm in [
        ("speed", "speed"),
        ("encounter", "event"),
        ("history", "history"),
        ("null", "event"),
        ("coverage", "event"),
    ]:
        gains = []
        for case in cases:
            if case["scenario"] != scenario:
                continue
            rows = {row["arm"]: row for row in case["rows"] if not row["failed"]}
            gains.append(rows[arm]["test_nats"] - rows["constant"]["test_nats"])
        groups.append(gains)
    for i, values in enumerate(groups):
        axes[0].scatter(np.full(len(values), i), values, color=f"C{i}")
    axes[0].set_xticks(
        range(5), ["speed", "encounter", "history", "null", "coverage"], rotation=20
    )
    axes[0].axhline(0, color="0.4", lw=1)
    axes[0].set_ylabel("Test gain over constant (nats)")
    event = [case for case in cases if case["scenario"] == "encounter"]
    for j, _name in enumerate(["speed", "insertion", "encounter", "lagged_reward"]):
        effects = [
            next(row for row in case["rows"] if row["arm"] == "event")[
                "raw_switch_logit_slopes"
            ][j]
            for case in event
        ]
        axes[1].scatter(np.full(len(effects), j), effects, color=f"C{j}")
    axes[1].set_xticks(
        range(4), ["speed", "insertion", "encounter", "past reward"], rotation=20
    )
    axes[1].axhline(0, color="0.4", lw=1)
    axes[1].set_ylabel("Raw switch-logit slope (map 0)")
    figure.tight_layout()
    figure.savefig(args.report_dir / "transition-controls.svg", metadata={"Date": None})
    svg = args.report_dir / "transition-controls.svg"
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
    )
    figure.savefig(args.output_dir / "transition-controls.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
