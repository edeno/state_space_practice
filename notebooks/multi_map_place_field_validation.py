"""Reproducible fixed-K mechanism benchmark and isolated CPU operation profiles.

    uv run --no-sync python notebooks/multi_map_place_field_validation.py --stage all

Enable x64 before importing the library. Large recordings live under gitignored
output/. Compact protocol/results and an SVG go under docs/validation/. Six new
recordings per scenario are a pilot replication budget, not precise false-positive
calibration. Development choices are frozen before evaluation is generated.
"""

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

# Avoid restricted host cache and CPU topology probes during reproducible runs.
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/ssp-mpl")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import scipy
from scipy.stats import t as student_t
from scipy.stats import beta

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_place_field import (
    per_map_log_likelihoods,
    indexed_per_map_log_likelihoods,
    update_map_weights,
)
from state_space_practice.simulate.multi_map import (
    SCENARIOS,
    ScenarioConfig,
    make_complex_geometry,
    session_manifest,
    simulate_multi_map_session,
)
from state_space_practice.simulate.multi_map_evaluation import (
    field_negative_control,
    rate_nrmse,
    state_negative_control,
)
from state_space_practice.utils import hmm_filter

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/validation/multi-map-place-fields/inspection-followup"
DATA = ROOT / "output/multi-map-place-fields/inspection-followup"
PROTOCOL = {
    "version": 2,
    "baseline_commit": "38b64f7",
    "development_seeds": [0, 1],
    "evaluation_seeds": list(range(200, 206)),
    "initialization_seeds": [11, 22, 33],
    "n_neurons": 32,
    "n_time": 12000,
    "dt_seconds": 0.02,
    "rank": 24,
    "split_fractions": [0.55, 0.70],
    "penalty_candidates": [0.10],
    "penalty_policy": "0.10 frozen from v1 development; development seeds now check implementation, not retune the method",
    "negative_controls": "post-fit neuron reassignment and binary probability inversion with fixed training labels; never used for fit or selection",
    "penalty": "lambda * I + 0.5 * diag(graph eigenvalues)",
    "max_em_iterations": 40,
    "em_tolerance": 1e-7,
    "max_newton_iterations": 40,
    "initial_window_bins": 500,
    "event_matching_tolerance_bins": 25,
    "selection": "initialization: largest training penalized objective; K: validation predictive score",
    "score": "nats per observed bin-neuron; forward sequence prediction conditioned on earlier neural bins",
    "rate_metric": "NRMSE on equal-weight physical 10 cm nodes, at final-test midpoint; conditional reconstruction",
    "support": "training pooled exposure >=1 second; sparse: (0,1); unsupported: 0",
    "state_metric": "single descriptive label permutation chosen from training truth, never supplied to fit/selection",
    "uncertainty": "Student t 95% intervals across six independent recordings; bins are not replicates",
    "pending_competitors": [
        "continuous drift",
        "local field change",
        "directional learning",
        "switching plus drift",
    ],
    "field_uncertainty": "unavailable: MAP fields, conditional state uncertainty only",
    "held_out_neuron_score": "offline conditional sequence log p(odd neurons | even neurons); exact joint minus conditioning log evidence, normalized per target entry",
    "ambiguity_tolerance_nats": 1.0,
}


def peak_rss_mb():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / (1024**2 if sys.platform == "darwin" else 1024)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def provenance():
    files = [
        "src/state_space_practice/multi_map_place_field.py",
        "src/state_space_practice/utils.py",
        "src/state_space_practice/simulate/multi_map.py",
        "notebooks/multi_map_place_field_validation.py",
        "src/state_space_practice/graph_place_field.py",
        "src/state_space_practice/simulate/multi_map_evaluation.py",
        "src/state_space_practice/em_driver.py",
        "src/state_space_practice/switching_point_process.py",
        "src/state_space_practice/tests/oracles.py",
    ]
    return {
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "source_sha256": {
            p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in files
        },
        "python": sys.version,
        "jax": jax.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "devices": [str(d) for d in jax.devices()],
        "precision": "float64",
        "thread_topology_limit": os.environ["LOKY_MAX_CPU_COUNT"],
        "memory": "process-wide high-water host RSS, includes compilation; per-fit values are cumulative",
    }


def stats(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"n": 0, "mean": None, "ci95": None}
    mean = float(values.mean())
    half = (
        float(
            student_t.ppf(0.975, len(values) - 1)
            * values.std(ddof=1)
            / np.sqrt(len(values))
        )
        if len(values) > 1
        else None
    )
    return {
        "n": len(values),
        "mean": mean,
        "ci95": None if half is None else [mean - half, mean + half],
    }


def binomial_interval(successes, total):
    """Exact interval on a recording-level proportion, including zero errors."""
    if total == 0:
        return None
    lower = (
        float(beta.ppf(0.025, successes, total - successes + 1)) if successes else 0.0
    )
    upper = (
        float(beta.ppf(0.975, successes + 1, total - successes))
        if successes < total
        else 1.0
    )
    return [lower, upper]


def fit_observations(z, y, dt, penalty, k, seed):
    """This boundary has no scenario configuration or evaluator truth."""
    start = time.perf_counter()
    model = MultiMapPlaceFieldModel(
        k,
        dt,
        penalty=penalty,
        seed=seed,
        init_window_bins=PROTOCOL["initial_window_bins"],
        batch_size=256,
        neuron_batch_size=8,
    )
    model.fit(
        z,
        y,
        max_iter=PROTOCOL["max_em_iterations"],
        tol=PROTOCOL["em_tolerance"],
        max_newton_iter=PROTOCOL["max_newton_iterations"],
    )
    elapsed = time.perf_counter() - start
    return model, {
        "k": k,
        "init_seed": seed,
        "runtime_seconds": elapsed,
        "converged": model.converged_,
        "em_iterations": len(model.log_likelihood_history_) - 1,
        "objective": model.log_likelihood_history_[-1],
        "log_likelihood": model.log_likelihood_,
        "objective_min_increment": float(np.min(np.diff(model.log_likelihood_history_)))
        if len(model.log_likelihood_history_) > 1
        else None,
        "glm_converged_fraction": float(np.mean(model.glm_converged_)),
        "glm_stalled_solves": int(np.sum(model.glm_stalled_)),
        "process_peak_rss_mb_after_fit": peak_rss_mb(),
        "failure": None,
    }


def predictive_segments(model, z, y, train_end, val_end):
    # A chronological split is an internal boundary, never a new visit.
    val_pi = model.filtered_map_prob_[-1] @ model.transition_matrix_
    val_ll = per_map_log_likelihoods(
        z[train_end:val_end], y[train_end:val_end], model.weights_, model.dt
    )
    val_filtered, val_score = hmm_filter(val_pi, model.transition_matrix_, val_ll)
    test_pi = val_filtered[-1] @ model.transition_matrix_
    posterior = model.predict_map_posterior(
        z[val_end:], y[val_end:], initial_probs=test_pi
    )
    return float(val_score), float(posterior.log_likelihood), posterior


def evaluator_metrics(session, model, posterior, train_end, val_end):
    """Truth is used after fits and selection, only for descriptive recovery."""
    nt, nn = session.observations.spikes.shape
    truth = session.truth
    train_nodes = session.observations.node_ids[:train_end]
    exposure = (
        np.bincount(train_nodes, minlength=session.geometry.env.n_bins) * model.dt
    )
    test_mid = (val_end + nt) // 2
    relative_mid = test_mid - val_end
    predicted_grid = np.asarray(model.predict_rate_map(session.geometry.basis.eigvecs))
    # Conditional reconstruction at a fixed physical/time grid. It uses test
    # neural observations to infer state; never called forward predictive rates.
    map_prob = np.asarray(posterior.smoothed_prob[relative_mid])
    reconstructed = np.einsum("gnk,k->gn", predicted_grid, map_prob)
    true_grid = truth.grid_rates_at(test_mid)

    def nrmse(mask):
        if not np.any(mask):
            return None
        return rate_nrmse(reconstructed, true_grid, support=mask)

    output = {
        "rate_nrmse_supported": nrmse(exposure >= 1.0),
        "rate_nrmse_sparse": nrmse((exposure > 0) & (exposure < 1.0)),
        "rate_nrmse_unsupported": nrmse(exposure == 0),
        "test_state_entropy": float(
            np.mean(
                -np.sum(
                    np.asarray(posterior.smoothed_prob)
                    * np.log(np.maximum(np.asarray(posterior.smoothed_prob), 1e-300)),
                    axis=1,
                )
            )
        ),
        "train_map_occupancy": np.asarray(model.smoothed_map_prob_.mean(0)).tolist(),
        "train_map_exposure_seconds": np.stack(
            [
                np.bincount(
                    train_nodes,
                    weights=np.asarray(model.smoothed_map_prob_[:, k]) * model.dt,
                    minlength=len(exposure),
                )
                for k in range(model.n_maps)
            ],
            axis=1,
        ).tolist(),
        "rate_map_relative_separation": None
        if model.n_maps == 1
        else float(
            np.sqrt(
                np.mean((predicted_grid[:, :, 0] - predicted_grid[:, :, 1]) ** 2)
                / np.mean(predicted_grid**2)
            )
        ),
        "state_accuracy": None,
        "training_state_accuracy": None,
        "return_accuracy": None,
        "conditioning_neuron_return_accuracy": None,
        "conditional_state_brier": None,
        "validation_switch_precision": None,
        "validation_switch_recall": None,
        "validation_switch_timing_error_bins": None,
        "validation_state_accuracy": None,
        "true_shared_state_defined": truth.states is not None,
        "true_number_of_maps": 1
        if session.config.scenario == "stable_coverage"
        else 2
        if session.config.scenario == "aba"
        else None,
    }
    # Target neurons do not determine the state assignment in this diagnostic.
    # The log ratio integrates paths exactly. It conditions on the entire even-
    # neuron test sequence, and therefore is explicitly an offline conditional
    # prediction, separate from the causal all-neuron prequential score.
    obs = session.observations
    cond_indices = np.arange(0, nn, 2)
    cond_model = MultiMapPlaceFieldModel.from_parameters(
        model.weights_[cond_indices],
        model.transition_matrix_,
        model.init_map_prob_,
        model.dt,
    )
    val_pi = model.filtered_map_prob_[-1] @ model.transition_matrix_
    val_post = model.predict_map_posterior(
        obs.design_matrix[train_end:val_end],
        obs.spikes[train_end:val_end],
        initial_probs=val_pi,
    )
    test_pi = val_post.filtered_prob[-1] @ model.transition_matrix_
    cond_post = cond_model.predict_map_posterior(
        obs.design_matrix[val_end:],
        obs.spikes[val_end:, cond_indices],
        initial_probs=test_pi,
    )
    output["held_out_neuron_conditional_nats_per_entry"] = float(
        posterior.log_likelihood - cond_post.log_likelihood
    ) / ((nt - val_end) * (nn - len(cond_indices)))
    controls = field_negative_control(reconstructed, true_grid, support=exposure >= 1.0)
    wrong_score = model.score(
        obs.design_matrix[val_end:], obs.spikes[val_end:, ::-1], initial_probs=test_pi
    )
    controls["neuron_reassigned_predictive_nats_per_entry"] = wrong_score / (
        (nt - val_end) * nn
    )
    controls["neuron_reassigned_predictive_score_change"] = float(
        wrong_score - posterior.log_likelihood
    ) / ((nt - val_end) * nn)
    output["negative_controls"] = controls
    # Explicit oracle: projection using true rates is a representation diagnostic,
    # not an initialization, score, competitor fit or model selection input.
    phi = session.geometry.basis.eigvecs
    oracle_grid = np.exp(phi @ np.linalg.lstsq(phi, np.log(true_grid), rcond=None)[0])
    output["oracle_log_rate_projection_nrmse"] = float(
        np.sqrt(np.mean((oracle_grid - true_grid) ** 2) / np.mean(true_grid**2))
    )
    if truth.states is not None:
        labels = np.arange(model.n_maps)
        if model.n_maps == 2:
            labels = (
                np.array([0, 1])
                if np.mean(
                    np.argmax(model.smoothed_map_prob_, axis=1)
                    == truth.states[:train_end]
                )
                >= np.mean(
                    1 - np.argmax(model.smoothed_map_prob_, axis=1)
                    == truth.states[:train_end]
                )
                else np.array([1, 0])
            )
        predicted_labels = labels[np.argmax(posterior.smoothed_prob, axis=1)]
        output["training_state_accuracy"] = float(
            np.mean(
                labels[np.argmax(model.smoothed_map_prob_, axis=1)]
                == truth.states[:train_end]
            )
        )
        output["state_accuracy"] = float(
            np.mean(predicted_labels == truth.states[val_end:])
        )
        probabilities_one = np.asarray(posterior.smoothed_prob)[:, labels == 1].sum(1)
        output["conditional_state_brier"] = float(
            np.mean((probabilities_one - truth.states[val_end:]) ** 2)
        )
        if model.n_maps == 2 and session.config.scenario == "aba":
            output["negative_controls"]["state_probability_inversion"] = (
                state_negative_control(probabilities_one, truth.states[val_end:])
            )
        if session.config.scenario == "aba" and model.n_maps == 2:
            output["return_accuracy"] = float(np.mean(predicted_labels == 0))
            output["conditioning_neuron_return_accuracy"] = float(
                np.mean(labels[np.argmax(cond_post.smoothed_prob, axis=1)] == 0)
            )
            val_pi = model.filtered_map_prob_[-1] @ model.transition_matrix_
            validation = model.predict_map_posterior(
                session.observations.design_matrix[train_end:val_end],
                session.observations.spikes[train_end:val_end],
                initial_probs=val_pi,
            )
            val_path = labels[np.argmax(validation.smoothed_prob, axis=1)]
            output["validation_state_accuracy"] = float(
                np.mean(val_path == truth.states[train_end:val_end])
            )
            planted = np.flatnonzero(np.diff(truth.states[train_end:val_end]))
            detected = np.flatnonzero(np.diff(val_path))
            tol = PROTOCOL["event_matching_tolerance_bins"]
            unmatched = list(detected)
            errors = []
            for event in planted:
                if unmatched:
                    candidate = min(unmatched, key=lambda x: abs(x - event))
                    if abs(candidate - event) <= tol:
                        unmatched.remove(candidate)
                        errors.append(abs(candidate - event))
            output["validation_switch_precision"] = (
                len(errors) / len(detected) if len(detected) else None
            )
            output["validation_switch_recall"] = (
                len(errors) / len(planted) if len(planted) else None
            )
            output["validation_switch_timing_error_bins"] = (
                float(np.mean(errors)) if errors else None
            )
            # Grid recovery for both maps on shared training support, label aligned.
            if model.n_maps == 2:
                ordered = predicted_grid[:, :, np.argsort(labels)]
                map_exposures = np.stack(
                    [
                        np.bincount(
                            train_nodes[truth.states[:train_end] == k],
                            minlength=len(exposure),
                        )
                        * model.dt
                        for k in range(2)
                    ],
                    axis=1,
                )
                common = np.all(map_exposures >= 1.0, axis=1)
                output["shared_support_map_rate_nrmse"] = (
                    float(
                        np.sqrt(
                            np.mean((ordered[common] - truth.base_rates[common]) ** 2)
                            / np.mean(truth.base_rates[common] ** 2)
                        )
                    )
                    if np.any(common)
                    else None
                )
                output["shared_support_grid_nodes"] = int(np.sum(common))
    return output


def run_stage(stage, penalty_scale):
    seeds = PROTOCOL[f"{stage}_seeds"]
    geom = make_complex_geometry(PROTOCOL["rank"])
    penalty = penalty_scale * np.eye(PROTOCOL["rank"]) + 0.5 * np.diag(
        geom.basis.eigvals
    )
    rows = []
    for scenario in SCENARIOS:
        for seed in seeds:
            config = ScenarioConfig(
                scenario=scenario,
                seed=seed,
                n_neurons=PROTOCOL["n_neurons"],
                n_time=PROTOCOL["n_time"],
                rank=PROTOCOL["rank"],
            )
            generation_start = time.perf_counter()
            session = simulate_multi_map_session(config, geometry=geom)
            generation_seconds = time.perf_counter() - generation_start
            obs = session.observations
            path = DATA / f"{stage}_{scenario}_{seed}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                path,
                design_matrix=obs.design_matrix,
                spikes=obs.spikes,
                position=obs.position,
                time=obs.time,
                node_ids=obs.node_ids,
                dt=obs.dt,
            )
            truth_path = path.with_name(path.stem + "_truth.npz")
            np.savez_compressed(
                truth_path,
                base_rates=session.truth.base_rates,
                mixing=session.truth.mixing,
                states=np.array([])
                if session.truth.states is None
                else session.truth.states,
                local_event_bins=np.array([])
                if session.truth.local_event_bins is None
                else session.truth.local_event_bins,
            )
            # Fit every arm to exactly the saved, reloaded observed arrays.
            with np.load(path) as recording:
                z, y, dt = (
                    recording["design_matrix"],
                    recording["spikes"],
                    float(recording["dt"]),
                )
            train_end, val_end = [int(len(z) * f) for f in PROTOCOL["split_fractions"]]
            candidates = {1: [], 2: []}
            fits = []
            for k in (1, 2):
                for init in (
                    PROTOCOL["initialization_seeds"][:1]
                    if k == 1
                    else PROTOCOL["initialization_seeds"]
                ):
                    try:
                        model, fit = fit_observations(
                            z[:train_end], y[:train_end], dt, penalty, k, init
                        )
                        validation_score, test_score, posterior = predictive_segments(
                            model, z, y, train_end, val_end
                        )
                        fit.update(
                            validation_nats_per_entry=validation_score
                            / ((val_end - train_end) * y.shape[1]),
                            test_nats_per_entry=test_score
                            / ((len(z) - val_end) * y.shape[1]),
                        )
                        candidates[k].append((model, fit, posterior))
                    except Exception as exc:
                        fit = {
                            "k": k,
                            "init_seed": init,
                            "failure": f"{type(exc).__name__}: {exc}",
                        }
                    fits.append(fit)
            summary = {}
            for k in (1, 2):
                if candidates[k]:
                    model, fit, posterior = max(
                        candidates[k], key=lambda x: x[1]["objective"]
                    )
                    metrics = evaluator_metrics(
                        session, model, posterior, train_end, val_end
                    )
                    summary[str(k)] = {
                        **fit,
                        **metrics,
                        "initialization_objective_range": float(
                            np.ptp([x[1]["objective"] for x in candidates[k]])
                        ),
                        "initialization_test_score_range": float(
                            np.ptp([x[1]["test_nats_per_entry"] for x in candidates[k]])
                        ),
                    }
            selected_k = (
                max(summary, key=lambda k: summary[k]["validation_nats_per_entry"])
                if summary
                else None
            )
            row = {
                "scenario": scenario,
                "seed": seed,
                "stage": stage,
                "config": asdict(config),
                "penalty_scale": penalty_scale,
                "selected_k_validation": int(selected_k) if selected_k else None,
                "validation_k_ambiguous": abs(
                    summary["2"]["validation_nats_per_entry"]
                    - summary["1"]["validation_nats_per_entry"]
                )
                * ((val_end - train_end) * y.shape[1])
                <= PROTOCOL["ambiguity_tolerance_nats"]
                if len(summary) == 2
                else True,
                "generation_seconds": generation_seconds,
                "observations_sha256": hashlib.sha256(
                    z.tobytes() + y.tobytes()
                ).hexdigest(),
                "observation_file": str(path.relative_to(ROOT)),
                "observation_file_bytes": path.stat().st_size,
                "support": session_manifest(session),
                "fits": fits,
                "models": summary,
            }
            rows.append(row)
            print(
                json.dumps(
                    {
                        "stage": stage,
                        "scenario": scenario,
                        "seed": seed,
                        "selected_k": selected_k,
                        "scores": {
                            k: round(m["test_nats_per_entry"], 5)
                            for k, m in summary.items()
                        },
                        "fit_seconds": round(
                            sum(f.get("runtime_seconds", 0) for f in fits), 2
                        ),
                    }
                ),
                flush=True,
            )
    return rows


def summarize(rows):
    out = {}
    for scenario in SCENARIOS:
        selected = [r for r in rows if r["scenario"] == scenario]
        pairs = [r for r in selected if "1" in r["models"] and "2" in r["models"]]
        keys = (
            "rate_nrmse_supported",
            "rate_nrmse_unsupported",
            "return_accuracy",
            "conditional_state_brier",
            "shared_support_map_rate_nrmse",
            "test_state_entropy",
            "runtime_seconds",
            "initialization_test_score_range",
            "held_out_neuron_conditional_nats_per_entry",
            "conditioning_neuron_return_accuracy",
            "training_state_accuracy",
            "validation_state_accuracy",
        )
        out[scenario] = {
            "recordings": len(selected),
            "failed_fits": sum(
                f["failure"] is not None for r in selected for f in r["fits"]
            ),
            "nonconverged_fits": sum(
                not f.get("converged", False)
                for r in selected
                for f in r["fits"]
                if f["failure"] is None
            ),
            "validation_selected_k2": sum(
                r["selected_k_validation"] == 2 for r in selected
            ),
            "validation_k2_selection_probability_ci95": binomial_interval(
                sum(r["selected_k_validation"] == 2 for r in selected), len(selected)
            ),
            "return_sessions_perfect_ci95": binomial_interval(
                sum(
                    r["models"].get("2", {}).get("return_accuracy") == 1.0
                    for r in selected
                ),
                len(selected),
            )
            if scenario == "aba"
            else None,
            "validation_k_ambiguous": sum(
                r["validation_k_ambiguous"] for r in selected
            ),
            "paired_test_k2_minus_k1_nats_per_entry": stats(
                [
                    r["models"]["2"]["test_nats_per_entry"]
                    - r["models"]["1"]["test_nats_per_entry"]
                    for r in pairs
                ]
            ),
            "models": {
                str(k): {
                    metric: stats(
                        [
                            r["models"][str(k)][metric]
                            for r in selected
                            if str(k) in r["models"]
                            and r["models"][str(k)].get(metric) is not None
                        ]
                    )
                    for metric in keys
                }
                for k in (1, 2)
            },
            "negative_controls": {
                str(k): {
                    "degraded_rate_recordings": sum(
                        r["models"][str(k)]["negative_controls"][
                            "neuron_reassigned_rate_nrmse"
                        ]
                        > r["models"][str(k)]["rate_nrmse_supported"]
                        for r in selected
                        if str(k) in r["models"]
                    ),
                    "degraded_score_recordings": sum(
                        r["models"][str(k)]["negative_controls"][
                            "neuron_reassigned_predictive_score_change"
                        ]
                        < 0
                        for r in selected
                        if str(k) in r["models"]
                    ),
                    "reassigned_rate_nrmse": stats(
                        [
                            r["models"][str(k)]["negative_controls"][
                                "neuron_reassigned_rate_nrmse"
                            ]
                            for r in selected
                            if str(k) in r["models"]
                        ]
                    ),
                    "reassigned_score_change_nats_per_entry": stats(
                        [
                            r["models"][str(k)]["negative_controls"][
                                "neuron_reassigned_predictive_score_change"
                            ]
                            for r in selected
                            if str(k) in r["models"]
                        ]
                    ),
                }
                for k in (1, 2)
            },
            "mechanism_discrimination": "pending matched drift/local/directional comparators",
        }
    return out


def profile_worker(neurons, output):
    """An isolated process for each size, bounded working arrays, sync timings."""
    rng = np.random.default_rng(7)
    nt, nb, nk, ng = 2048, 32, 2, 64
    grid = jnp.asarray(rng.normal(size=(ng, nb)) * 0.2).at[:, 0].set(1.0)
    indices = jnp.asarray(rng.integers(ng, size=nt))
    z = grid[indices]
    y = jnp.asarray(rng.poisson(0.05, size=(nt, neurons)), dtype=float)
    w = (
        jnp.asarray(rng.normal(scale=0.05, size=(neurons, nb, nk)))
        .at[:, 0, :]
        .set(jnp.array([1.0, 1.1]))
    )
    gamma = jnp.full((nt, nk), 1 / nk)
    p = jnp.eye(nb)
    results = {}
    fixed_reference = None
    for name, fn, args, kwargs in (
        (
            "likelihood",
            per_map_log_likelihoods,
            (z, y, w, 0.02),
            dict(batch_size=128, neuron_batch_size=32),
        ),
        (
            "indexed_likelihood",
            indexed_per_map_log_likelihoods,
            (grid, indices, y, w, 0.02),
            dict(batch_size=128, neuron_batch_size=32),
        ),
        (
            "glm_5_steps",
            update_map_weights,
            (z, y, gamma, p, w, 0.02),
            dict(max_iter=5, neuron_batch_size=8),
        ),
    ):
        start = time.perf_counter()
        executable = fn.lower(*args, **kwargs).compile()
        compilation = time.perf_counter() - start
        elapsed = []
        for _ in range(5):
            start = time.perf_counter()
            result = executable(*args)
            jax.block_until_ready(result)
            elapsed.append(time.perf_counter() - start)
        memory = executable.memory_analysis()
        results[name] = {
            "compile_seconds": compilation,
            "execution_seconds": elapsed,
            "median_execution_seconds": float(np.median(elapsed)),
            "min_execution_seconds": float(np.min(elapsed)),
            "max_execution_seconds": float(np.max(elapsed)),
            "input_array_dtypes": [str(x.dtype) for x in args if hasattr(x, "dtype")],
            "output_array_dtypes": [
                str(x.dtype) for x in jax.tree_util.tree_leaves(result)
            ],
            "compiled_memory_bytes": {
                field: getattr(memory, field)
                for field in (
                    "argument_size_in_bytes",
                    "output_size_in_bytes",
                    "temp_size_in_bytes",
                    "alias_size_in_bytes",
                )
            },
            "process_peak_rss_mb": peak_rss_mb(),
            "batch_settings": kwargs,
        }
        if name in ("likelihood", "indexed_likelihood"):
            if fixed_reference is None:
                fixed_reference = np.asarray(result)
            discrepancy = float(np.max(np.abs(np.asarray(result) - fixed_reference)))
            results[name]["max_absolute_error_against_dense"] = discrepancy
            np.testing.assert_allclose(result, fixed_reference, atol=1e-10, rtol=1e-12)
        if name == "glm_5_steps":
            results[name]["converged_fraction"] = float(np.mean(result.converged))
            results[name]["stalled_solves"] = int(np.sum(result.stalled))
    write_json(
        output,
        {
            "dimensions": {"T": nt, "N": neurons, "B": nb, "K": nk, "G": ng},
            "precision": "float64",
            "backend": jax.default_backend(),
            "device": str(jax.devices()[0]),
            "provenance": provenance(),
            "operations": results,
            "gpu_24gb": "unmeasured",
            "a100": "unmeasured",
            "scope": "microbenchmark; dense inputs; not full chronic fitting",
        },
    )


def basis_profile_worker(output):
    """Large physical grid setup with an independent analytic spectrum."""
    from neurospatial import Environment
    from state_space_practice.graph_place_field import (
        build_graph_basis,
        build_graph_laplacian,
    )

    edge = 100
    started = time.perf_counter()
    env = Environment.from_grid_mask(
        np.ones((edge, edge), dtype=bool),
        (np.arange(edge + 1, dtype=float), np.arange(edge + 1, dtype=float)),
        connect_diagonal_neighbors=False,
    )
    geometry_seconds = time.perf_counter() - started
    started = time.perf_counter()
    basis = build_graph_basis(env, rank=64)
    first_seconds = time.perf_counter() - started
    warm = []
    for _ in range(5):
        started = time.perf_counter()
        build_graph_basis(env, rank=64)
        warm.append(time.perf_counter() - started)
    values = 2 - 2 * np.cos(np.pi * np.arange(edge) / edge)
    expected = np.sort((values[:, None] + values[None, :]).ravel())[:64]
    spectrum_error = float(np.max(np.abs(basis.eigvals - expected)))
    laplacian = build_graph_laplacian(env)
    residual = float(
        np.max(np.abs(laplacian @ basis.eigvecs - basis.eigvecs * basis.eigvals))
    )
    orthogonality = float(np.max(np.abs(basis.eigvecs.T @ basis.eigvecs - np.eye(64))))
    assert spectrum_error < 1e-10 and residual < 1e-10 and orthogonality < 1e-10
    write_json(
        output,
        {
            "provenance": provenance(),
            "dimensions": {"G": env.n_bins, "B": 64},
            "geometry": "100 by 100 face-adjacent grid, 1 physical unit spacing",
            "geometry_seconds": geometry_seconds,
            "first_basis_seconds": first_seconds,
            "warm_cache_seconds": warm,
            "median_warm_cache_seconds": float(np.median(warm)),
            "basis_bytes": basis.eigvecs.nbytes + basis.eigvals.nbytes,
            "full_eigenvector_bytes_arithmetic_estimate": 8 * env.n_bins**2,
            "process_peak_rss_mb": peak_rss_mb(),
            "eigenvalue_max_absolute_error": spectrum_error,
            "eigenvector_residual_max_absolute": residual,
            "orthogonality_max_absolute_error": orthogonality,
            "backend": "scipy CPU sparse shift-invert",
            "gpu_24gb": "unmeasured",
            "a100": "unmeasured",
            "scope": "basis construction only; no chronic fitting or representation recovery claim",
        },
    )


def numerical_reference():
    """Small independent NumPy/SciPy checks, also enforced by pytest."""
    from scipy.optimize import minimize
    from state_space_practice.tests.oracles import enumerate_hmm_posterior
    from state_space_practice.utils import hmm_forward_backward
    from state_space_practice.multi_map_place_field import (
        weighted_poisson_objective,
        weighted_poisson_derivatives,
    )

    rng = np.random.default_rng(10)
    hmm_errors = {}
    for stacked in (False, True):
        pi = np.array([0.7, 0.0, 0.3])
        transition = rng.dirichlet(np.ones(3), size=(5, 3) if stacked else 3)
        transition[..., 0, 2] = 0
        transition /= transition.sum(-1, keepdims=True)
        ll = rng.normal(size=(6, 3))
        ref = enumerate_hmm_posterior(pi, transition, ll)
        got = hmm_forward_backward(pi, transition, ll)
        errors = {
            name: float(np.max(np.abs(np.asarray(getattr(got, name)) - ref[name])))
            for name in got._fields
        }
        assert max(errors.values()) < 1e-10
        hmm_errors["stacked" if stacked else "constant"] = errors
    z = np.c_[np.ones(90), rng.normal(size=(90, 2))]
    dt = 0.15
    y = rng.poisson(np.exp(z @ np.array([1.5, 0.2, -0.4])) * dt).astype(float)
    penalty = np.diag([0.1, 0.8, 0.5])

    def objective(w):
        eta = z @ w + np.log(dt)
        return np.sum(np.exp(eta) - y * eta) + 0.5 * w @ penalty @ w

    def gradient(w):
        return z.T @ (np.exp(z @ w) * dt - y) + penalty @ w

    ref = minimize(
        objective, np.zeros(3), jac=gradient, method="BFGS", options={"gtol": 1e-9}
    )
    model = MultiMapPlaceFieldModel(1, dt, penalty=penalty).fit(
        z, y[:, None], max_iter=3
    )
    weight_error = float(np.max(np.abs(model.weights_[0, :, 0] - ref.x)))
    assert weight_error < 1e-6
    derivative_errors = {}
    for eta in (0.0, 40.0, -800.0):
        w = np.array([eta, 0.1, -0.1])
        gamma = rng.uniform(size=len(z))
        gamma[::7] = 0.0
        expected_gradient = z.T @ (gamma * (np.exp(z @ w) * dt - y)) + penalty @ w
        expected_hessian = z.T @ ((gamma * np.exp(z @ w) * dt)[:, None] * z) + penalty
        g, h = weighted_poisson_derivatives(w, z, y, gamma, penalty, dt)
        autog = jax.grad(weighted_poisson_objective)(w, z, y, gamma, penalty, dt)
        autoh = jax.hessian(weighted_poisson_objective)(w, z, y, gamma, penalty, dt)
        derivative_errors[str(eta)] = {
            "analytic_gradient_scaled_error": float(
                np.max(
                    np.abs(g - expected_gradient)
                    / np.maximum(1.0, np.abs(expected_gradient))
                )
            ),
            "analytic_curvature_scaled_error": float(
                np.max(
                    np.abs(h - expected_hessian)
                    / np.maximum(1.0, np.abs(expected_hessian))
                )
            ),
            "autodiff_gradient_scaled_error": float(
                np.max(
                    np.abs(autog - expected_gradient)
                    / np.maximum(1.0, np.abs(expected_gradient))
                )
            ),
            "autodiff_curvature_scaled_error": float(
                np.max(
                    np.abs(autoh - expected_hessian)
                    / np.maximum(1.0, np.abs(expected_hessian))
                )
            ),
        }
        assert max(derivative_errors[str(eta)].values()) < 1e-10
    write_json(
        REPORT / "numerical_reference.json",
        {
            "provenance": provenance(),
            "hmm_max_absolute_errors": hmm_errors,
            "k1_scipy_weight_max_absolute_error": weight_error,
            "scipy_gradient_max_absolute": float(np.max(np.abs(gradient(ref.x)))),
            "glm_derivative_errors": derivative_errors,
            "extreme_log_rates": [0, 40, -800],
            "objective": "exact unclipped Poisson; overflow trials rejected; no legacy tail parity claim",
        },
    )


def plot_summary(summary, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for i, scenario in enumerate(SCENARIOS):
        pairs = [r for r in rows if r["scenario"] == scenario and len(r["models"]) == 2]
        values = [
            r["models"]["2"]["test_nats_per_entry"]
            - r["models"]["1"]["test_nats_per_entry"]
            for r in pairs
        ]
        axes[0].scatter(np.full(len(values), i), values, s=22)
        s = summary[scenario]["paired_test_k2_minus_k1_nats_per_entry"]
        if s["ci95"]:
            axes[0].plot([i, i], s["ci95"], color="black")
            axes[0].scatter(i, s["mean"], marker="_", color="black", s=160)
        for k, offset in ((1, -0.12), (2, 0.12)):
            values = [r["models"][str(k)]["rate_nrmse_supported"] for r in pairs]
            axes[1].scatter(
                np.full(len(values), i + offset),
                values,
                s=22,
                color="tab:blue" if k == 1 else "tab:orange",
                label=f"K={k}" if i == 0 else None,
            )
    axes[0].axhline(0, color="black", lw=0.5)
    labels = [s.replace("_", "\n") for s in SCENARIOS]
    axes[0].set(
        xticks=range(4),
        xticklabels=labels,
        ylabel="Test score K=2 minus K=1 (nats/entry)",
        title="Six independent recordings; mean and 95% t interval",
    )
    axes[1].set(
        xticks=range(4),
        xticklabels=labels,
        ylabel="Supported grid rate NRMSE",
        title="Conditional reconstruction at final-test midpoint",
    )
    axes[1].legend()
    fig.savefig(REPORT / "comparison.svg")
    svg = REPORT / "comparison.svg"
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
    )
    fig.savefig(DATA / "comparison.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["reference", "development", "evaluation", "profile", "all"],
        default="all",
    )
    parser.add_argument("--profile-worker", type=int)
    parser.add_argument("--basis-worker", action="store_true")
    parser.add_argument("--worker-output", type=Path)
    args = parser.parse_args()
    if args.profile_worker:
        profile_worker(args.profile_worker, args.worker_output)
        return
    if args.basis_worker:
        basis_profile_worker(args.worker_output)
        return
    REPORT.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    if args.stage in ("reference", "all"):
        numerical_reference()
    if args.stage in ("all", "development"):
        development = []
        for penalty in PROTOCOL["penalty_candidates"]:
            development.extend(run_stage("development", penalty))
        criterion = {
            str(p): float(
                np.mean(
                    [
                        r["models"][str(r["selected_k_validation"])][
                            "validation_nats_per_entry"
                        ]
                        for r in development
                        if r["penalty_scale"] == p
                        and r["selected_k_validation"] is not None
                    ]
                )
            )
            for p in PROTOCOL["penalty_candidates"]
        }
        chosen = float(max(criterion, key=criterion.get))
        write_json(
            REPORT / "development.json",
            {
                "protocol": PROTOCOL,
                "provenance": provenance(),
                "records": development,
                "validation_penalty_criterion": criterion,
                "frozen_penalty_scale": chosen,
            },
        )
    if args.stage in ("all", "evaluation"):
        development = json.loads((REPORT / "development.json").read_text())
        rows = run_stage("evaluation", development["frozen_penalty_scale"])
        summary = summarize(rows)
        write_json(
            REPORT / "evaluation.json",
            {
                "protocol": PROTOCOL,
                "provenance": provenance(),
                "frozen_penalty_scale": development["frozen_penalty_scale"],
                "records": rows,
                "summary": summary,
                "process_peak_rss_mb": peak_rss_mb(),
                "stage_total_seconds": time.perf_counter() - start,
            },
        )
        plot_summary(summary, rows)
    if args.stage in ("all", "profile"):
        for nn in (1000, 3000):
            target = REPORT / f"profile_{nn}.json"
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--profile-worker",
                    str(nn),
                    "--worker-output",
                    str(target),
                ],
                check=True,
                cwd=ROOT,
            )
            print(f"Profile {nn} saved", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--basis-worker",
                "--worker-output",
                str(REPORT / "profile_basis_10000.json"),
            ],
            check=True,
            cwd=ROOT,
        )


if __name__ == "__main__":
    main()
