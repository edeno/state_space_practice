# %%
"""Reproducible directional-field comparison with separate development/evaluation.

Run ``uv run --no-sync python notebooks/multi_map_directional_validation.py --stage all``.
Raw measured arrays and separate truth live under gitignored output/. Compact
reports retain every start/failure, training-only support, fixed label alignment,
and the uncertainty of recording-level false extra-map calls.
"""

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/ssp-mpl")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
import jax

jax.config.update("jax_enable_x64", True)
import numpy as np
import scipy
from scipy.stats import beta, t as student_t

from state_space_practice.multi_map_place_field import (
    BidirectionalDesign,
    directional_support,
    fit_over_n_maps,
    select_n_maps,
)
from state_space_practice.simulate.directional_multi_map import (
    DIRECTIONAL_SCENARIOS,
    DirectionalScenarioConfig,
    simulate_directional_multi_map_session,
)
from state_space_practice.simulate.multi_map_evaluation import rate_nrmse
from state_space_practice.utils import find_permutation

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/validation/multi-map-place-fields/directional-fields"
DATA = ROOT / "output/multi-map-place-fields/directional-fields"
PROTOCOL = {
    "version": 2,
    "development_seeds": [700, 701],
    "evaluation_seeds": list(range(710, 716)),
    "regimes": {
        "reference": {"field_width_cm": 12.0, "seeds": list(range(710, 716))},
        "held-out-width8": {"field_width_cm": 8.0, "seeds": list(range(720, 726))},
    },
    "scenarios": list(DIRECTIONAL_SCENARIOS),
    "n_maps_grid": [1, 2],
    "direction_penalty_candidates": [1.0, 4.0],
    "initialization_seeds": [11, 22, 33],
    "initial_window_bins": 480,
    "max_em_iterations": 40,
    "em_tolerance": 1e-7,
    "penalty": "shared=0.1*I+0.5*D2.T@D2; contrast=multiplier*shared, separate blocks",
    "selection": "starts by training MAP objective; K by validation evidence with smallest-K tolerance",
    "boundary": "carry training/validation filtered probability through learned transition, never reset within recording",
    "support": "training only; >=1 confident second and >=2 observed traversals with probability>=0.8",
    "direction_confounded_fraction": 0.95,
    "direction_measurement": "instantaneous signed travel velocity available at current bin; not heading or destination; idealized turnarounds",
    "minimum_speed_cm_per_second": 2.0,
    "tracking_quality": "all observed bins valid in these idealized scenarios; position-derived fallback is tested separately",
    "labels": "one descriptive permutation from training truth; never used by fitting/K selection",
    "calibration": "direction shrinkage by development validation score; smallest tolerance covering stable-development score gaps, minimum1nat",
    "limits": "pilot6independentrecordings/scenario/regime, staticMAPfields, no field uncertainty, bidirectional reference only",
}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def artifact(path):
    return {
        "path": str(path.relative_to(ROOT)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
    }


def provenance():
    files = [
        "src/state_space_practice/multi_map_place_field.py",
        "src/state_space_practice/simulate/directional_multi_map.py",
        "src/state_space_practice/simulate/multi_map_evaluation.py",
        "src/state_space_practice/utils.py",
        "notebooks/multi_map_directional_validation.py",
    ]
    return {
        "source_sha256": {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in files
        },
        "jax": jax.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "devices": [str(d) for d in jax.devices()],
        "dtype": "float64",
    }


def spatial_penalty(n_basis):
    difference = np.diff(np.eye(n_basis), n=2, axis=0)
    return 0.1 * np.eye(n_basis) + 0.5 * difference.T @ difference


def fit_arm(session, directional, multiplier):
    """Only measured inputs are passed to fitting and start selection."""
    o = session.observations
    adapter = BidirectionalDesign(
        o.design_matrix.shape[1], o.orientation, ("west", "east")
    )
    design = (
        np.asarray(adapter.transform(o.design_matrix, o.direction))
        if directional
        else o.design_matrix
    )
    shared = spatial_penalty(o.design_matrix.shape[1])
    penalty = adapter.penalty(shared, multiplier * shared) if directional else shared
    fits, models = [], {}
    for k in PROTOCOL["n_maps_grid"]:
        starts, candidates = [], []
        seeds = (
            PROTOCOL["initialization_seeds"]
            if k > 1
            else PROTOCOL["initialization_seeds"][:1]
        )
        for seed in seeds:
            start = time.perf_counter()
            try:
                row = fit_over_n_maps(
                    design[: session.train_end],
                    o.spikes[: session.train_end],
                    o.dt,
                    [k],
                    initialization_seeds=[seed],
                    penalty=penalty,
                    init_window_bins=PROTOCOL["initial_window_bins"],
                    fit_kwargs={
                        "max_iter": PROTOCOL["max_em_iterations"],
                        "tol": PROTOCOL["em_tolerance"],
                    },
                )[0]
                model = row["model"]
                starts.append(
                    {
                        "seed": seed,
                        "objective": model.log_likelihood_history_[-1],
                        "converged": model.converged_,
                        "seconds": time.perf_counter() - start,
                        "glm_stalled": int(np.sum(model.glm_stalled_)),
                        "failure": None,
                    }
                )
                candidates.append((model.log_likelihood_history_[-1], model))
            except Exception as error:
                starts.append(
                    {
                        "seed": seed,
                        "seconds": time.perf_counter() - start,
                        "failure": f"{type(error).__name__}: {error}",
                    }
                )
        if not candidates:
            fits.append(
                {
                    "n_maps": k,
                    "starts": starts,
                    "failure": "Every training start failed",
                }
            )
            continue
        model = max(candidates, key=lambda candidate: candidate[0])[1]
        try:
            val = model.predict_map_posterior(
                design[session.train_end : session.validation_end],
                o.spikes[session.train_end : session.validation_end],
                initial_probs=model.filtered_map_prob_[-1] @ model.transition_matrix_,
            )
            test = model.predict_map_posterior(
                design[session.validation_end :],
                o.spikes[session.validation_end :],
                initial_probs=val.filtered_prob[-1] @ model.transition_matrix_,
            )
        except Exception as error:
            fits.append(
                {
                    "n_maps": k,
                    "starts": starts,
                    "failure": f"Held-out prediction: {type(error).__name__}: {error}",
                }
            )
            continue
        info = {
            "n_maps": k,
            "starts": starts,
            "failure": None,
            "objective": model.log_likelihood_history_[-1],
            "converged": model.converged_,
            "held_out_log_likelihood": float(val.log_likelihood),
            "test_log_likelihood": float(test.log_likelihood),
            "test_nats_per_entry": float(test.log_likelihood)
            / o.spikes[session.validation_end :].size,
            "bic": model.bic(),
        }
        fits.append(info)
        models[k] = (model, val, test)
    return fits, models, adapter


def observed_support(session, model):
    o = session.observations
    return directional_support(
        o.position_bins[: session.train_end],
        o.direction[: session.train_end],
        model.smoothed_map_prob_,
        o.traversal_ids[: session.train_end],
        o.dt,
        n_position_bins=len(session.spatial_grid),
        n_neurons=session.config.n_neurons,
        geometry_id=o.geometry_id,
    )


def evaluate_fit(session, model, validation, test, adapter, directional):
    """Truth enters this evaluator only; support uses fitted training probabilities."""
    o = session.observations
    support = observed_support(session, model)
    result = {
        "direction_exclusive_confident_maps": np.asarray(
            support.direction_exclusive
        ).tolist(),
        "supported_position_bins_by_direction_map": np.asarray(support.supported)[
            :, :, 0, :
        ]
        .sum(0)
        .tolist(),
        "weighted_seconds_by_direction_map": np.asarray(support.seconds)[:, :, 0, :]
        .sum(0)
        .tolist(),
        "confident_seconds_by_direction_map": np.asarray(support.confident_seconds)[
            :, :, 0, :
        ]
        .sum(0)
        .tolist(),
        "support_arrays": "fitted NPZ artifact: (position,direction,neuron,map); identical exposure for fully observed neurons",
        "geometry_id": support.geometry_id,
    }
    confident = np.asarray(support.confident_seconds)[:, :, 0, :].sum(0)
    fractions = np.divide(
        confident,
        confident.sum(0),
        out=np.zeros_like(confident),
        where=confident.sum(0) > 0,
    )
    result["confident_direction_fractions"] = fractions.tolist()
    result["direction_confounded_maps"] = (
        fractions.max(0) >= PROTOCOL["direction_confounded_fraction"]
    ).tolist()
    if session.config.scenario == "late_reverse":
        index = session.train_end
        bin_id, d_id = o.position_bins[index], int(o.direction[index] == 1)
        result["first_validation_direction"] = int(o.direction[index])
        result["first_validation_training_exposure_seconds"] = float(
            support.seconds[bin_id, d_id, 0].sum()
        )
        result["first_validation_extrapolation"] = not bool(
            np.any(support.supported[bin_id, d_id])
        )
    true_k = session.truth.grid_rates.shape[-1]
    if model.n_maps != true_k:
        result.update(
            rate_nrmse=None,
            supported_rate_nrmse=None,
            state_accuracy=None,
            rate_metric_reason="No one-to-one mapping between fitted maps and planted map count",
        )
        return result
    permutation = np.asarray(
        find_permutation(
            session.truth.states[: session.train_end], np.asarray(model.viterbi_path())
        )
    )
    labels = np.argsort(permutation)[np.asarray(test.smoothed_prob).argmax(1)]
    result["training_label_permutation"] = permutation.tolist()
    result["state_accuracy"] = float(
        np.mean(labels == session.truth.states[session.validation_end :])
    )
    for split, probabilities, states in (
        (
            "training",
            model.smoothed_map_prob_,
            session.truth.states[: session.train_end],
        ),
        (
            "validation",
            validation.smoothed_prob,
            session.truth.states[session.train_end : session.validation_end],
        ),
    ):
        aligned = np.argsort(permutation)[np.asarray(probabilities).argmax(1)]
        result[f"{split}_accuracy_by_planted_map"] = {
            str(state): float(np.mean(aligned[states == state] == state))
            for state in range(true_k)
            if np.any(states == state)
        }
    fields = (
        np.asarray(adapter.predict_rate_maps(model, session.grid_design).rates)
        if directional
        else np.repeat(
            np.asarray(model.predict_rate_map(session.grid_design))[:, :, None, :],
            2,
            axis=2,
        )
    )
    fields = fields[:, :, :, permutation]
    estimated = fields.transpose(0, 2, 3, 1).reshape(-1, session.config.n_neurons)
    truth = session.truth.grid_rates.transpose(0, 2, 3, 1).reshape(
        -1, session.config.n_neurons
    )
    supported = np.take(
        np.asarray(support.supported)[:, :, 0, :], permutation, axis=-1
    ).reshape(-1)
    result["rate_nrmse"] = rate_nrmse(estimated, truth)
    result["supported_rate_nrmse"] = rate_nrmse(estimated, truth, support=supported)
    return result


def save_fit(directory, name, model, validation, test, adapter, session, directional):
    """Save fitted quantities in raw fitted-label order, even when K is incorrect."""
    if directional:
        prediction = adapter.predict_rate_maps(model, session.grid_design)
        rates, contrast = prediction.rates, prediction.log_rate_contrast
    else:
        rates = np.repeat(
            np.asarray(model.predict_rate_map(session.grid_design))[:, :, None, :],
            2,
            axis=2,
        )
        contrast = np.zeros(
            (len(session.spatial_grid), session.config.n_neurons, model.n_maps)
        )
    path = directory / f"{name}-k{model.n_maps}.npz"
    support = observed_support(session, model)
    np.savez_compressed(
        path,
        grid_rates=rates,
        log_rate_contrast=contrast,
        weights=model.weights_,
        transition_matrix=model.transition_matrix_,
        initial_probabilities=model.init_map_prob_,
        penalty=model.penalty,
        train_probabilities=model.smoothed_map_prob_,
        validation_probabilities=validation.smoothed_prob,
        test_probabilities=test.smoothed_prob,
        spatial_grid=session.spatial_grid,
        grid_design=session.grid_design,
        direction_values=np.array(adapter.direction_values),
        orientation=session.observations.orientation,
        geometry_id=session.observations.geometry_id,
        dt=session.observations.dt,
        support_seconds=support.seconds,
        confident_seconds=support.confident_seconds,
        traversals=support.traversals,
        supported=support.supported,
    )
    return artifact(path)


def save_session(session, stage):
    directory = DATA / stage / f"{session.config.scenario}-{session.config.seed}"
    directory.mkdir(parents=True, exist_ok=True)
    o = session.observations
    np.savez_compressed(
        directory / "observations.npz",
        time=o.time,
        position=o.position,
        direction=o.direction,
        signed_velocity=o.signed_velocity,
        traversal_ids=o.traversal_ids,
        position_bins=o.position_bins,
        spikes=o.spikes,
        design_matrix=o.design_matrix,
        dt=o.dt,
    )
    np.savez_compressed(
        directory / "truth.npz",
        states=session.truth.states,
        grid_rates=session.truth.grid_rates,
        spatial_grid=session.spatial_grid,
        grid_design=session.grid_design,
    )
    return directory, {
        "observations": artifact(directory / "observations.npz"),
        "truth": artifact(directory / "truth.npz"),
    }


def run_recording(scenario, seed, multiplier, tolerance, stage, field_width_cm=12.0):
    session = simulate_directional_multi_map_session(
        DirectionalScenarioConfig(
            scenario=scenario, seed=seed, field_width_cm=field_width_cm
        )
    )
    if not np.all(
        np.abs(session.observations.signed_velocity)
        >= PROTOCOL["minimum_speed_cm_per_second"]
    ):
        raise ValueError(
            "These fully observed reference recordings require valid travel direction throughout"
        )
    directory, artifacts = save_session(session, stage)
    results = {}
    for name, directional in (("nondirectional", False), ("directional", True)):
        fits, models, adapter = fit_arm(session, directional, multiplier)
        complete = all(row["failure"] is None for row in fits)
        selected = select_n_maps(fits, "held_out", tolerance) if complete else None
        for row in fits:
            if row["failure"] is None:
                model, validation, test = models[row["n_maps"]]
                row["diagnostics"] = evaluate_fit(
                    session, model, validation, test, adapter, directional
                )
                row["artifact"] = save_fit(
                    directory,
                    name,
                    model,
                    validation,
                    test,
                    adapter,
                    session,
                    directional,
                )
        results[name] = {
            "selected_k": selected,
            "selection_failure": None if complete else "Incomplete K grid",
            "fits": fits,
        }
    return {
        "scenario": scenario,
        "seed": seed,
        "configuration": asdict(session.config),
        "artifacts": artifacts,
        "train_end": session.train_end,
        "validation_end": session.validation_end,
        "n_time": len(session.observations.time),
        "sampling_change_time": session.sampling_change_time,
        "arms": results,
    }


def development():
    reports = []
    for multiplier in PROTOCOL["direction_penalty_candidates"]:
        records = [
            run_recording(
                scenario, seed, multiplier, 1.0, f"development-contrast-{multiplier:g}"
            )
            for scenario in ("stable_directional", "aba")
            for seed in PROTOCOL["development_seeds"]
        ]
        complete = all(
            row["failure"] is None
            for record in records
            for row in record["arms"]["directional"]["fits"]
        )
        values = (
            [
                max(
                    row["held_out_log_likelihood"]
                    for row in record["arms"]["directional"]["fits"]
                )
                / (
                    (record["validation_end"] - record["train_end"])
                    * record["configuration"]["n_neurons"]
                )
                for record in records
            ]
            if complete
            else []
        )
        reports.append(
            {
                "multiplier": multiplier,
                "mean_validation_nats_per_entry": float(np.mean(values))
                if complete
                else None,
                "calibration_failure": None
                if complete
                else "Incomplete directional K grid",
                "records": records,
            }
        )
    eligible = [report for report in reports if report["calibration_failure"] is None]
    if not eligible:
        write_json(
            REPORT / "development.json",
            {"provenance": provenance(), "candidates": reports},
        )
        raise RuntimeError(
            "No complete development candidate; settings cannot be frozen"
        )
    best = max(eligible, key=lambda report: report["mean_validation_nats_per_entry"])
    gaps = []
    for record in best["records"]:
        if record["scenario"] == "stable_directional":
            rows = record["arms"]["directional"]["fits"]
            gaps.append(
                rows[1]["held_out_log_likelihood"] - rows[0]["held_out_log_likelihood"]
            )
    tolerance = max(1.0, max(gaps) + 1.0)
    frozen = {
        "direction_penalty_multiplier": best["multiplier"],
        "selection_tolerance_nats": tolerance,
        "source": "development validation only; frozen before independent evaluation",
        "protocol": PROTOCOL,
    }
    write_json(
        REPORT / "development.json",
        {"provenance": provenance(), "candidates": reports, "frozen": frozen},
    )
    write_json(REPORT / "protocol.json", frozen)
    print("Frozen directional settings:", best["multiplier"], tolerance, flush=True)


def binomial(successes, total):
    return [
        float(beta.ppf(0.025, successes, total - successes + 1)) if successes else 0.0,
        float(beta.ppf(0.975, successes + 1, total - successes))
        if successes < total
        else 1.0,
    ]


def mean_interval(values):
    values = np.asarray(values)
    if not len(values):
        return None
    mean = float(values.mean())
    margin = (
        float(
            student_t.ppf(0.975, len(values) - 1)
            * values.std(ddof=1)
            / np.sqrt(len(values))
        )
        if len(values) > 1
        else None
    )
    return {
        "values": values.tolist(),
        "mean": mean,
        "mean_ci95": [mean - margin, mean + margin] if margin is not None else None,
    }


def figures(records):
    """Standalone scientific figure; truth is used only for these labelled panels."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def record(scenario, seed=710):
        return next(
            r
            for r in records
            if r["regime"] == "reference"
            and r["scenario"] == scenario
            and r["seed"] == seed
        )

    def fit(r, k):
        return next(
            row
            for row in r["arms"]["directional"]["fits"]
            if row["n_maps"] == k and row["failure"] is None
        )

    def read(metadata):
        return np.load(ROOT / metadata["path"])

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    stable = record("stable_directional")
    with (
        read(fit(stable, 1)["artifact"]) as fitted,
        read(stable["artifacts"]["truth"]) as truth,
    ):
        x = truth["spatial_grid"][:, 0]
        for d, label, color in ((0, "west (-1)", "C0"), (1, "east (+1)", "C1")):
            axes[0, 0].plot(x, truth["grid_rates"][:, 0, d, 0], "--", color=color)
            axes[0, 0].plot(
                x, fitted["grid_rates"][:, 0, d, 0], color=color, label=label
            )
    axes[0, 0].set(
        title="Stable directional K=1: unit0 (dashed truth)",
        xlabel="Position (cm)",
        ylabel="Rate (Hz)",
    )
    axes[0, 0].legend()
    aba = record("aba")
    row = fit(aba, 2)
    with (
        read(row["artifact"]) as fitted,
        read(aba["artifacts"]["truth"]) as truth,
        read(aba["artifacts"]["observations"]) as observed,
    ):
        permutation = row["diagnostics"]["training_label_permutation"]
        held_out_start = float(observed["time"][aba["train_end"]])
        recording_end = float(observed["time"][-1])
        probabilities = np.concatenate(
            [
                fitted["train_probabilities"],
                fitted["validation_probabilities"],
                fitted["test_probabilities"],
            ]
        )
        axes[0, 1].plot(
            observed["time"],
            probabilities[:, permutation[0]],
            label="Smoothed A probability",
        )
        axes[0, 1].plot(
            observed["time"],
            (truth["states"] == 0).astype(float),
            "--",
            label="Planted A",
        )
    axes[0, 1].set(
        title="A–B–A: frozen labels (shaded held-out visits)",
        xlabel="Recording time (s)",
        ylabel="A probability",
        ylim=(-0.05, 1.05),
    )
    axes[0, 1].axvspan(
        held_out_start,
        recording_end,
        color="gray",
        alpha=0.15,
    )
    axes[0, 1].legend()
    barrier = record("barrier_sampling")
    with read(barrier["artifacts"]["truth"]) as truth:
        rates = truth["grid_rates"][:, 0, :, 0]
        axes[1, 0].plot(
            x, rates @ np.array([0.5, 0.5]), label="Before: 1/2 west, 1/2 east"
        )
        axes[1, 0].plot(
            x, rates @ np.array([1 / 3, 2 / 3]), label="After: 1/3 west, 2/3 east"
        )
    axes[1, 0].set(
        title="Sampling-only control: pooled truth, unchanged fields",
        xlabel="Position (cm)",
        ylabel="Pooled rate (Hz)",
    )
    axes[1, 0].legend()
    late = record("late_reverse", 712)
    row = fit(late, 1)
    with read(row["artifact"]) as fitted, read(late["artifacts"]["truth"]) as truth:
        supported = fitted["supported"][:, 0, 0, 0]
        axes[1, 1].plot(
            x, truth["grid_rates"][:, 0, 0, 0], "--", label="Planted west field"
        )
        axes[1, 1].plot(x, fitted["grid_rates"][:, 0, 0, 0], label="Fitted west field")
        axes[1, 1].fill_between(
            x,
            0,
            1,
            where=~supported,
            color="gray",
            alpha=0.2,
            transform=axes[1, 1].get_xaxis_transform(),
            label="Unsupported in training",
        )
    axes[1, 1].set(
        title="Late west visit: support frozen before first exposure",
        xlabel="Position (cm)",
        ylabel="Rate (Hz)",
    )
    axes[1, 1].legend()
    svg = REPORT / "directional-comparison.svg"
    fig.savefig(svg)
    # Matplotlib puts spaces at the ends of SVG path lines; keep the tracked
    # scientific artifact clean under the repository's whitespace checks.
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
    )
    fig.savefig(REPORT / "directional-comparison.png", dpi=150)
    plt.close(fig)


def evaluation():
    frozen = json.loads((REPORT / "protocol.json").read_text())
    if frozen["protocol"] != PROTOCOL:
        raise ValueError(
            "Protocol changed; regenerate development settings before evaluation"
        )
    development_sources = json.loads((REPORT / "development.json").read_text())[
        "provenance"
    ]["source_sha256"]
    if development_sources != provenance()["source_sha256"]:
        raise ValueError(
            "Source changed since development; freeze development settings again"
        )
    begin = time.perf_counter()
    records = []
    for regime, configuration in frozen["protocol"]["regimes"].items():
        for scenario in DIRECTIONAL_SCENARIOS:
            for seed in configuration["seeds"]:
                record = run_recording(
                    scenario,
                    seed,
                    frozen["direction_penalty_multiplier"],
                    frozen["selection_tolerance_nats"],
                    f"evaluation-{regime}",
                    configuration["field_width_cm"],
                )
                record["regime"] = regime
                records.append(record)
                print(
                    regime,
                    scenario,
                    seed,
                    {name: arm["selected_k"] for name, arm in record["arms"].items()},
                    flush=True,
                )
    summaries = {}
    for regime in frozen["protocol"]["regimes"]:
        summaries[regime] = {}
        for scenario in DIRECTIONAL_SCENARIOS:
            subset = [
                record
                for record in records
                if record["scenario"] == scenario and record["regime"] == regime
            ]
            summaries[regime][scenario] = {}
            for name in ("nondirectional", "directional"):
                arms = [record["arms"][name] for record in subset]
                choices = [arm["selected_k"] for arm in arms]
                valid = sum(choice is not None for choice in choices)
                k2 = sum(choice == 2 for choice in choices)
                starts = [
                    start
                    for arm in arms
                    for row in arm["fits"]
                    for start in row["starts"]
                ]
                selected_rows = [
                    next(
                        row for row in arm["fits"] if row["n_maps"] == arm["selected_k"]
                    )
                    for arm in arms
                    if arm["selected_k"] is not None
                ]
                summaries[regime][scenario][name] = {
                    "attempted": len(choices),
                    "valid": valid,
                    "failed": len(choices) - valid,
                    "k2_calls": k2,
                    "k2_rate_ci95": binomial(k2, len(choices)),
                    "start_failures": sum(
                        start["failure"] is not None for start in starts
                    ),
                    "nonconverged_starts": sum(
                        not start.get("converged", False)
                        for start in starts
                        if start["failure"] is None
                    ),
                    "starts_attempted": len(starts),
                    "selected_nonconverged": sum(
                        not row["converged"] for row in selected_rows
                    ),
                    "selected_direction_confounded": sum(
                        any(row["diagnostics"]["direction_confounded_maps"])
                        for row in selected_rows
                    ),
                    "selected_test_state_accuracy": [
                        row["diagnostics"]["state_accuracy"] for row in selected_rows
                    ],
                    "selected_supported_rate_nrmse": [
                        row["diagnostics"]["supported_rate_nrmse"]
                        for row in selected_rows
                    ],
                }
            differences = []
            for record in subset:
                directional = record["arms"]["directional"]["fits"][0]
                nondirectional = record["arms"]["nondirectional"]["fits"][1]
                if directional["failure"] is None and nondirectional["failure"] is None:
                    differences.append(
                        directional["test_nats_per_entry"]
                        - nondirectional["test_nats_per_entry"]
                    )
            summaries[regime][scenario][
                "paired_directional_k1_minus_nondirectional_k2_test_score"
            ] = mean_interval(differences)
    rss_divisor = 1024**2 if sys.platform == "darwin" else 1024
    write_json(
        REPORT / "evaluation.json",
        {
            "provenance": provenance(),
            "frozen": frozen,
            "records": records,
            "summary": summaries,
            "runtime_seconds": time.perf_counter() - begin,
            "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / rss_divisor,
        },
    )
    figures(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=["development", "evaluation", "all"], default="all"
    )
    args = parser.parse_args()
    if args.stage in ("development", "all"):
        development()
    if args.stage in ("evaluation", "all"):
        evaluation()


if __name__ == "__main__":
    main()
