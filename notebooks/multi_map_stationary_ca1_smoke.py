# %%
"""Restricted J16 route pilot retaining stationary position coding.

Run with --input /path/to/j1620210710_02_r1_figure04_inputs.npz.
Input is read only; paper code is never imported. This is a retrospective pilot
conditional on the exported tracking, which was smoothed upstream. Geometry,
movement conditions, units and rows are identical across comparison arms.
"""

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/ssp-mpl")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
import jax

jax.config.update("jax_enable_x64", True)
import numpy as np
from scipy.interpolate import BSpline
from scipy.special import logsumexp

from state_space_practice.movement_condition import (
    MovementConditionDesign,
    movement_condition_from_position,
    movement_condition_support,
)
from state_space_practice.multi_map_place_field import (
    fit_over_n_maps,
    per_map_log_likelihoods,
    select_n_maps,
)
from state_space_practice.preprocessing import bin_spike_times

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/validation/multi-map-place-fields/stationary-real-data"
DATA = ROOT / "output/multi-map-place-fields/stationary-real-data"
SETTINGS = {
    "route_nodes": [4, 8, 5],
    "dt_seconds": 0.02,
    "stationary_speed_cm_s": 2.0,
    "tracking_max_gap_seconds": 0.02,
    "head_tracking_margin_cm": 30.0,
    "train_fraction": 0.6,
    "validation_fraction": 0.2,
    "rate_screen_hz": [0.1, 10],
    "max_units": 16,
    "unit_selection_seed": 0,
    "n_interior_knots": 4,
    "n_maps": [1, 2, 3],
    "initialization_seeds": [0, 1, 2],
    "max_em_iterations": 50,
    "em_tolerance": 1e-6,
    "initial_window_bins": 200,
    "direction_penalty_multiplier": 4.0,
    "stationary_penalty_multiplier": 4.0,
    "selection_tolerance_nats": 1.0,
    "transition_pseudocount": 0.0,
    "support_seconds": 1.0,
    "support_visits": 2,
    "support_map_probability": 0.8,
    "condition_confounded_fraction": 0.95,
    "visit_endpoint_fraction": 0.15,
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifact(path):
    return {
        "path": str(path.relative_to(ROOT)),
        "sha256": sha(path),
        "bytes": path.stat().st_size,
    }


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def route_coordinate(arrays, route_nodes):
    """Project current head position onto oriented edges of a declared simple route.

    No temporal smoothing. Terminal head offsets are retained for motion estimates;
    the spline frame includes a fixed geometric head-tracking margin.
    """
    nodes = {
        int(n): p
        for n, p in zip(
            arrays["track_nodes"], arrays["track_node_positions"], strict=True
        )
    }
    edge_lookup = {
        frozenset((int(u), int(v))): (int(eid), float(length))
        for (u, v), eid, length in zip(
            arrays["track_edges"],
            arrays["track_edge_id"],
            arrays["track_edge_distance"],
            strict=True,
        )
    }
    position = np.c_[
        arrays["position/head_position_x"], arrays["position/head_position_y"]
    ]
    edge = arrays["position/track_segment_id"]
    coordinate = np.full(len(position), np.nan)
    offset, edge_ids = 0.0, []
    for u, v in zip(route_nodes[:-1], route_nodes[1:], strict=True):
        eid, length = edge_lookup[frozenset((u, v))]
        delta = nodes[v] - nodes[u]
        fraction = (position - nodes[u]) @ delta / (delta @ delta)
        chosen = edge == eid
        coordinate[chosen] = offset + fraction[chosen] * length
        edge_ids.append(eid)
        offset += length
    valid = np.isfinite(coordinate) & np.isfinite(position).all(1)
    return coordinate, valid, offset, edge_ids


def longest_route_interval(valid, time, max_gap):
    """Select a single continuous route occupancy interval, including stops."""
    breaks = np.diff(time) > max_gap
    starts = np.flatnonzero(valid & np.r_[True, (~valid[:-1]) | breaks])
    ends = np.flatnonzero(valid & np.r_[(~valid[1:]) | breaks, True]) + 1
    if not len(starts):
        raise ValueError("No valid interval on declared route")
    durations = time[ends - 1] - time[starts]
    chosen = int(durations.argmax())
    return (
        int(starts[chosen]),
        int(ends[chosen]),
        {
            "candidate_intervals": len(starts),
            "duration_seconds": float(durations[chosen]),
        },
    )


def endpoint_visit_ids(coordinate, length, endpoint_fraction=0.15):
    """Behavior-only epochs separated by travel to the opposite endpoint.

    An ID advances on departure from a newly visited opposite endpoint band.
    Repeated pauses, direction jitter and exits/reentries at the same endpoint
    never create new visits. Initial/final epochs may be partial. IDs are for
    support summaries, not sequence boundaries or inferred map transitions.
    """
    ids = np.zeros(len(coordinate), dtype=int)
    anchor, previous_departure, visit = None, None, 0
    for index, x in enumerate(coordinate):
        endpoint = (
            0
            if x <= endpoint_fraction * length
            else 1
            if x >= (1 - endpoint_fraction) * length
            else None
        )
        if endpoint is not None:
            anchor = endpoint
        elif anchor is not None:
            if previous_departure is not None and anchor != previous_departure:
                visit += 1
            previous_departure, anchor = anchor, None
        ids[index] = visit
    return ids


def training_rates_half_open(spike_times, start, stop):
    """Use exactly the training-bin interval; boundary spikes belong to validation."""
    if stop <= start:
        raise ValueError("Training rate interval must have positive duration")
    return np.array(
        [
            np.count_nonzero((s >= start) & (s < stop)) / (stop - start)
            for s in spike_times
        ],
        dtype=float,
    )


def prepare(arrays, settings):
    """No neural inputs influence route choice, motion, basis or split boundaries."""
    native_time = arrays["position_time"]
    if not np.isfinite(native_time).all() or np.any(np.diff(native_time) <= 0):
        raise ValueError("Tracking timestamps must be finite and increasing")
    coordinate, valid, length, edges = route_coordinate(arrays, settings["route_nodes"])
    start, end, interval = longest_route_interval(
        valid, native_time, settings["tracking_max_gap_seconds"]
    )
    dt = settings["dt_seconds"]
    n = int(np.floor((native_time[end - 1] - native_time[start]) / dt))
    if n < 2000:
        raise ValueError(
            "Need at least40s on a single route; separate visits are not concatenated"
        )
    # One startup bin establishes a previous sample. Its spikes are excluded from
    # every arm; all subsequent valid stationary/moving bins remain on the grid.
    bin_edges = native_time[start] + np.arange(n + 1) * dt
    centers = bin_edges[:-1] + 0.5 * dt
    indices = np.searchsorted(native_time, centers, side="right") - 1
    sampled = coordinate[indices]
    if not np.all(valid[indices]) or np.any(
        centers - native_time[indices] > settings["tracking_max_gap_seconds"]
    ):
        raise ValueError("Selected interval includes unavailable tracking")
    motion = movement_condition_from_position(
        sampled,
        centers,
        stationary_speed=settings["stationary_speed_cm_s"],
        max_gap=1.5 * dt,
    )
    if not np.all(np.asarray(motion.valid)[1:]):
        raise ValueError(
            "Unreliable motion requires masks/independent visits, not a stationary code"
        )
    coordinate, times, condition = (
        sampled[1:],
        centers[1:],
        np.asarray(motion.condition)[1:],
    )
    n = len(times)
    train_end = int(settings["train_fraction"] * n)
    validation_end = int(
        (settings["train_fraction"] + settings["validation_fraction"]) * n
    )
    offsets = arrays["spike_offsets"]
    all_spikes = [
        arrays["spike_times"][a:b]
        for a, b in zip(offsets[:-1], offsets[1:], strict=True)
    ]
    rates = training_rates_half_open(all_spikes, bin_edges[1], bin_edges[1 + train_end])
    lo_rate, hi_rate = settings["rate_screen_hz"]
    eligible = np.flatnonzero((rates >= lo_rate) & (rates <= hi_rate))
    chosen = np.sort(
        np.random.default_rng(settings["unit_selection_seed"]).choice(
            eligible, size=min(len(eligible), settings["max_units"]), replace=False
        )
    )
    if len(chosen) < 2:
        raise ValueError("Fewer than two training-screened neurons")
    cropped = [
        s[(s >= bin_edges[1]) & (s < bin_edges[-1])]
        for s in (all_spikes[i] for i in chosen)
    ]
    counts = np.asarray(bin_spike_times(cropped, bin_edges[1:-1], warn_on_drops=False))
    margin = settings["head_tracking_margin_cm"]
    lower, upper = -margin, length + margin
    if np.any((coordinate < lower) | (coordinate > upper)):
        raise ValueError("Position outside declared geometric frame")
    knots = np.r_[
        np.repeat(lower, 4),
        np.linspace(0, length, settings["n_interior_knots"] + 2)[1:-1],
        np.repeat(upper, 4),
    ]
    design = BSpline.design_matrix(coordinate, knots, 3).toarray()
    grid = np.linspace(lower, upper, 41)
    grid_design = BSpline.design_matrix(grid, knots, 3).toarray()
    position_bins = np.clip(
        np.floor((coordinate - lower) / (upper - lower) * 40 + 0.5).astype(int), 0, 40
    )
    visits = endpoint_visit_ids(coordinate, length, settings["visit_endpoint_fraction"])
    return {
        "time": times,
        "coordinate": coordinate,
        "condition": condition,
        "speed": np.asarray(motion.speed)[1:],
        "spikes": counts,
        "design": design,
        "grid": grid,
        "grid_design": grid_design,
        "position_bins": position_bins,
        "visit_ids": visits,
        "train_end": train_end,
        "validation_end": validation_end,
        "unit_ids": chosen,
        "unit_rates": np.asarray(rates)[chosen],
        "eligible_units": len(eligible),
        "route_length": length,
        "route_edge_ids": edges,
        "interval": interval,
        "start_elapsed_seconds": float(native_time[start] - native_time[0]),
        "geometry_id": "J16-route-4-8-5",
        "orientation": "positive travel follows recorded route4 ->8 ->5",
    }


def switch_summary(model):
    path = np.asarray(model.viterbi_path())
    changes = np.flatnonzero(np.diff(path) != 0) + 1
    interior = np.diff(np.r_[0, changes, len(path)])[1:-1]
    duration = len(path) * model.dt
    return {
        "transition_matrix": np.asarray(model.transition_matrix_).tolist(),
        "posterior_switches_per_second": float(
            model.switch_probability_.sum() / duration
        ),
        "viterbi_switches_per_second": len(changes) / duration,
        "median_interior_dwell_seconds": float(np.median(interior) * model.dt)
        if len(interior)
        else None,
    }


def predictive_log_scores(model, design, counts, posterior, initial_probs):
    """Per-bin normalized HMM predictive mixture scores; no future smoothing."""
    filtered = np.asarray(posterior.filtered_prob)
    prior = np.vstack(
        [initial_probs, filtered[:-1] @ np.asarray(model.transition_matrix_)]
    )
    log_prior = np.full_like(prior, -np.inf)
    np.log(prior, out=log_prior, where=prior > 0)
    emissions = np.asarray(
        per_map_log_likelihoods(design, counts, model.weights_, model.dt)
    )
    scores = logsumexp(log_prior + emissions, axis=1)
    np.testing.assert_allclose(
        scores.sum(), posterior.log_likelihood, rtol=0, atol=1e-8
    )
    return scores


def fit_comparisons(o, settings, directory):
    b = o["design"].shape[1]
    adapter = MovementConditionDesign(
        b, o["orientation"], ("toward4", "toward5", "stationary")
    )
    augmented = np.asarray(adapter.transform(o["design"], o["condition"]))
    diff = np.diff(np.eye(b), n=2, axis=0)
    shared = 0.1 * np.eye(b) + 0.5 * diff.T @ diff
    full_penalty = np.asarray(
        adapter.penalty(
            shared,
            settings["direction_penalty_multiplier"] * shared,
            settings["stationary_penalty_multiplier"] * shared,
        )
    )
    arms = {}
    for name, design, penalty in (
        ("spatial", o["design"], shared),
        (
            "directional_shared_stationary",
            augmented[:, : 2 * b],
            full_penalty[: 2 * b, : 2 * b],
        ),
        ("directional_stationary", augmented, full_penalty),
    ):
        rows = []
        for k in settings["n_maps"]:
            starts, candidates = [], []
            for seed in (
                settings["initialization_seeds"]
                if k > 1
                else settings["initialization_seeds"][:1]
            ):
                begin = time.perf_counter()
                try:
                    model = fit_over_n_maps(
                        design[: o["train_end"]],
                        o["spikes"][: o["train_end"]],
                        settings["dt_seconds"],
                        [k],
                        initialization_seeds=[seed],
                        penalty=penalty,
                        transition_pseudocount=settings["transition_pseudocount"],
                        init_window_bins=settings["initial_window_bins"],
                        fit_kwargs={
                            "max_iter": settings["max_em_iterations"],
                            "tol": settings["em_tolerance"],
                        },
                    )[0]["model"]
                    objective = float(model.log_likelihood_history_[-1])
                    starts.append(
                        {
                            "seed": seed,
                            "objective": objective,
                            "seconds": time.perf_counter() - begin,
                            "converged": model.converged_,
                            "failure": None,
                        }
                    )
                    candidates.append((objective, model))
                except Exception as error:
                    starts.append(
                        {
                            "seed": seed,
                            "seconds": time.perf_counter() - begin,
                            "failure": f"{type(error).__name__}: {error}",
                        }
                    )
            if not candidates:
                rows.append(
                    {
                        "n_maps": k,
                        "starts": starts,
                        "failure": "Every training initialization failed",
                    }
                )
                continue
            model = max(candidates, key=lambda pair: pair[0])[1]
            try:
                validation = model.predict_map_posterior(
                    design[o["train_end"] : o["validation_end"]],
                    o["spikes"][o["train_end"] : o["validation_end"]],
                    initial_probs=model.filtered_map_prob_[-1]
                    @ model.transition_matrix_,
                )
                test = model.predict_map_posterior(
                    design[o["validation_end"] :],
                    o["spikes"][o["validation_end"] :],
                    initial_probs=validation.filtered_prob[-1]
                    @ model.transition_matrix_,
                )
                support = movement_condition_support(
                    o["position_bins"][: o["train_end"]],
                    o["condition"][: o["train_end"]],
                    model.smoothed_map_prob_,
                    o["visit_ids"][: o["train_end"]],
                    settings["dt_seconds"],
                    n_position_bins=len(o["grid"]),
                    n_neurons=len(o["unit_ids"]),
                    geometry_id=o["geometry_id"],
                    min_seconds=settings["support_seconds"],
                    min_visits=settings["support_visits"],
                    min_map_probability=settings["support_map_probability"],
                )
                grid_rows = adapter.transform(
                    np.repeat(o["grid_design"], 3, axis=0),
                    np.tile(adapter.condition_values, len(o["grid"])),
                )
                columns = design.shape[1]
                rates = (
                    np.asarray(model.predict_rate_map(grid_rows[:, :columns]))
                    .reshape(len(o["grid"]), 3, len(o["unit_ids"]), k)
                    .transpose(0, 2, 1, 3)
                )
                file = directory / f"{name}-k{k}.npz"
                scores = predictive_log_scores(
                    model,
                    design[o["validation_end"] :],
                    o["spikes"][o["validation_end"] :],
                    test,
                    np.asarray(validation.filtered_prob[-1] @ model.transition_matrix_),
                )
                moving_contrast = (
                    2
                    * np.einsum(
                        "gb,nbk->gnk",
                        o["grid_design"],
                        np.asarray(model.weights_)[:, b : 2 * b, :],
                    )
                    if columns >= 2 * b
                    else np.zeros((len(o["grid"]), len(o["unit_ids"]), k))
                )
                stop_contrast = (
                    np.einsum(
                        "gb,nbk->gnk",
                        o["grid_design"],
                        np.asarray(model.weights_)[:, 2 * b : 3 * b, :],
                    )
                    if columns == 3 * b
                    else np.zeros_like(moving_contrast)
                )
                np.savez_compressed(
                    file,
                    weights=model.weights_,
                    transition_matrix=model.transition_matrix_,
                    initial_probabilities=model.init_map_prob_,
                    penalty=penalty,
                    grid_rates=rates,
                    moving_log_rate_contrast=moving_contrast,
                    stationary_log_rate_contrast=stop_contrast,
                    test_predictive_log_scores=scores,
                    train_probabilities=model.smoothed_map_prob_,
                    validation_probabilities=validation.smoothed_prob,
                    test_probabilities=test.smoothed_prob,
                    support_seconds=support.seconds,
                    confident_seconds=support.confident_seconds,
                    visits=support.visits,
                    supported=support.supported,
                    grid=o["grid"],
                    grid_design=o["grid_design"],
                    condition_values=adapter.condition_values,
                    dt=settings["dt_seconds"],
                )
                totals = np.asarray(support.confident_seconds)[:, :, 0, :].sum(0)
                fractions = np.divide(
                    totals,
                    totals.sum(0),
                    out=np.zeros_like(totals),
                    where=totals.sum(0) > 0,
                )
                test_conditions = o["condition"][o["validation_end"] :]
                condition_ids = np.array(
                    [adapter.condition_values.index(int(c)) for c in test_conditions]
                )
                test_support = np.asarray(support.supported)[
                    o["position_bins"][o["validation_end"] :], condition_ids, 0, :
                ]
                unsupported_mass = (
                    np.asarray(test.smoothed_prob) * (~test_support)
                ).sum(1)
                rows.append(
                    {
                        "n_maps": k,
                        "starts": starts,
                        "failure": None,
                        "converged": model.converged_,
                        "bic": model.bic(),
                        "held_out_log_likelihood": float(validation.log_likelihood),
                        "test_log_likelihood": float(test.log_likelihood),
                        "test_nats_per_entry": float(test.log_likelihood)
                        / o["spikes"][o["validation_end"] :].size,
                        "basis_columns": columns,
                        "condition_fractions_by_map": fractions.tolist(),
                        "test_unsupported_posterior_mass_by_condition": {
                            str(c): float(
                                np.mean(unsupported_mass[test_conditions == c])
                            )
                            for c in (-1, 1, 0)
                            if np.any(test_conditions == c)
                        },
                        "condition_exclusive_maps": np.asarray(
                            support.condition_exclusive
                        ).tolist(),
                        "condition_confounded_maps": (
                            fractions.max(0)
                            >= settings["condition_confounded_fraction"]
                        ).tolist(),
                        "test_nats_per_entry_by_condition": {
                            str(c): float(
                                scores[o["condition"][o["validation_end"] :] == c].sum()
                            )
                            / (
                                np.sum(o["condition"][o["validation_end"] :] == c)
                                * len(o["unit_ids"])
                            )
                            for c in (-1, 1, 0)
                            if np.any(o["condition"][o["validation_end"] :] == c)
                        },
                        "supported_grid_bins_by_condition_map": np.asarray(
                            support.supported
                        )[:, :, 0, :]
                        .sum(0)
                        .tolist(),
                        "switching": switch_summary(model),
                        "artifact": artifact(file),
                    }
                )
            except Exception as error:
                rows.append(
                    {
                        "n_maps": k,
                        "starts": starts,
                        "failure": f"Evaluation: {type(error).__name__}: {error}",
                    }
                )
            print(
                name,
                k,
                rows[-1].get("held_out_log_likelihood"),
                rows[-1].get("test_nats_per_entry"),
                rows[-1]["failure"],
                flush=True,
            )
        complete = all(row["failure"] is None for row in rows)
        arms[name] = {
            "selected_k": select_n_maps(
                rows, "held_out", settings["selection_tolerance_nats"]
            )
            if complete
            else None,
            "selection_failure": None if complete else "Incomplete K grid",
            "rows": rows,
        }
    return arms


def figures(o, report):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), layout="constrained")
    elapsed = o["time"] - o["time"][0]
    axes[0].plot(elapsed, o["coordinate"], linewidth=0.7)
    stopped = o["condition"] == 0
    axes[0].scatter(
        elapsed[stopped][::10],
        o["coordinate"][stopped][::10],
        s=2,
        color="C3",
        label="Observed route-stationary",
    )
    axes[0].set(
        ylabel="Route position(cm)",
        xlabel="Elapsed recording time(s)",
        title="J16: single contiguous route4→8→5, pauses retained",
    )
    axes[0].legend()
    for name, color in (("spatial", "C0"), ("directional_stationary", "C1")):
        arm = report["arms"][name]
        if arm["selected_k"] is None:
            continue
        row = next(r for r in arm["rows"] if r["n_maps"] == arm["selected_k"])
        with np.load(ROOT / row["artifact"]["path"]) as fitted:
            axes[1].plot(
                elapsed[: o["train_end"]],
                fitted["train_probabilities"].max(1),
                color=color,
                label=f"{name},K={arm['selected_k']}",
            )
    axes[1].set(
        ylabel="Max training map probability", xlabel="Training time(s)", ylim=(0, 1.05)
    )
    axes[1].legend()
    row = next(
        r for r in report["arms"]["directional_stationary"]["rows"] if r["n_maps"] == 1
    )
    if row["failure"] is None:
        with np.load(ROOT / row["artifact"]["path"]) as fitted:
            observed_grid = (o["grid"] >= o["coordinate"][: o["train_end"]].min()) & (
                o["grid"] <= o["coordinate"][: o["train_end"]].max()
            )
            for c, label, color in (
                (0, "toward4", "C0"),
                (1, "toward5", "C1"),
                (2, "stationary", "C3"),
            ):
                axes[2].plot(
                    o["grid"][observed_grid],
                    fitted["grid_rates"][observed_grid, 0, c, 0],
                    label=label,
                    color=color,
                )
                unsupported = (~fitted["supported"][:, c, 0, 0]) & observed_grid
                axes[2].scatter(
                    o["grid"][unsupported],
                    fitted["grid_rates"][unsupported, 0, c, 0],
                    marker="x",
                    s=15,
                    color=color,
                )
        axes[2].set(
            xlabel="Route position(cm)",
            ylabel="Rate(Hz)",
            title=f"K=1 unit{o['unit_ids'][0]} in observed training range: crosses mark unsupported conditions",
        )
        axes[2].legend()
    path = REPORT / "stationary-j16-pilot.svg"
    fig.savefig(path)
    path.write_text(
        "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
    )
    fig.savefig(DATA / "stationary-j16-pilot.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    input_hash = sha(args.input)
    paper_root = args.input.resolve().parent.parent
    paper_status_before = subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(paper_root), "status", "--short"],
        text=True,
    )
    paper_index = paper_root / ".git/index"
    paper_index_hash_before = sha(paper_index)
    begin = time.perf_counter()
    with np.load(args.input, allow_pickle=False) as a:
        if int(a["format_version"]) != 1:
            raise ValueError("Expected J16 numeric export v1")
        arrays = {key: a[key] for key in a.files}
    o = prepare(arrays, SETTINGS)
    DATA.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    observation_path = DATA / "observations.npz"
    np.savez_compressed(
        observation_path,
        **{
            key: o[key]
            for key in (
                "time",
                "coordinate",
                "condition",
                "speed",
                "spikes",
                "design",
                "grid",
                "grid_design",
                "position_bins",
                "visit_ids",
                "unit_ids",
                "unit_rates",
            )
        },
    )
    arms = fit_comparisons(o, SETTINGS, DATA)
    sources = [
        "src/state_space_practice/movement_condition.py",
        "src/state_space_practice/multi_map_place_field.py",
        "src/state_space_practice/preprocessing.py",
        "notebooks/multi_map_stationary_ca1_smoke.py",
    ]
    summaries = {
        split: {str(c): int(np.sum(o["condition"][s] == c)) for c in (-1, 1, 0)}
        for split, s in (
            ("train", slice(0, o["train_end"])),
            ("validation", slice(o["train_end"], o["validation_end"])),
            ("test", slice(o["validation_end"], None)),
        )
    }
    report = {
        "settings": SETTINGS,
        "input_file": args.input.name,
        "input_sha256": input_hash,
        "source_sha256": {f: sha(ROOT / f) for f in sources},
        "recording": {
            key: o[key]
            for key in (
                "route_length",
                "route_edge_ids",
                "interval",
                "start_elapsed_seconds",
                "geometry_id",
                "orientation",
                "train_end",
                "validation_end",
                "eligible_units",
            )
        },
        "n_time": len(o["time"]),
        "unit_ids": o["unit_ids"].tolist(),
        "training_rates_hz": o["unit_rates"].tolist(),
        "condition_counts": summaries,
        "observations": artifact(observation_path),
        "arms": arms,
        "tracking_provenance": "Exported LED head positions were smoothed, upsampled and NaN rows removed upstream. Current/past differences here are causal relative to export; raw-tracking prospective availability cannot be established.",
        "stationarity_definition": "Absolute backward route-coordinate speed<2cm/s. Known low route progress, not unknown direction, raw head immobility or head orientation.",
        "support_visit_definition": "Behavior-only endpoint epochs; ID advances after departure from a newly reached opposite endpoint band. Stops/sign jitter do not define visits; endpoint fraction0.15. Initial/final epochs may be partial.",
        "selection": "One geometry-declared route, longest continuous occupancy chosen by tracking alone; all arms share60/20/20chronological rows/units. Starts by training objective; K by validation, test unused for selection.",
        "boundaries": "Carry filtered probability through learned transition at train/validation/test boundaries; no joining separate intervals.",
        "cell_type_status": "Unclassified; provisional0.1–10Hz training-rate screen and uniform seed0cap16; no waveform labels.",
        "runtime_seconds": time.perf_counter() - begin,
        "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024**2 if sys.platform == "darwin" else 1024),
        "environment": {
            "jax": jax.__version__,
            "dtype": "float64",
            "devices": [str(d) for d in jax.devices()],
        },
        "limits": "Restricted retrospective single-route pilot, not biological map-count/recurrence evidence; no field uncertainty, general heading or multi-session/chronic qualification.",
    }
    assert sha(args.input) == input_hash
    paper_status_after = subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(paper_root), "status", "--short"],
        text=True,
    )
    assert paper_status_after == paper_status_before
    assert sha(paper_index) == paper_index_hash_before
    report["input_unchanged"] = True
    report["paper_repository_status_unchanged"] = True
    report["paper_repository_index_sha256_unchanged"] = paper_index_hash_before
    write_json(REPORT / "real_data.json", report)
    figures(o, report)
    print(
        "Selections",
        {name: arm["selected_k"] for name, arm in arms.items()},
        flush=True,
    )


if __name__ == "__main__":
    main()
