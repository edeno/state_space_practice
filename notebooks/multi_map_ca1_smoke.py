# %% [markdown]
# # Fixed-K population maps on a contiguous CA1 recording
#
# Run from this repository with the numeric J16 Figure-4 input export:
#
# uv run --no-sync python notebooks/multi_map_ca1_smoke.py --input PATH_TO_NPZ
#
# Inputs are read only. Outputs go under this repository's output/ and docs/.
# This is an API smoke check. Selecting K and reporting its held-out score on
# the same segment supplies no final scientific test of recurrence versus drift.
# Default units pass a provisional 0.1-10 Hz training-rate screen; cell types
# are unclassified. A fixed-seed uniform cap replaces highest-rate ranking.

# %%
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

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/ssp-mpl")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")

import jax

jax.config.update("jax_enable_x64", True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from state_space_practice.multi_map_place_field import (
    MultiMapPlaceFieldModel,
    circular_shift_null,
    covariate_by_map,
    fit_over_n_maps,
    lagged_correlation,
    select_n_maps,
    tensor_spline_difference_penalty,
)
from state_space_practice.place_field_model import build_2d_spline_basis, evaluate_basis
from state_space_practice.preprocessing import (
    bin_spike_times,
    compute_firing_rates,
    interpolate_to_new_times,
    select_units,
)
from state_space_practice.transition_covariates import TransitionCovariateScaling
from state_space_practice.utils import validate_int, validate_scalar

ROOT = Path(__file__).resolve().parents[1]


# %%
def load_recording(path):
    """Read the numeric Figure-4 export without paper/database dependencies."""
    with np.load(path, allow_pickle=False) as arrays:
        if int(arrays["format_version"]) != 1:
            raise ValueError("Expected Figure-4 numeric export format_version=1")
        offsets = np.asarray(arrays["spike_offsets"], dtype=int)
        spikes = np.asarray(arrays["spike_times"], dtype=float)
        if (
            offsets[0] != 0
            or offsets[-1] != len(spikes)
            or np.any(np.diff(offsets) < 0)
        ):
            raise ValueError("Invalid per-unit spike offsets")
        return {
            "time": np.asarray(arrays["position_time"], dtype=float),
            "position": np.column_stack(
                [arrays["position/head_position_x"], arrays["position/head_position_y"]]
            ),
            "speed": np.asarray(arrays["position/head_speed"], dtype=float),
            "spike_times": [
                spikes[start:stop]
                for start, stop in zip(offsets[:-1], offsets[1:], strict=True)
            ],
            "geometry_positions": np.asarray(
                arrays["track_node_positions"], dtype=float
            ),
        }


def contiguous_interval(times, position, speed, max_gap):
    """Longest valid interval; never join visits across missing tracking rows."""
    if (
        times.ndim != 1
        or position.shape != (len(times), 2)
        or speed.shape != times.shape
    ):
        raise ValueError("Invalid tracking array shapes")
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Tracking timestamps must be finite and strictly increasing")
    valid = np.isfinite(position).all(1) & np.isfinite(speed)
    gaps = np.diff(times) > max_gap
    starts = np.flatnonzero(valid & np.r_[True, (~valid[:-1]) | gaps])
    ends = np.flatnonzero(valid & np.r_[(~valid[1:]) | gaps, True]) + 1
    if not len(starts):
        raise ValueError("No valid tracking interval")
    durations = times[ends - 1] - times[starts]
    index = int(np.argmax(durations))
    return (
        int(starts[index]),
        int(ends[index]),
        {
            "tracking_samples": len(times),
            "invalid_tracking_samples": int((~valid).sum()),
            "tracking_gaps": int(gaps.sum()),
            "max_tracking_step_seconds": float(np.diff(times).max()),
            "valid_intervals": len(starts),
            "chosen_interval_seconds": float(durations[index]),
        },
    )


def prepare_observations(
    recording,
    *,
    dt,
    duration,
    max_gap,
    min_rate,
    max_rate,
    max_units,
    unit_selection_seed=0,
):
    min_rate = validate_scalar(min_rate, "min_rate", nonnegative=True)
    max_rate = validate_scalar(max_rate, "max_rate", nonnegative=True)
    max_units = validate_int(max_units, "max_units", positive=True)
    unit_selection_seed = validate_int(
        unit_selection_seed, "unit_selection_seed", nonnegative=True
    )
    if min_rate > max_rate or max_units < 2:
        raise ValueError("Use an ordered rate range and a cap of at least two units")
    times, position, speed = (
        recording["time"],
        recording["position"],
        recording["speed"],
    )
    start, end, exclusions = contiguous_interval(times, position, speed, max_gap)
    stop_time = min(times[end - 1], times[start] + duration)
    n_time = int(np.floor((stop_time - times[start]) / dt))
    if n_time < 2000:
        raise ValueError(
            "Need at least 2000 contiguous bins for fitting and shift controls"
        )
    edges = times[start] + np.arange(n_time) * dt
    centers = edges + dt / 2
    split = int(0.7 * n_time)
    training_stop = edges[split]
    spikes = recording["spike_times"]
    selected = select_units(
        spikes,
        min_rate=min_rate,
        max_rate=max_rate,
        start_time=edges[0],
        end_time=training_stop,
    )
    train_rates = compute_firing_rates(
        spikes, start_time=edges[0], end_time=training_stop
    )
    qualifying = len(selected)
    if qualifying > max_units:
        selected = np.random.default_rng(unit_selection_seed).choice(
            selected, size=max_units, replace=False
        )
    selected = np.sort(selected)
    if len(selected) < 2:
        raise ValueError("Need at least two training-selected units")
    closing_edge = edges[-1] + dt
    cropped_spikes = [
        spikes[n][(spikes[n] >= edges[0]) & (spikes[n] < closing_edge)]
        for n in selected
    ]
    y = bin_spike_times(cropped_spikes, edges, warn_on_drops=False)
    sampled_position = np.column_stack(
        [
            interpolate_to_new_times(
                position[start:end, axis], times[start:end], centers
            )
            for axis in range(2)
        ]
    )
    sampled_speed = interpolate_to_new_times(
        speed[start:end], times[start:end], centers
    )
    exclusions.update(
        {
            "all_units": len(spikes),
            "units_qualifying_on_training_rate": qualifying,
            "selected_units": selected.tolist(),
            "unit_cap": max_units,
            "unit_selection": "training-rate screen, then fixed-seed uniform sampling without replacement; original unit-ID order",
            "unit_selection_seed": unit_selection_seed,
            "selected_unit_training_rates_hz": train_rates[selected].tolist(),
            "cell_type_status": "unclassified; firing-rate screen only",
            "units_below_training_rate_screen": int(np.sum(train_rates < min_rate)),
            "units_above_training_rate_screen": int(np.sum(train_rates > max_rate)),
            "min_training_rate_hz": min_rate,
            "max_training_rate_hz": max_rate,
            "outside_chosen_interval_seconds": float(
                times[-1] - times[0] - n_time * dt
            ),
            "actual_duration_seconds": n_time * dt,
            "start_time_seconds": float(edges[0]),
            "stop_time_seconds": float(closing_edge),
            "split_bin": split,
        }
    )
    return edges, sampled_position, sampled_speed, y, split, selected, exclusions


def switching_diagnostics(model):
    """Posterior edge counts and path dwell, omitting censored endpoint runs."""
    path = np.asarray(model.viterbi_path())
    probability = np.asarray(model.switch_probability_)
    changes = np.flatnonzero(np.diff(path) != 0) + 1
    lengths = np.diff(np.r_[0, changes, len(path)])
    interior = lengths[1:-1]
    duration = len(path) * model.dt
    diagonal = np.diag(np.asarray(model.transition_matrix_))
    return {
        "transition_matrix": np.asarray(model.transition_matrix_).tolist(),
        "implied_geometric_dwell_seconds": [
            float(model.dt / (1 - p)) if p < 1 else None for p in diagonal
        ],
        "absorbing_state_dwell_is_unbounded": (diagonal == 1).tolist(),
        "posterior_expected_switches": float(probability.sum()),
        "posterior_expected_switches_per_second": float(probability.sum() / duration),
        "viterbi_switches": len(changes),
        "viterbi_switches_per_second": len(changes) / duration,
        "interior_viterbi_runs": len(interior),
        "median_interior_viterbi_dwell_seconds": float(np.median(interior) * model.dt)
        if len(interior)
        else None,
        "fraction_interior_runs_at_most_100ms": float(
            np.mean(interior * model.dt <= 0.1)
        )
        if len(interior)
        else None,
        "boundary_convention": "Duration includes all training bins; first/last path runs are censored and excluded from dwell statistics",
    }


def save_plots(model, basis, position, speed, edges, output, unit_ids):
    n_plot = min(len(speed), int(300 / model.dt))
    elapsed = edges[:n_plot] - edges[0]
    fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    axes[0].plot(elapsed[1:], model.switch_probability_[: n_plot - 1], linewidth=0.8)
    axes[0].set_ylabel("Conditional P(switch)")
    axes[1].plot(elapsed, speed[:n_plot], linewidth=0.8)
    axes[1].set(xlabel="Training time (s)", ylabel="Head speed (cm/s)")
    fig.tight_layout()
    fig.savefig(output / "multi_map_ca1_switch_vs_speed.png", dpi=160)
    plt.close(fig)
    x = np.linspace(basis["x_lo"], basis["x_hi"], 60)
    y = np.linspace(basis["y_lo"], basis["y_hi"], 60)
    gx, gy = np.meshgrid(x, y)
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    rates = np.asarray(model.predict_rate_map(evaluate_basis(grid, basis)))
    n_units = min(6, model.n_neurons_)
    fig, axes = plt.subplots(
        model.n_maps, n_units, figsize=(3 * n_units, 3 * model.n_maps), squeeze=False
    )
    for k in range(model.n_maps):
        for n in range(n_units):
            axes[k, n].imshow(
                rates[:, n, k].reshape(gx.shape),
                origin="lower",
                extent=[x[0], x[-1], y[0], y[-1]],
                vmin=0,
                vmax=rates[:, n, :].max(),
            )
            axes[k, n].set_title(f"Unit {unit_ids[n]}, map {k}")
            axes[k, n].scatter(
                position[::50, 0], position[::50, 1], s=1, c="white", alpha=0.2
            )
    fig.suptitle(
        "Plug-in spline rates (Hz); unsupported locations have no field uncertainty"
    )
    fig.tight_layout()
    fig.savefig(output / "multi_map_ca1_rate_maps.png", dpi=160)
    plt.close(fig)


# %%
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, required=True, help="Read-only J16 Figure-4 NPZ export"
    )
    parser.add_argument("--duration", type=float, default=600)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--max-tracking-gap", type=float, default=0.02)
    parser.add_argument("--max-units", type=int, default=32)
    parser.add_argument("--min-rate", type=float, default=0.1)
    parser.add_argument("--max-rate", type=float, default=10)
    parser.add_argument("--unit-selection-seed", type=int, default=0)
    parser.add_argument("--n-interior-knots", type=int, default=6)
    parser.add_argument("--max-iter", type=int, default=50)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--speed-gated",
        action="store_true",
        help="Add a fixed-K speed-transition comparison and hazard table",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "output/multi-map-place-fields/rate-screened-smoke",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=ROOT / "docs/validation/multi-map-place-fields/rate-screened-smoke",
    )
    args = parser.parse_args()
    if (
        args.dt <= 0
        or args.duration <= 0
        or args.max_tracking_gap <= 0
        or args.max_units < 2
    ):
        parser.error("Use positive durations/gap and at least two units")
    for directory in (args.output_dir, args.report_dir):
        if (
            args.input.resolve().parent == directory.resolve()
            or args.input.resolve().parent in directory.resolve().parents
        ):
            parser.error("Outputs must be outside the input directory")
    input_hash = hashlib.sha256(args.input.read_bytes()).hexdigest()
    started = time.perf_counter()
    recording = load_recording(args.input)
    edges, position, speed, counts, split, selected, exclusions = prepare_observations(
        recording,
        dt=args.dt,
        duration=args.duration,
        max_gap=args.max_tracking_gap,
        min_rate=args.min_rate,
        max_rate=args.max_rate,
        max_units=args.max_units,
        unit_selection_seed=args.unit_selection_seed,
    )
    training = position[:split]
    # Quantiles use training only. Bounds use recorded geometry plus 30 cm for
    # head tracking, expanded only by training observations if needed.
    geometry = recording["geometry_positions"]
    lo = np.minimum(geometry.min(0) - 30, training.min(0))
    hi = np.maximum(geometry.max(0) + 30, training.max(0))
    frame = np.array([lo, hi])
    _, basis = build_2d_spline_basis(
        np.vstack([training, frame]),
        args.n_interior_knots,
        knots_x=np.quantile(
            training[:, 0], np.linspace(0.05, 0.95, args.n_interior_knots)
        ),
        knots_y=np.quantile(
            training[:, 1], np.linspace(0.05, 0.95, args.n_interior_knots)
        ),
    )
    design = evaluate_basis(position, basis)
    n_per_dim = args.n_interior_knots + 3
    penalty = 0.1 * np.eye(design.shape[1]) + 0.5 * tensor_spline_difference_penalty(
        n_per_dim
    )
    fitting_started = time.perf_counter()
    rows = fit_over_n_maps(
        design[:split],
        counts[:split],
        args.dt,
        [1, 2, 3],
        held_out=(design[split:], counts[split:]),
        penalty=penalty,
        initialization_seeds=args.seeds,
        fit_kwargs={"max_iter": args.max_iter},
    )
    fit_seconds = time.perf_counter() - fitting_started
    selected_k = select_n_maps(rows, "held_out")
    model = next(row["model"] for row in rows if row["n_maps"] == selected_k)
    speed_transition = None
    if args.speed_gated:
        # The source speed is smoothed tracking, so this is explicitly a
        # retrospective conditional association, not prospective raw sensing.
        scaling = TransitionCovariateScaling.fit(speed[:, None], split)
        standardized_speed = scaling.transform(speed[:, None])
        cov_model = MultiMapPlaceFieldModel(
            selected_k, args.dt, penalty=penalty, seed=model.seed
        ).fit(
            design[:split],
            counts[:split],
            transition_covariates=standardized_speed[:split],
            max_iter=args.max_iter,
        )
        quantiles = np.quantile(speed[:split], [0.1, 0.5, 0.9])
        hazard = np.asarray(
            cov_model.switch_hazard(scaling.transform(quantiles[:, None]))
        )
        speed_transition = dict(
            n_maps=selected_k,
            selection="K and start fixed by constant-transition smoke; no speed-model test selection",
            covariate="exported smoothed speed, destination-bin alignment; retrospective association",
            mean=scaling.mean.tolist(),
            scale=scaling.scale.tolist(),
            transition_weights=np.asarray(cov_model.transition_weights_).tolist(),
            baseline=np.asarray(cov_model.transition_matrix_).tolist(),
            converged=cov_model.converged_,
            held_out_nats=cov_model.score(
                design[split:],
                counts[split:],
                transition_covariates=standardized_speed[split:],
            ),
            training_speed_quantiles=quantiles.tolist(),
            per_bin_switch_hazard=hazard.tolist(),
        )
        print("Speed quantiles and per-map per-bin switch hazards:", flush=True)
        for value, row in zip(quantiles, hazard, strict=True):
            print(f"  speed={value:.3f}: {row.tolist()}", flush=True)
    lags, correlations = lagged_correlation(
        model.switch_probability_, speed[1:split], 50
    )
    null = circular_shift_null(
        model.switch_probability_, speed[1:split], 200, np.random.default_rng(0), 500
    )
    means, standard_deviations = covariate_by_map(
        model.smoothed_map_prob_, speed[:split]
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    save_plots(
        model,
        basis,
        position[:split],
        speed[:split],
        edges[:split],
        args.output_dir,
        selected,
    )
    source_files = [
        Path(__file__).resolve(),
        ROOT / "src/state_space_practice/multi_map_place_field.py",
        ROOT / "src/state_space_practice/simulate_data.py",
        ROOT / "src/state_space_practice/discrete_transitions.py",
        ROOT / "src/state_space_practice/transition_covariates.py",
    ]
    summary = {
        "input_file": args.input.name,
        "input_sha256": input_hash,
        "input_schema": "statespacecheck-paper Figure-4 numeric NPZ v1, read without importing paper code",
        "source_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in source_files
        },
        "settings": {
            "dt_seconds": args.dt,
            "requested_duration_seconds": args.duration,
            "max_tracking_gap_seconds": args.max_tracking_gap,
            "n_interior_knots": args.n_interior_knots,
            "max_iter": args.max_iter,
            "seeds": args.seeds,
            "unit_selection_seed": args.unit_selection_seed,
            "cell_selection_interpretation": "Provisional rate screen; no pyramidal/interneuron labels or place-cell classification",
            "transition_pseudocount": 0.0,
            "penalty": "0.1*I+0.5*second-difference tensor penalty",
        },
        "dimensions": {
            "time_bins": len(counts),
            "training_bins": split,
            "held_out_bins": len(counts) - split,
            "neurons": len(selected),
            "basis_columns": design.shape[1],
        },
        "exclusions": exclusions,
        "basis_bounds_cm": {"lower": lo.tolist(), "upper": hi.tolist()},
        "scores": [
            {key: value for key, value in row.items() if key != "model"}
            | {
                "converged": row["model"].converged_,
                "iterations": row["model"].n_iter_,
                "minimum_occupancy_bins": float(
                    np.min(row["model"].smoothed_map_prob_.sum(0))
                ),
                "switching": switching_diagnostics(row["model"]),
            }
            for row in rows
        ],
        "selected_by_held_out": selected_k,
        "selected_by_bic": select_n_maps(rows, "bic"),
        "speed_gated_comparison": speed_transition,
        "held_out_boundary": "Each held-out sequence starts at its fitted training initial prior; no posterior from target neurons selects a model initialization",
        "speed_alignment": "switch edge t to t+1 aligned with destination-bin speed",
        "behavior": {
            "lags_bins": lags.tolist(),
            "correlations": correlations.tolist(),
            "circular_shift_correlations": null.tolist(),
            "mean_speed_by_map": means.tolist(),
            "std_speed_by_map": standard_deviations.tolist(),
        },
        "runtime": {
            "fit_grid_seconds": fit_seconds,
            "total_seconds": time.perf_counter() - started,
            "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (1024**2 if platform.system() == "Darwin" else 1024),
        },
        "jax": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
        "limits": "Single recording smoke check with an explicit unit cap; not final recurrence/drift validation, field uncertainty, or chronic/GPU qualification",
    }

    # Undefined constant-series correlations are explicit JSON null values.
    def clean(value):
        if isinstance(value, float) and not np.isfinite(value):
            return None
        if isinstance(value, list):
            return [clean(item) for item in value]
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()}
        return value

    summary = clean(summary)
    assert hashlib.sha256(args.input.read_bytes()).hexdigest() == input_hash
    (args.report_dir / "real_data_smoke.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    for row in rows:
        print(
            f"K={row['n_maps']}: BIC={row['bic']:.3f}, held-out LL={row['held_out_log_likelihood']:.3f}",
            flush=True,
        )
    print(
        f"Selected K={selected_k}; grid fit={fit_seconds:.2f}s; peak RSS={summary['runtime']['process_peak_rss_mib']:.1f}MiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
