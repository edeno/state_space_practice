"""Read-only J16 frozen-field comparisons, with one continuous discrete chain.

Uses the existing local export; behavioral laps never become neural reset boundaries.
The conditional target is final activity of trained cells B given held-out A activity
and the known training recording, at the observed locations. No cross-day claim.
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")
import numpy as np
from multi_map_mechanism_validation import PROTOCOL, finite_json, panels, save

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_comparison import (
    ComparisonVisits,
    score_static_panels,
)
from state_space_practice.multi_map_field_uncertainty import (
    FieldDriftReference,
    _sequence_statistics,
    drift_modes,
)
from state_space_practice.place_field_heading import HeadingDesign


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "output/multi-map-place-fields/stationary-real-data/observations.npz"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--neurons", type=int, default=4)
    parser.add_argument("--block-seconds", type=float, default=30.0)
    args = parser.parse_args()
    source_paths = sorted(Path("src/state_space_practice").rglob("*.py")) + [
        Path(__file__),
        Path("notebooks/multi_map_mechanism_validation.py"),
    ]
    source_hashes = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths
    }
    started = time.perf_counter()
    initial_hash = hashlib.sha256(args.input.read_bytes()).hexdigest()
    with np.load(args.input) as source:
        raw = {key: source[key].copy() for key in source.files}
    dt = float(np.median(np.diff(raw["time"])))
    nt = len(raw["time"])
    training_stop = int(0.6 * nt)
    validation_stop = int(0.8 * nt)
    rates = raw["spikes"][:training_stop].sum(0) / (training_stop * dt)
    eligible = np.flatnonzero((rates >= 0.1) & (rates <= 10))
    if len(eligible) < 2:
        raise ValueError("Need two provisionally eligible registered units")
    units = eligible[
        np.linspace(0, len(eligible) - 1, min(args.neurons, len(eligible))).astype(int)
    ]
    y = raw["spikes"][:, units].astype(float)
    spatial, speed = raw["design"], raw["speed"]
    stationary = raw["condition"] == 0
    heading = np.where(raw["condition"] < 0, np.pi, 0.0)
    valid = (
        np.isfinite(spatial).all(1)
        & np.isfinite(speed)
        & np.isfinite(raw["coordinate"])
    )
    mask = np.broadcast_to(valid[:, None], y.shape).copy()
    report = dict(
        input=str(args.input),
        input_sha256=initial_hash,
        selected_unit_ids=raw["unit_ids"][units],
        training_rates_hz=rates[units],
        cell_type="unclassified; provisional training-rate screen .1–10 Hz",
        splits=dict(
            train=[0, training_stop],
            validation=[training_stop, validation_stop],
            final=[validation_stop, nt],
        ),
        bin_width_seconds=dt,
        boundary_semantics="one continuous recording; behavioral traversal IDs never reset the chain",
        protocol=PROTOCOL,
        approximation="Laplace proposal with exact training-density importance correction; finite sampling and mode coverage require qualification",
        limitations=[
            "single session; no cross-day recurrence test",
            "existing tracking features were processed upstream; retrospective conditional smoke",
            "registered-cell quality is unannotated beyond unit IDs and provisional rates",
        ],
        attempts=[],
    )
    models = {}

    def score(model, full_design, start, end, integrated=False):
        folds = []
        for fold, (a, b) in enumerate(panels(len(units))):
            query_mask = mask[training_stop:end].copy()
            query_mask[: max(0, start - training_stop), b] = False
            metadata = {"continues_training": True}
            if integrated:
                query_times = raw["time"][training_stop:end]
                relative = query_times - query_times[0]
                blocks = np.floor(relative / args.block_seconds).astype(int)
                clocks = (
                    query_times[0]
                    - raw["time"][0]
                    + np.arange(blocks.max() + 1) * args.block_seconds
                ) / 60
                metadata.update(drift_blocks=[blocks], drift_clocks=clocks)
            query = ComparisonVisits(
                (full_design[training_stop:end],),
                (y[training_stop:end],),
                (query_mask,),
                dt,
                np.array([(raw["time"][training_stop] - raw["time"][0]) / 60]),
                metadata,
            )
            if integrated:
                prediction = model.predict(
                    query,
                    a,
                    b,
                    draws=PROTOCOL["draws"],
                    seed=771 + fold,
                    min_ess=PROTOCOL["min_ess"],
                )
                folds.append(
                    dict(
                        nats=prediction.log_likelihood,
                        entries=prediction.observed_target_entries,
                        ess_a=prediction.ess_conditioning,
                        ess_ab=prediction.ess_joint,
                        mc_se_nats=prediction.monte_carlo_se,
                        resolved=prediction.resolved
                        and prediction.observed_target_entries > 0
                        and prediction.monte_carlo_se
                        / prediction.observed_target_entries
                        < 0.001,
                    )
                )
            else:
                training = ComparisonVisits(
                    (full_design[:training_stop],),
                    (y[:training_stop],),
                    (mask[:training_stop],),
                    dt,
                    np.array([0.0]),
                )
                _, terminal = _sequence_statistics(
                    training,
                    model.weights_,
                    model.transition_matrix_,
                    model.init_map_prob_,
                )
                prior = np.asarray(terminal @ model.transition_matrix_)[None]
                prediction = score_static_panels(
                    model, query, a, b, initial_probabilities=prior
                )
                folds.append(
                    dict(
                        nats=prediction.log_likelihood,
                        entries=prediction.observed_target_entries,
                        resolved=True,
                    )
                )
        entries = sum(f["entries"] for f in folds)
        return dict(
            folds=folds,
            nats_per_entry=sum(f["nats"] for f in folds) / entries if entries else None,
            resolved=bool(entries) and all(f["resolved"] for f in folds),
        )

    def attempt(name, fit, design, integrated=False):
        begin = time.perf_counter()
        entry = dict(name=name, status="running")
        report["attempts"].append(entry)
        save(args.output, report)
        try:
            model = fit()
            entry["converged"] = (
                model.converged if integrated else bool(model.converged_)
            )
            entry["validation"] = score(
                model, design, training_stop, validation_stop, integrated
            )
            entry["status"] = (
                "qualified"
                if entry["converged"] and entry["validation"]["resolved"]
                else "unresolved"
            )
            if entry["status"] == "qualified":
                models[name] = (model, design, integrated)
        except Exception as error:
            entry.update(status="failed", error=f"{type(error).__name__}: {error}")
        entry["seconds"] = time.perf_counter() - begin
        save(args.output, report)

    directional_adapter = None
    directional_design = None
    precision = None
    for harmonics in (0, 1):
        adapter = HeadingDesign.fit(
            (spatial[:training_stop],),
            (speed[:training_stop],),
            (valid[:training_stop],),
            n_harmonics=harmonics,
        )
        design, _ = adapter.transform(spatial, heading, stationary, speed, valid=valid)
        prior = adapter.precision(np.eye(spatial.shape[1]))
        for k in PROTOCOL["k"]:
            for penalty in PROTOCOL["penalties"]:
                for seed in PROTOCOL["starts"]:
                    attempt(
                        f"static-h{harmonics}-k{k}-p{penalty}-s{seed}",
                        lambda k=k, penalty=penalty, seed=seed, design=design, prior=prior: (
                            MultiMapPlaceFieldModel(
                                k, dt, penalty=penalty * prior, seed=seed
                            ).fit(
                                design[:training_stop],
                                y[:training_stop],
                                obs_mask=mask[:training_stop],
                                max_iter=100,
                                tol=1e-5,
                            )
                        ),
                        design,
                    )
        if harmonics == 1:
            directional_adapter, directional_design, precision = adapter, design, prior

    def best(prefix):
        choices = [
            e
            for e in report["attempts"]
            if e["name"].startswith(prefix) and e["name"] in models
        ]
        return (
            max(choices, key=lambda e: e["validation"]["nats_per_entry"])["name"]
            if choices
            else None
        )

    baseline = best("static-h1-k1")
    multiple = best("static-h1-k2")
    if baseline:
        assert (
            directional_adapter is not None
            and directional_design is not None
            and precision is not None
        )
        train_blocks = np.floor(
            (raw["time"][:training_stop] - raw["time"][0]) / args.block_seconds
        ).astype(int)
        clocks = np.arange(train_blocks.max() + 1) * args.block_seconds / 60
        train = ComparisonVisits(
            (directional_design[:training_stop],),
            (y[:training_stop],),
            (mask[:training_stop],),
            dt,
            np.array([0.0]),
            {"drift_blocks": [train_blocks], "drift_clocks": clocks},
        )
        penalty = float(baseline.split("-p")[1].split("-s")[0])
        operator = np.zeros((spatial.shape[1],) * 2)
        for b in range(len(operator)):
            left, right = max(0, b - 1), min(len(operator) - 1, b + 1)
            operator[b, left], operator[b, right] = (
                -1 / (right - left),
                1 / (right - left),
            )
        for kind in (
            "static_uncertainty",
            "map_uncertainty",
            "directional",
            "spatial",
            "gain",
            "joint",
        ):
            warm_name = multiple if kind in ("joint", "map_uncertainty") else baseline
            if warm_name is None:
                continue
            warm = models[warm_name][0]
            modes = (
                None
                if kind.endswith("uncertainty")
                else drift_modes(
                    np.asarray(warm.weights_),
                    kind="spatial" if kind == "joint" else kind,
                    spatial_rank=spatial.shape[1],
                    spatial_operator=operator,
                )
            )
            for q in [0.0] if kind.endswith("uncertainty") else PROTOCOL["q"]:
                attempt(
                    f"continuous-{kind}-q{q}",
                    lambda warm=warm, modes=modes, q=q: FieldDriftReference.fit(
                        train,
                        warm,
                        precision=penalty * precision,
                        modes=modes,
                        q=q,
                        max_iter=200,
                        max_parameters=768,
                    ),
                    directional_design,
                    True,
                )
    selected = {}
    for family in (
        "static-h0-k1",
        "static-h1-k1",
        "static-h1-k2",
        "static-h1-k3",
        "continuous-static_uncertainty",
        "continuous-map_uncertainty",
        "continuous-directional",
        "continuous-spatial",
        "continuous-gain",
        "continuous-joint",
    ):
        name = best(family)
        if name is None:
            selected[family] = dict(status="unresolved")
            continue
        model, design, integrated = models[name]
        try:
            final = score(model, design, validation_stop, nt, integrated)
            selected[family] = dict(
                name=name,
                status="resolved" if final["resolved"] else "unresolved",
                prediction=final,
            )
        except Exception as error:
            selected[family] = dict(
                name=name,
                status="failed_final",
                error=f"{type(error).__name__}: {error}",
            )
        report["selected"] = selected
        save(args.output, report)
    if hashlib.sha256(args.input.read_bytes()).hexdigest() != initial_hash:
        raise ValueError("Input changed during smoke run")
    report.update(
        selected=selected,
        total_seconds=time.perf_counter() - started,
        peak_host_rss_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        backend=jax.default_backend(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        interpretation="single-session conditional prediction; recurrence across days untested",
    )
    report["source_hashes"] = source_hashes
    report["source_changed_during_run"] = any(
        hashlib.sha256(p.read_bytes()).hexdigest() != source_hashes[str(p)]
        for p in source_paths
    )
    report["software"] = dict(
        jax=jax.__version__,
        numpy=np.__version__,
        x64=jax.config.jax_enable_x64,
        matmul_precision=jax.config.jax_default_matmul_precision,
    )
    if report["source_changed_during_run"]:
        report["interpretation"] = "invalid_mutating_source_snapshot"
    save(args.output, report)
    print(
        json.dumps(
            finite_json(
                dict(
                    seconds=report["total_seconds"],
                    selected={f: e["status"] for f, e in selected.items()},
                )
            )
        )
    )


if __name__ == "__main__":
    main()
