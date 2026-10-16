"""Switching, drift or shared rate within spatial-bandit run epochs.

Applies the seed-replicated mechanism comparison to real CA1 recordings. Each
run epoch (sorted separately, so epochs are independent replicates) is split
chronologically into eight chunks of equal trial count. Static, drifting and
shared-rate families with one or two maps are fit on chunks 0-3, and chunks 6-7
are scored by frozen-field cross-panel prediction on training-supported
positions and travel conditions, exactly as in the simulations.

Inputs are the NPZ files written by ``spatial_bandit_export.py``. Position is
represented by piecewise-linear bumps on the track graph (knots shared at
junctions); the field prior is identity plus the knot-graph Laplacian, as in
the simulator. Bins overlapping detected ripples are masked: replay content
is not tied to current position.

    run DATA_DIR
    summarize

(each prefixed by ``python notebooks/multi_map_spatial_bandit.py``).
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

from state_space_practice.multi_map_field_uncertainty import FieldDriftReference
from state_space_practice.multi_map_gain_grid import GainGridReference
from state_space_practice.multi_map_held_out import (
    best_static_fit,
    drift_directions,
    paired_contrast,
    panel_score,
)
from state_space_practice.simulate.mechanism_measurements import (
    measured_visits,
    training_supported_targets,
)
from state_space_practice.simulate.recurrence_mechanisms import MeasuredVisits

FAMILIES = {
    f"{kind}_k{k}": (k, kind) for kind in ("static", "drift", "rate") for k in (1, 2)
}
CONFIG = dict(
    n_chunks=8,
    train_visits=(0, 1, 2, 3),
    query_visits=(6, 7),
    knots_per_edge=3,
    stationary_speed=4.0,
    min_rate_hz=0.5,
    max_rate_hz=10.0,
    penalty=0.5,
    starts=(0, 1),
    # EM initialization windows, converted to bins at the export's bin width.
    init_window_seconds=(8.0, 30.0, 120.0),
    max_em_iter=100,
    max_newton_iter=150,
    max_field_iter=5000,
    drift_q=0.2,
    rate_timescale_seconds=3.0,
    rate_sd=0.6,
    max_rate_iter=500,
)
OUTPUT = Path("output/multi-map-place-fields/spatial-bandit")
# (with, without): best family with the mechanism minus best family without it.
CONTRASTS = {
    "switching": (
        ("static_k2", "drift_k2", "rate_k2"),
        ("static_k1", "drift_k1", "rate_k1"),
    ),
    "drift": (
        ("drift_k1", "drift_k2"),
        ("static_k1", "static_k2", "rate_k1", "rate_k2"),
    ),
    "rate": (
        ("rate_k1", "rate_k2"),
        ("static_k1", "static_k2", "drift_k1", "drift_k2"),
    ),
}


def finite_json(value: Any) -> Any:
    """JSON-ready copy with NumPy values converted and non-finite floats as null."""
    if isinstance(value, dict):
        return {str(k): finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return finite_json(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    return value


def git_commit() -> dict[str, str | bool]:
    root = Path(__file__).resolve().parents[1]
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    return dict(sha=sha, dirty=dirty)


def graph_hat_basis(
    linear_position: np.ndarray,
    edge_order: np.ndarray,
    edge_distance: np.ndarray,
    edge_spacing: float,
    knots_per_edge: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Piecewise-linear bumps on the track graph and their knot-graph precision.

    Knots are the graph nodes plus ``knots_per_edge`` evenly spaced interior
    points per edge; node knots are shared by every edge that meets there, so
    fields are continuous across junctions and the bumps sum to one.

    Returns
    -------
    design : NDArray, shape (n_time, n_knots)
    precision : NDArray, shape (n_knots, n_knots)
        Identity plus the unweighted knot-graph Laplacian.
    node_design : NDArray, shape (n_nodes, n_knots)
        Bump values at the graph nodes.
    """
    n_nodes = int(edge_order.max()) + 1
    starts = np.r_[0.0, np.cumsum(edge_distance + edge_spacing)[:-1]]
    chains = []
    for e, (u, v) in enumerate(edge_order):
        interior = n_nodes + e * knots_per_edge + np.arange(knots_per_edge)
        chains.append(np.r_[u, interior, v])
    n_knots = n_nodes + len(edge_order) * knots_per_edge
    edge = np.clip(np.searchsorted(starts, linear_position, "right") - 1, 0, None)
    along = np.clip(
        (linear_position - starts[edge]) / edge_distance[edge], 0.0, 1.0
    ) * (knots_per_edge + 1)
    left = np.minimum(along.astype(int), knots_per_edge)
    weight = along - left
    chain = np.asarray(chains)[edge]
    design = np.zeros((len(linear_position), n_knots))
    rows = np.arange(len(linear_position))
    design[rows, chain[rows, left]] += 1 - weight
    design[rows, chain[rows, left + 1]] += weight
    adjacency = np.zeros((n_knots, n_knots))
    for c in chains:
        adjacency[c[:-1], c[1:]] = adjacency[c[1:], c[:-1]] = 1.0
    laplacian = np.diag(adjacency.sum(1)) - adjacency
    return design, np.eye(n_knots) + laplacian, np.eye(n_nodes, n_knots)


def epoch_visits(path: Path, config: dict) -> tuple[MeasuredVisits, dict[str, Any]]:
    """Chronological chunks of one epoch as measured visits.

    Units are kept when their training-chunk rate is within the configured band.
    """
    d = np.load(path)
    dt = float(d["bin_width"])
    n_chunks = config["n_chunks"]
    n_trials = len(d["trial_start"])
    chunk = np.minimum(
        (np.maximum(d["trial"], 1) - 1) * n_chunks // n_trials, n_chunks - 1
    )
    train = np.isin(chunk, config["train_visits"])
    rate = d["counts"][train].sum(0) / (train.sum() * dt)
    units = np.flatnonzero(
        (rate >= config["min_rate_hz"]) & (rate <= config["max_rate_hz"])
    )
    design, precision, node_design = graph_hat_basis(
        d["linear_position"],
        d["edge_order"],
        d["edge_distance"],
        float(d["edge_spacing"]),
        config["knots_per_edge"],
    )
    head = np.c_[d["head_x"], d["head_y"]]
    nodes = d["node_position"]
    nearest = np.argmin(np.linalg.norm(head[:, None] - nodes[None], axis=-1), axis=1)
    stationary = d["speed"] < config["stationary_speed"]
    parts = [np.flatnonzero(chunk == c) for c in range(n_chunks)]
    counts = d["counts"][:, units].astype(float)
    masks = ~d["ripple"][:, None] & np.ones(len(units), bool)[None]
    observations = MeasuredVisits(
        tuple(head[p] for p in parts),
        tuple(design[p] for p in parts),
        tuple(np.where(stationary[p], np.nan, d["heading"][p]) for p in parts),
        tuple(stationary[p] for p in parts),
        tuple(d["speed"][p] for p in parts),
        tuple(np.ones(len(p), bool) for p in parts),
        tuple(counts[p] for p in parts),
        tuple(masks[p] for p in parts),
        tuple(nearest[p] for p in parts),
        np.arange(n_chunks, dtype=float),
        np.arange(n_chunks, dtype=float),
        nodes,
        node_design,
        precision,
        dict(
            bin_width_seconds=dt,
            matching_confidence=np.ones((n_chunks, len(units))).tolist(),
        ),
    )
    info = dict(
        units=units,
        n_units=len(units),
        chunk_seconds=[len(p) * dt for p in parts],
        ripple_fraction=float(d["ripple"].mean()),
        stationary_fraction=float(stationary.mean()),
        n_trials=n_trials,
    )
    return observations, info


def run_one(path: Path, config: dict, commit: dict) -> dict:
    started = time.perf_counter()
    obs, info = epoch_visits(path, config)
    data, heading, base_precision = measured_visits(
        obs, config["train_visits"], clock="experience"
    )
    targets, report = training_supported_targets(
        obs, data.masks, config["train_visits"]
    )
    train = data.take_visits(config["train_visits"])
    query = data.take_visits(config["query_visits"])
    target_masks = tuple(targets[v] for v in config["query_visits"])
    precision = config["penalty"] * base_precision
    result: dict[str, Any] = dict(
        epoch=path.stem,
        config=config,
        commit=commit,
        **info,
        supported_cells=report["supported_cells"],
        total_cells=report["total_cells"],
        query_target_entries=int(sum(m.sum() for m in target_masks)),
        query_observed_entries=int(sum(m.sum() for m in query.masks)),
        families={},
    )
    static = {}
    for k in (1, 2):
        tick = time.perf_counter()
        static[k], attempts = best_static_fit(
            train,
            k,
            precision,
            starts=config["starts"],
            init_windows=tuple(
                round(s / data.dt) for s in config["init_window_seconds"]
            ),
            max_iter=config["max_em_iter"],
            max_newton_iter=config["max_newton_iter"],
        )
        result[f"em_k{k}"] = dict(attempts=attempts, seconds=time.perf_counter() - tick)
    if static[2] is not None:
        stay = np.diag(np.asarray(static[2].transition_matrix_))
        result["k2_mean_dwell_seconds"] = (data.dt / (1 - stay)).tolist()
        result["k2_training_occupancy"] = (
            np.concatenate([np.asarray(p) for p in static[2].smoothed_map_prob_])
            .reshape(-1, 2)
            .mean(0)
            .tolist()
        )
    for name, (k, kind) in FAMILIES.items():
        row = result["families"][name] = dict(k=k, kind=kind)
        if static[k] is None:
            row["error"] = "no EM start produced a finite training objective"
            continue
        tick = time.perf_counter()
        try:
            reference = (
                GainGridReference.fit(
                    train,
                    static[k],
                    precision=precision,
                    tau=config["rate_timescale_seconds"],
                    sigma=config["rate_sd"],
                    max_iter=config["max_rate_iter"],
                )
                if kind == "rate"
                else FieldDriftReference.fit(
                    train,
                    static[k],
                    precision=precision,
                    q=config["drift_q"] if kind == "drift" else 0.0,
                    modes=drift_directions(static[k], heading.n_spatial_basis)
                    if kind == "drift"
                    else None,
                    max_iter=config["max_field_iter"],
                    max_parameters=10**6,
                    curvature=False,
                )
            )
            row["fit_seconds"] = time.perf_counter() - tick
            held_out = panel_score(reference, query, target_masks)
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
            continue
        row.update(
            log_likelihood=held_out.log_likelihood,
            entries=held_out.entries,
            nats_per_entry=held_out.nats_per_entry,
            converged=held_out.converged,
            score_seconds=time.perf_counter() - tick - row["fit_seconds"],
        )
    result["seconds"] = time.perf_counter() - started
    return result


def contrast(row: dict, name: str) -> float:
    with_mechanism, without = CONTRASTS[name]
    score = row["families"]
    return float(
        max(score[f]["nats_per_entry"] for f in with_mechanism)
        - max(score[f]["nats_per_entry"] for f in without)
    )


def complete(row: dict) -> bool:
    return all(
        row["families"][f].get("nats_per_entry") is not None
        and row["families"][f].get("converged")
        for f in FAMILIES
    )


def summarize(output: Path) -> dict:
    """Per-epoch contrasts and best families; epochs are the replication unit."""
    rows = [json.loads(p.read_text()) for p in sorted(output.glob("*.json"))]
    done = [r for r in rows if complete(r)]
    return dict(
        epochs=len(rows),
        complete=len(done),
        contrasts_nats_per_entry={
            name: paired_contrast(np.array([contrast(r, name) for r in done]))
            for name in CONTRASTS
        },
        per_epoch={
            r["epoch"]: dict(
                n_units=r["n_units"],
                best_family=max(
                    FAMILIES, key=lambda f: r["families"][f]["nats_per_entry"]
                ),
                contrasts={name: contrast(r, name) for name in CONTRASTS},
                k2_mean_dwell_seconds=r.get("k2_mean_dwell_seconds"),
                k2_training_occupancy=r.get("k2_training_occupancy"),
            )
            for r in done
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("run", "summarize"))
    parser.add_argument("data", type=Path, nargs="?")
    parser.add_argument("--epochs", default="", help="comma-separated name filter")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == "summarize":
        print(json.dumps(finite_json(summarize(args.output)), indent=2))
        return
    commit = git_commit()  # The code this process imported, even if HEAD moves.
    wanted = [e for e in args.epochs.split(",") if e]
    for path in sorted(args.data.glob("*.npz")):
        if wanted and not any(w in path.stem for w in wanted):
            continue
        out = args.output / f"{path.stem}.json"
        if out.exists():
            continue
        result = run_one(path, CONFIG, commit)
        out.write_text(json.dumps(finite_json(result), indent=1) + "\n")
        print(f"{out.name}: {result['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
