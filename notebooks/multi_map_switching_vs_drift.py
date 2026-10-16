"""Switching versus continuous change, scored by held-out cross-panel prediction.

For each scenario and seed: simulate a recording, fit six families on the
training visits (static fields, drifting fields, or static fields with a
shared population rate, each with one or two maps), and score the query visits
by cross-panel prediction. Fields stay frozen at the training mode; the map
path is marginalized exactly, the few future drift innovations are integrated
by Laplace, and the population-rate path is summed exactly on a grid. A
mechanism is detected when the best family with it beats the best family
without it by more than a margin set on null calibration seeds. One neuron panel conditions, the other
is scored on positions/directions supported in training. Seeds are the
replication unit; the summary reports paired per-entry differences.

    run --seeds 0-19                       # evaluation recordings
    run --seeds 100-119 --scenarios drift,directional_learning,return
    summarize --calibration-seeds 100-119  # null-calibrated detection margins

(each prefixed by ``python notebooks/multi_map_switching_vs_drift.py``).

Each result file records the configuration, seed and git commit.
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
from state_space_practice.simulate.recurrence_mechanisms import (
    MechanismConfig,
    simulate_mechanism,
)

# No population map: independent or paired field changes, and shared rate
# changes per visit or within visits. Never used to set margins.
LOCAL_SCENARIOS = ("local_independent", "local_grouped", "gain", "shared_noise")
SCENARIOS = ("return", "drift", "directional_learning", "mixed", *LOCAL_SCENARIOS)
FAMILIES = {
    f"{kind}_k{k}": (k, kind) for kind in ("static", "drift", "rate") for k in (1, 2)
}
CONFIG = dict(
    n_neurons=4,
    spatial_rank=4,
    bins_per_visit=1200,
    dt=0.2,
    n_visits=8,
    train_visits=(0, 1, 2, 3),
    query_visits=(6, 7),
    penalty=0.5,
    starts=(0, 1),
    # EM initialization windows in bins (8, 30 and 120 s at dt=0.2).
    init_windows=(40, 150, 600),
    max_em_iter=100,
    max_newton_iter=150,
    max_field_iter=5000,
    drift_q=0.2,
    # Shared log-rate: OU on native bins, library defaults set before these runs.
    rate_timescale_seconds=3.0,
    rate_sd=0.6,
    # Two-map rate fits on shared-rate scenarios at N=50 need about 180.
    max_rate_iter=500,
)
OUTPUT = Path("output/multi-map-place-fields/switching-vs-drift")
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


def run_one(scenario: str, seed: int, config: dict, commit: dict) -> dict:
    started = time.perf_counter()
    fixture = simulate_mechanism(
        MechanismConfig(
            scenario=scenario,
            seed=seed,
            n_neurons=config["n_neurons"],
            spatial_rank=config["spatial_rank"],
            bins_per_visit=config["bins_per_visit"],
            dt=config["dt"],
            n_visits=config["n_visits"],
            observation_corruption=False,
        )
    )
    data, heading, base_precision = measured_visits(
        fixture.observations, config["train_visits"]
    )
    targets, _ = training_supported_targets(
        fixture.observations, data.masks, config["train_visits"]
    )
    train = data.take_visits(config["train_visits"])
    query = data.take_visits(config["query_visits"])
    target_masks = tuple(targets[v] for v in config["query_visits"])
    precision = config["penalty"] * base_precision
    result = dict(
        scenario=scenario,
        seed=seed,
        config=config,
        commit=commit,
        families={},
        query_target_entries=int(sum(m.sum() for m in target_masks)),
        query_observed_entries=int(sum(m.sum() for m in query.masks)),
    )
    static = {}
    for k in (1, 2):
        tick = time.perf_counter()
        static[k], attempts = best_static_fit(
            train,
            k,
            precision,
            starts=config["starts"],
            init_windows=config["init_windows"],
            max_iter=config["max_em_iter"],
            max_newton_iter=config["max_newton_iter"],
        )
        result[f"em_k{k}"] = dict(attempts=attempts, seconds=time.perf_counter() - tick)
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


def result_path(output: Path, scenario: str, seed: int, n_neurons: int) -> Path:
    return output / f"{scenario}-n{n_neurons}-seed{seed}.json"


# Calibration scenarios lacking each mechanism, and the contrast that detects it.
NULLS = {
    "switching": (("drift", "directional_learning"), "switching"),
    "drift": (("return",), "drift"),
    "rate": (("return", "drift", "directional_learning"), "rate"),
}
HAS = {
    "switching": ("return", "mixed"),
    "drift": ("drift", "directional_learning", "mixed"),
    "rate": ("gain", "shared_noise"),
}


def load(output: Path, scenario: str, n_neurons: int, seeds: list[int]) -> list[dict]:
    paths = [result_path(output, scenario, seed, n_neurons) for seed in seeds]
    return [json.loads(p.read_text()) for p in paths if p.exists()]


def complete(row: dict) -> bool:
    return all(
        row["families"][f].get("nats_per_entry") is not None
        and row["families"][f].get("converged")
        for f in FAMILIES
    )


def contrast(row: dict, name: str) -> float:
    with_mechanism, without = CONTRASTS[name]
    score = row["families"]
    return float(
        max(score[f]["nats_per_entry"] for f in with_mechanism)
        - max(score[f]["nats_per_entry"] for f in without)
    )


def margins(output: Path, n_neurons: int, seeds: list[int]) -> dict[str, float]:
    """95th percentile of each detecting contrast where its mechanism is absent.

    Floored at zero, so a family is never detected without predicting better.
    """
    result = {}
    for mechanism, (scenarios, name) in NULLS.items():
        values = [
            contrast(r, name)
            for s in scenarios
            for r in load(output, s, n_neurons, seeds)
            if complete(r)
        ]
        result[mechanism] = (
            max(float(np.percentile(values, 95)), 0.0) if values else np.nan
        )
    return result


def summarize(
    output: Path,
    n_neurons: int,
    seeds: list[int],
    calibration_seeds: list[int] | None = None,
) -> dict:
    """Paired per-entry contrasts across seeds; seeds are the replication unit.

    With calibration seeds, detection margins come only from those seeds and
    are applied to the evaluation seeds.
    """
    summary: dict = {}
    limits = (
        margins(output, n_neurons, calibration_seeds) if calibration_seeds else None
    )
    if limits is not None:
        summary["detection_margins_nats_per_entry"] = limits
    for scenario in SCENARIOS:
        rows = load(output, scenario, n_neurons, seeds)
        if not rows:
            continue
        done = [r for r in rows if complete(r)]
        table = {
            name: paired_contrast(np.array([contrast(r, name) for r in done]))
            for name in CONTRASTS
        }
        best = [
            max(FAMILIES, key=lambda f: r["families"][f]["nats_per_entry"])
            for r in done
        ]
        failures = {
            f: sum(
                r["families"][f].get("nats_per_entry") is None
                or not r["families"][f].get("converged")
                for r in rows
            )
            for f in FAMILIES
        }
        summary[scenario] = dict(
            recordings=len(rows),
            complete=len(done),
            failed_by_family=failures,
            contrasts_nats_per_entry=table,
            best_family_counts={f: best.count(f) for f in FAMILIES},
            median_seconds=float(np.median([r["seconds"] for r in rows])),
        )
        if limits is not None:
            summary[scenario]["detected_fraction"] = {
                mechanism: dict(
                    present=scenario in HAS[mechanism],
                    fraction=float(
                        np.mean(
                            [contrast(r, NULLS[mechanism][1]) > limit for r in done]
                        )
                    ),
                )
                for mechanism, limit in limits.items()
            }
    return summary


def seed_range(text: str) -> list[int]:
    seeds: list[int] = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        seeds.extend(range(int(lo), int(hi or lo) + 1))
    return seeds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("run", "summarize"))
    parser.add_argument("--scenarios", default=",".join(SCENARIOS))
    parser.add_argument("--seeds", default="0-19")
    parser.add_argument(
        "--calibration-seeds",
        default=None,
        help="summarize: seeds that set detection margins (disjoint from --seeds)",
    )
    parser.add_argument("--n-neurons", type=int, default=CONFIG["n_neurons"])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    config = dict(CONFIG, n_neurons=args.n_neurons)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == "summarize":
        seeds = seed_range(args.seeds)
        calibration = (
            seed_range(args.calibration_seeds) if args.calibration_seeds else None
        )
        if calibration and set(calibration) & set(seeds):
            raise ValueError("Calibration and evaluation seeds must be disjoint")
        summary = summarize(args.output, args.n_neurons, seeds, calibration)
        print(json.dumps(finite_json(summary), indent=2))
        return
    # Captured once: the code this process imported, even if HEAD moves later.
    commit = git_commit()
    for scenario in args.scenarios.split(","):
        for seed in seed_range(args.seeds):
            path = result_path(args.output, scenario, seed, args.n_neurons)
            if path.exists():
                continue
            result = run_one(scenario, seed, config, commit)
            path.write_text(json.dumps(finite_json(result), indent=1) + "\n")
            print(f"{path.name}: {result['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
