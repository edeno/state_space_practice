"""Prediction at positions never visited in training: seed-replicated test.

For each scenario and seed: simulate eight visits of a ring track on which
training visits 0-3 cover only 0-55 cm, then fit one map (or two alternating
maps) on those visits. Each later visit (4-7) is scored by predicting one
neuron panel's counts given the other panel's map posterior, with fields
integrated over a Gaussian (Laplace) field posterior or held fixed at its mode.
Two priors are compared:

- **hand-set:** the fixed field penalty used by the mechanism notebooks;
- **learned:** each neuron's mean log rate unpenalized, and one field-shape
  spread for the population chosen by Laplace evidence.

Scores are per pass (summed counts over a run of bins in one 7.5 cm sector and
travel condition) and per bin, by distance from the trained part of the ring.
Calibration is the share of randomized PITs inside the central 90% interval.
With two maps, the conditioning posterior's accuracy and confidence about the
active map are also reported by distance. Seeds are the replication unit.

    run --seeds 0-19
    summarize --seeds 0-19

(each prefixed by ``python notebooks/multi_map_unvisited_positions.py``).
Each result file records its configuration, seed and commit.
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import subprocess
import time
from itertools import permutations
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

from state_space_practice.multi_map_held_out import (
    best_static_fit,
    even_odd_panels,
    paired_contrast,
)
from state_space_practice.multi_map_pointwise_prediction import (
    PointwisePrediction,
    field_posterior,
    interval_coverage,
    mean_level_precision,
    pointwise_predictive,
    population_prior_scale,
    window_rows,
)
from state_space_practice.simulate.mechanism_measurements import (
    measured_visits,
    training_supported_targets,
)
from state_space_practice.simulate.recurrence_mechanisms import (
    MechanismConfig,
    simulate_mechanism,
)

SCENARIOS = {"sparse_coverage": 1, "sparse_coverage_return": 2}
CONFIG = dict(
    n_neurons=50,
    spatial_rank=16,
    bins_per_visit=1200,
    dt=0.2,
    n_visits=8,
    train_visits=(0, 1, 2, 3),
    query_visits=(4, 5, 6, 7),
    penalty=0.5,
    prior_scales=tuple(np.geomspace(0.25, 8, 16)),
    starts=(0, 1),
    init_windows=(40, 150, 600),
    max_em_iter=100,
    # Weak candidate priors leave untrained basis directions with little curvature;
    # under the solver's relative ridge a high-rate neuron then needs ~3000 steps.
    max_newton_iter=5000,
)
# Distance (cm) from the nearest trained sector: trained, near, middle, far.
BANDS = {"trained": (-1, 0), "near": (0, 10), "middle": (10, 25), "far": (25, 60)}
OUTPUT = Path("output/multi-map-place-fields/unvisited-positions")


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


def sector_distance(trained: np.ndarray) -> np.ndarray:
    """Ring distance (cm) from each of the 16 sectors to the nearest trained one."""
    ring = np.arange(len(trained))
    gap = np.abs(ring[:, None] - ring[None])
    gap = np.minimum(gap, len(trained) - gap)
    return 7.5 * gap[:, trained].min(1)


def band_metrics(rows: list[tuple[PointwisePrediction, np.ndarray]]) -> dict:
    """Calibration, score gain and spread for each distance band.

    ``rows`` pairs a prediction with the distance (cm) of each of its rows.
    """
    out = {}
    for band, (lo, hi) in BANDS.items():
        picked = [
            (r, np.broadcast_to((d > lo) & (d <= hi), r.pit.shape)) for r, d in rows
        ]
        pit = np.concatenate([r.pit[s].ravel() for r, s in picked])
        plug = np.concatenate([r.plug_in_pit[s].ravel() for r, s in picked])
        gain = np.concatenate(
            [
                (r.log_predictive[s] - r.plug_in_log_predictive[s]).ravel()
                for r, s in picked
            ]
        )
        sd = np.concatenate([r.log_rate_sd[s].ravel() for r, s in picked])
        finite = np.isfinite(pit)
        out[band] = dict(
            entries=int(finite.sum()),
            coverage=interval_coverage(pit),
            plug_in_coverage=interval_coverage(plug),
            below_5=float(np.mean(pit[finite] < 0.05)) if finite.any() else None,
            above_95=float(np.mean(pit[finite] > 0.95)) if finite.any() else None,
            log_score_gain=float(np.nanmean(gain)) if finite.any() else None,
            log_rate_sd=float(np.nanmedian(sd)) if finite.any() else None,
        )
    return out


def label_alignment(model: Any, states: tuple, train_visits: tuple) -> tuple:
    """Learned-map permutation that best matches the true training states."""
    learned = [np.asarray(p).argmax(-1) for p in np.asarray(model.smoothed_map_prob_)]
    truth = [states[v] for v in train_visits]
    return max(
        permutations(range(model.n_maps)),
        key=lambda perm: sum(
            np.sum(np.asarray(perm)[g[: len(t)]] == t)
            for g, t in zip(learned, truth, strict=True)
        ),
    )


def run_one(scenario: str, seed: int, config: dict, commit: dict) -> dict:
    started = time.perf_counter()
    n_maps = SCENARIOS[scenario]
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
    obs = fixture.observations
    train_visits = config["train_visits"]
    data, heading, base = measured_visits(obs, train_visits)
    _, report = training_supported_targets(obs, data.masks, train_visits)
    train = data.take_visits(train_visits)
    model, attempts = best_static_fit(
        train,
        n_maps,
        config["penalty"] * base,
        starts=config["starts"],
        init_windows=config["init_windows"],
        max_iter=config["max_em_iter"],
    )
    result: dict[str, Any] = dict(
        scenario=scenario, seed=seed, config=config, commit=commit, em=attempts
    )
    if model is None:
        result["error"] = "no EM start produced a finite training objective"
        return result
    n_spatial = heading.n_spatial_basis
    spatial = np.concatenate(
        [
            z[m.any(1), :n_spatial]
            for z, m in zip(train.design, train.masks, strict=True)
        ]
    )
    spatial_constant, *_ = np.linalg.lstsq(spatial, np.ones(len(spatial)), rcond=None)
    constant = np.r_[spatial_constant, np.zeros(data.n_basis - n_spatial)]
    learned = mean_level_precision(base, constant)
    scale, evidence = population_prior_scale(
        model,
        train,
        learned,
        config["prior_scales"],
        max_newton_iter=config["max_newton_iter"],
    )
    result.update(learned_scale=scale, scale_log_evidence=evidence)
    posteriors = {
        "hand_set": field_posterior(
            model,
            train,
            config["penalty"] * base,
            max_newton_iter=config["max_newton_iter"],
        ),
        "learned": field_posterior(
            model, train, learned / scale**2, max_newton_iter=config["max_newton_iter"]
        ),
    }
    sectors = tuple(b // 4 for b in obs.location_bins)
    trained = report["training_seconds"].sum((1, 2)) > 0  # (16,) sectors
    distance = sector_distance(trained)
    result["trained_sectors"] = np.flatnonzero(trained)
    perm = (
        label_alignment(model, fixture.truth.states, train_visits)
        if n_maps > 1
        else (0,)
    )
    scored: dict[str, dict[str, list]] = {
        p: {"pass": [], "bin": []} for p in posteriors
    }
    identification: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for v in config["query_visits"]:
        z, mask = data.design[v], data.masks[v]
        y = np.where(mask, data.counts[v], 0)
        condition = np.where(
            obs.stationary[v],
            4,
            (
                (np.nan_to_num(obs.heading[v]) + np.pi) % (2 * np.pi) // (np.pi / 2)
            ).astype(int),
        )
        keys = sectors[v] * 5 + condition
        first = np.r_[0, np.flatnonzero(np.diff(keys)) + 1]
        for conditioning, target in even_odd_panels(data.n_neurons):
            panel = np.isin(np.arange(data.n_neurons), conditioning)[None]
            if n_maps == 1:
                map_prob = np.ones((len(z), 1))
            else:
                map_prob = np.asarray(
                    model.predict_map_posterior(
                        z[None], y[None], obs_mask=(mask & panel)[None]
                    ).smoothed_prob
                ).reshape(len(z), n_maps)
                true = np.asarray(perm)[fixture.truth.states[v]]
                identification.append((map_prob, true, distance[sectors[v]]))
            targets = mask & np.isin(np.arange(data.n_neurons), target)[None]
            windows = window_rows(z, y, targets, map_prob, keys, data.dt)
            for name, posterior in posteriors.items():
                scored[name]["pass"].append(
                    (
                        pointwise_predictive(posterior, *windows, seed=seed),
                        distance[sectors[v][first]][:, None],
                    )
                )
                scored[name]["bin"].append(
                    (
                        pointwise_predictive(
                            posterior, z, y, targets, map_prob, data.dt, seed=seed
                        ),
                        distance[sectors[v]][:, None],
                    )
                )
    result["metrics"] = {
        name: {scale_: band_metrics(rows) for scale_, rows in by_scale.items()}
        for name, by_scale in scored.items()
    }
    if identification:
        prob = np.concatenate([p for p, _, _ in identification])
        true = np.concatenate([t for _, t, _ in identification])
        dist = np.concatenate([d for _, _, d in identification])
        result["map_identification"] = {
            band: dict(
                bins=int(sel.sum()),
                accuracy=float(np.mean(prob[sel].argmax(1) == true[sel])),
                confidence=float(np.mean(prob[sel].max(1))),
                true_map_probability=float(np.mean(prob[sel, true[sel]])),
            )
            for band, (lo, hi) in BANDS.items()
            if (sel := (dist > lo) & (dist <= hi)).any()
        }
    result["seconds"] = time.perf_counter() - started
    return result


def result_path(output: Path, scenario: str, seed: int, n_neurons: int) -> Path:
    return output / f"{scenario}-n{n_neurons}-seed{seed}.json"


def summarize(output: Path, n_neurons: int, seeds: list[int]) -> dict:
    """Across-seed means with t intervals, per scenario, prior, scale and band."""
    summary: dict[str, Any] = {}
    for scenario in SCENARIOS:
        rows = [
            json.loads(p.read_text())
            for s in seeds
            if (p := result_path(output, scenario, s, n_neurons)).exists()
        ]
        done = [r for r in rows if "metrics" in r]
        if not rows:
            continue
        entry: dict[str, Any] = dict(
            recordings=len(rows),
            complete=len(done),
            learned_scale=paired_contrast(np.array([r["learned_scale"] for r in done])),
        )
        for prior in ("hand_set", "learned"):
            for scale in ("pass", "bin"):
                for band in BANDS:
                    for metric in (
                        "coverage",
                        "plug_in_coverage",
                        "below_5",
                        "above_95",
                        "log_score_gain",
                        "log_rate_sd",
                    ):
                        values = [
                            r["metrics"][prior][scale][band][metric] for r in done
                        ]
                        values = np.array([v for v in values if v is not None])
                        entry.setdefault(prior, {}).setdefault(scale, {}).setdefault(
                            band, {}
                        )[metric] = paired_contrast(values)
        if any("map_identification" in r for r in done):
            entry["map_identification"] = {
                band: {
                    metric: paired_contrast(
                        np.array(
                            [
                                r["map_identification"][band][metric]
                                for r in done
                                if band in r.get("map_identification", {})
                            ]
                        )
                    )
                    for metric in ("accuracy", "confidence", "true_map_probability")
                }
                for band in BANDS
            }
        summary[scenario] = entry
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
    parser.add_argument("--n-neurons", type=int, default=CONFIG["n_neurons"])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    config = dict(CONFIG, n_neurons=args.n_neurons)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == "summarize":
        summary = summarize(args.output, args.n_neurons, seed_range(args.seeds))
        print(json.dumps(finite_json(summary), indent=2))
        return
    commit = git_commit()  # The code this process imported, even if HEAD moves.
    for scenario in args.scenarios.split(","):
        for seed in seed_range(args.seeds):
            path = result_path(args.output, scenario, seed, args.n_neurons)
            if path.exists():
                continue
            result = run_one(scenario, seed, config, commit)
            path.write_text(json.dumps(finite_json(result), indent=1) + "\n")
            print(
                f"{path.name}: {result.get('seconds', float('nan')):.1f}s", flush=True
            )


if __name__ == "__main__":
    main()
