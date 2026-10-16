"""Does an earlier population map return? Seed-replicated held-out test.

For each scenario and seed: simulate eight visits and fit static K=1, K=2 and
drifting K=1 fields on visits 0-3. Then score each later query visit (6 and 7)
separately by frozen-field cross-panel prediction on training-supported
targets. A return is called when both hold:

1. **Template gain:** the two learned templates predict the query better than
   either a single map or a continuously drifting map, by more than a margin
   calibrated on null seeds.
2. **Template identity:** the conditioning panels assign the query to a
   template that dominated an earlier training visit but not the most recent
   one. Templates are learned from data; truth enters only the summary.

Query visits re-expressing the most recent map are continuations, not returns.
Seeds are the replication unit.

    run --seeds 0-19                       # evaluation recordings
    run --seeds 100-119 --scenarios later_distinct_map,drift,static_directional
    summarize --calibration-seeds 100-119

(each prefixed by ``python notebooks/multi_map_map_returns.py``). Each result
file records its configuration, seed and commit.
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
from state_space_practice.multi_map_held_out import (
    best_static_fit,
    drift_directions,
    even_odd_panels,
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
# changes per visit or within visits. Scored with the original margins.
LOCAL_SCENARIOS = ("local_independent", "local_grouped", "gain", "shared_noise")
SCENARIOS = (
    "return",
    "mixed",
    "later_distinct_map",
    "drift",
    "static_directional",
    *LOCAL_SCENARIOS,
)
NULL_SCENARIOS = ("later_distinct_map", "drift", "static_directional")
FAMILIES = {"static_k1": (1, 0.0), "static_k2": (2, 0.0), "drift_k1": (1, 0.2)}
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
    identity_mass=0.8,
)
OUTPUT = Path("output/multi-map-place-fields/map-returns")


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


def true_category(states: Any, train_visits: tuple[int, ...], visit: int) -> str:
    """Evaluator-only label: return, continuation, new map or no population state."""
    if states is None:
        return "no_population_state"
    mode = [int(np.bincount(s).argmax()) for s in states]
    earlier, recent = {mode[v] for v in train_visits[:-1]}, mode[train_visits[-1]]
    if mode[visit] == recent:
        return "continuation"
    return "return" if mode[visit] in earlier else "new_map"


def query_template_mass(model: Any, query: Any) -> np.ndarray:
    """Mean conditioning-only posterior per template, averaged over both folds.

    Returns
    -------
    NDArray, shape (n_maps,)
    """
    x, y, mask = query.dense_fit_inputs()
    masses = []
    for conditioning, _ in even_odd_panels(query.n_neurons):
        panel = np.isin(np.arange(query.n_neurons), conditioning)[None]
        posterior = np.asarray(
            model.predict_map_posterior(x, y, obs_mask=mask & panel).smoothed_prob
        ).reshape(-1, model.n_maps)
        masses.append(posterior.mean(0))
    return np.mean(masses, axis=0)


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
    train_visits = config["train_visits"]
    data, heading, base_precision = measured_visits(fixture.observations, train_visits)
    targets, _ = training_supported_targets(
        fixture.observations, data.masks, train_visits
    )
    train = data.take_visits(train_visits)
    precision = config["penalty"] * base_precision
    result: dict[str, Any] = dict(
        scenario=scenario, seed=seed, config=config, commit=commit, queries={}
    )
    static = {}
    for k in (1, 2):
        static[k], attempts = best_static_fit(
            train,
            k,
            precision,
            starts=config["starts"],
            init_windows=config["init_windows"],
            max_iter=config["max_em_iter"],
            max_newton_iter=config["max_newton_iter"],
        )
        result[f"em_k{k}"] = attempts
    references, errors = {}, {}
    for name, (k, q) in FAMILIES.items():
        if static[k] is None:
            errors[name] = "no EM start produced a finite training objective"
            continue
        try:
            references[name] = FieldDriftReference.fit(
                train,
                static[k],
                precision=precision,
                q=q,
                modes=drift_directions(static[k], heading.n_spatial_basis)
                if q
                else None,
                max_iter=config["max_field_iter"],
                max_parameters=10**6,
                curvature=False,
            )
        except Exception as error:
            errors[name] = f"{type(error).__name__}: {error}"
    # Template that dominates each training visit, from the training posterior.
    training_templates = (
        None
        if static[2] is None
        else [
            int(np.argmax(np.asarray(p).mean(0)))
            for p in np.asarray(static[2].smoothed_map_prob_)
        ]
    )
    result["training_templates"] = training_templates
    for visit in config["query_visits"]:
        query = data.take_visits((visit,))
        row: dict[str, Any] = dict(
            truth=true_category(fixture.truth.states, train_visits, visit),
            families={},
        )
        for name in FAMILIES:
            if name in errors:
                row["families"][name] = dict(error=errors[name])
                continue
            try:
                score = panel_score(references[name], query, (targets[visit],))
                row["families"][name] = dict(
                    nats_per_entry=score.nats_per_entry,
                    entries=score.entries,
                    converged=score.converged,
                )
            except Exception as error:
                row["families"][name] = dict(error=f"{type(error).__name__}: {error}")
        if static[2] is not None and training_templates is not None:
            mass = query_template_mass(static[2], query)
            dominant = int(np.argmax(mass))
            row["template_mass"] = mass
            row["earlier_template"] = bool(
                mass[dominant] >= config["identity_mass"]
                and dominant in training_templates[:-1]
                and dominant != training_templates[-1]
            )
        result["queries"][str(visit)] = row
    result["seconds"] = time.perf_counter() - started
    return result


def result_path(output: Path, scenario: str, seed: int, n_neurons: int) -> Path:
    return output / f"{scenario}-n{n_neurons}-seed{seed}.json"


def load(output: Path, scenario: str, n_neurons: int, seeds: list[int]) -> list[dict]:
    paths = [result_path(output, scenario, seed, n_neurons) for seed in seeds]
    return [json.loads(p.read_text()) for p in paths if p.exists()]


def complete(row: dict) -> bool:
    return "earlier_template" in row and all(
        row["families"][f].get("nats_per_entry") is not None
        and row["families"][f].get("converged")
        for f in FAMILIES
    )


def template_gain(row: dict) -> float:
    """Two templates over the better of one map or one drifting map."""
    f = row["families"]
    return float(
        f["static_k2"]["nats_per_entry"]
        - max(f["static_k1"]["nats_per_entry"], f["drift_k1"]["nats_per_entry"])
    )


def summarize(
    output: Path,
    n_neurons: int,
    seeds: list[int],
    calibration_seeds: list[int] | None = None,
) -> dict:
    """Return calls by true query category, with a null-calibrated gain margin."""
    summary: dict[str, Any] = {}
    margin = None
    if calibration_seeds:
        gains = [
            template_gain(q)
            for s in NULL_SCENARIOS
            for r in load(output, s, n_neurons, calibration_seeds)
            for q in r["queries"].values()
            if complete(q)
        ]
        margin = float(np.percentile(gains, 95)) if gains else float("nan")
        summary["template_gain_margin_nats_per_entry"] = margin
    for scenario in SCENARIOS:
        rows = load(output, scenario, n_neurons, seeds)
        if not rows:
            continue
        for visit in sorted({v for r in rows for v in r["queries"]}):
            queries = [r["queries"][visit] for r in rows if visit in r["queries"]]
            done = [q for q in queries if complete(q)]
            entry: dict[str, Any] = dict(
                truth=sorted({q["truth"] for q in queries}),
                recordings=len(queries),
                complete=len(done),
                template_gain=paired_contrast(
                    np.array([template_gain(q) for q in done])
                ),
                earlier_template_fraction=float(
                    np.mean([q["earlier_template"] for q in done])
                )
                if done
                else float("nan"),
            )
            if margin is not None and done:
                entry["return_called_fraction"] = float(
                    np.mean(
                        [
                            q["earlier_template"] and template_gain(q) > margin
                            for q in done
                        ]
                    )
                )
            summary[f"{scenario}/visit{visit}"] = entry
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
        help="summarize: seeds that set the margin (disjoint from --seeds)",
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
    commit = git_commit()  # The code this process imported, even if HEAD moves.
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
