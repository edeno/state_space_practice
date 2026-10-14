# ruff: noqa: E402
"""Bounded numerical audit of two already selected frozen pilot references.

Reconstruct one selected training fit per record; never rerun candidate selection.
Final target counts enter predictive integration only. Preserve every estimate,
failure, and original frozen qualification. Draw-budget/RNG changes are sidecar
numerical audits, not model tuning or replacements for frozen predictions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "notebooks"))
import multi_map_mechanism_validation as analysis

from state_space_practice.multi_map_comparison import ComparisonVisits
from state_space_practice.multi_map_field_uncertainty import (
    FieldDriftReference,
    drift_modes,
)
from state_space_practice.multi_map_place_field import MultiMapPlaceFieldModel
from state_space_practice.simulate.recurrence_mechanisms import (
    MechanismConfig,
    simulate_mechanism,
)


def fingerprint(obs):
    result = hashlib.sha256()
    for array in (
        *obs.spatial_design,
        *obs.counts,
        *obs.masks,
        *obs.heading,
        *obs.speed,
        *obs.stationary,
        *obs.valid_behavior,
        *obs.location_bins,
        obs.calendar_days,
        obs.experience,
        obs.grid_position,
        obs.grid_design,
        obs.spatial_precision,
    ):
        result.update(np.ascontiguousarray(array).tobytes())
    result.update(json.dumps(obs.metadata, sort_keys=True).encode())
    return result.hexdigest()


def reconstruct(record, family):
    if record.get("source_changed_during_run") is not False:
        raise ValueError("Frozen record missing a successful source-change guard")
    protocol = record["protocol"]
    # These are the only current notebook globals used below. Verify equivalence
    # rather than changing its configuration or letting defaults silently drift.
    for key in ("matching_confidence", "support_seconds", "support_visits"):
        if analysis.PROTOCOL[key] != protocol[key]:
            raise ValueError(f"Frozen protocol differs at {key}")
    config = MechanismConfig(**record["config"])
    obs = simulate_mechanism(config).observations
    if fingerprint(obs) != record["input_sha256"]:
        raise ValueError("Regenerated measured inputs differ from frozen fingerprint")
    directional, adapter, prior = analysis.measured_design(obs, 1, "elapsed")
    shared, _ = analysis.support_masks(obs, directional.masks)
    train = directional.take_visits((0, 1, 2, 3))
    final = ComparisonVisits(
        directional.design,
        directional.counts,
        shared,
        directional.dt,
        directional.clocks,
        directional.metadata,
    ).take_visits((5, 6))
    selected = record["selected"][family]
    if "name" not in selected:
        raise ValueError(f"Frozen {family} has no selected training reference")
    warm_family = (
        "static-h1-k2" if family == "continuous-map_uncertainty" else "static-h1-k1"
    )
    frozen_warm = record["selected"][warm_family]
    matched = re.fullmatch(r"static-h1-k([12])-p([\d.]+)-s(\d+)", frozen_warm["name"])
    if matched is None:
        raise ValueError("Unrecognized frozen warm initializer")
    k, strength, initial_seed = int(matched[1]), float(matched[2]), int(matched[3])
    precision = strength * prior
    z, y, mask = train.dense_fit_inputs()
    warm = MultiMapPlaceFieldModel(
        k,
        directional.dt,
        penalty=precision,
        seed=initial_seed,
        init_window_bins=config.bins_per_visit,
        transition_pseudocount=1.0,
    ).fit(z, y, obs_mask=mask, max_iter=protocol["max_em_iterations"], tol=1e-5)
    replay = analysis.scores(warm, final, seed=config.seed + 1990)
    difference = abs(
        replay["nats_per_entry"] - frozen_warm["prediction"]["nats_per_entry"]
    )
    if not warm.converged_ or difference > 1e-7:
        raise ValueError(f"Frozen warm fit replay differs by {difference}")
    if family == "continuous-map_uncertainty":
        if selected["name"] != "continuous-map_uncertainty-independent-elapsed-q0.0":
            raise ValueError("Unsupported uncertain-fields configuration")
        model = FieldDriftReference.fit(
            train,
            warm,
            precision=precision,
            q=0,
            max_iter=protocol["max_drift_iterations"],
            max_parameters=protocol["drift_parameter_cap"],
        )
    elif family == "continuous-within_gain":
        matched_gain = re.fullmatch(
            r"continuous-within_gain-tau([\d.]+)-sigma([\d.]+)", selected["name"]
        )
        if matched_gain is None:
            raise ValueError("Unsupported within-visit gain configuration")
        tau, sigma = float(matched_gain[1]), float(matched_gain[2])
        blocks, clocks, offset = [], [], 0
        for visit, rows in enumerate(directional.design):
            ids = np.floor(
                np.arange(len(rows)) * directional.dt / protocol["gain_block_seconds"]
            ).astype(int)
            blocks.append(ids + offset)
            clocks.extend(
                (
                    obs.calendar_days[visit] * 86400
                    + np.arange(ids.max() + 1) * protocol["gain_block_seconds"]
                ).tolist()
            )
            offset += ids.max() + 1
        metadata = dict(
            directional.metadata, drift_blocks=blocks, drift_clocks=np.asarray(clocks)
        )
        full_train = ComparisonVisits(
            directional.design,
            directional.counts,
            directional.masks,
            directional.dt,
            directional.clocks,
            metadata,
        )
        full_final = ComparisonVisits(
            directional.design,
            directional.counts,
            shared,
            directional.dt,
            directional.clocks,
            metadata,
        )
        train = full_train.take_visits((0, 1, 2, 3))
        final = full_final.take_visits((5, 6))
        model = FieldDriftReference.fit(
            train,
            warm,
            precision=precision,
            modes=drift_modes(
                np.asarray(warm.weights_),
                kind="gain",
                spatial_rank=adapter.n_spatial_basis,
            ),
            q=2 * sigma**2 / tau,
            mean_reversion=1 / tau,
            max_iter=protocol["max_drift_iterations"],
            max_parameters=protocol["drift_parameter_cap"],
        )
    else:
        raise ValueError(f"Unsupported audit family {family}")
    return (
        model,
        final,
        dict(
            family=family,
            selected_name=selected["name"],
            warm_name=frozen_warm["name"],
            warm_replay_score_difference=difference,
            training_parameters=len(model.posterior_mean),
            drift_rank=model.modes.shape[-1],
            q=model.q,
            mean_reversion=model.mean_reversion,
            frozen_prediction=deepcopy(selected["prediction"]),
            input_sha256=record["input_sha256"],
            config=asdict(config),
            protocol=deepcopy(protocol),
            fit_converged=model.converged,
        ),
    )


def score(model, data, protocol, seed, draws, collect_states):
    folds = []
    for index, (a, b) in enumerate(analysis.panels(data.n_neurons)):
        try:
            result = model.predict(
                data,
                a,
                b,
                draws=draws,
                seed=seed + index * 17,
                min_ess=protocol["min_ess"],
                collect_state_probabilities=collect_states,
            )
            folds.append(
                dict(
                    status="estimated",
                    nats=result.log_likelihood,
                    entries=result.observed_target_entries,
                    nats_per_entry=result.nats_per_entry,
                    ess_a=result.ess_conditioning,
                    ess_ab=result.ess_joint,
                    mc_se_nats=result.monte_carlo_se,
                    ambiguity=result.label_ambiguous_mass,
                    proposal_modes_a=result.proposal_modes_conditioning,
                    proposal_modes_ab=result.proposal_modes_joint,
                    resolved=bool(
                        result.resolved
                        and result.observed_target_entries > 0
                        and result.monte_carlo_se / result.observed_target_entries
                        <= protocol["parsimony_margin"] / 2
                    ),
                )
            )
        except Exception as exc:
            folds.append(dict(status="failed", error=f"{type(exc).__name__}: {exc}"))
    if any(row["status"] == "failed" for row in folds):
        return dict(status="failed", resolved=False, folds=folds)
    entries = sum(row["entries"] for row in folds)
    return dict(
        status="estimated",
        resolved=bool(entries) and all(row["resolved"] for row in folds),
        folds=folds,
        entries=entries,
        nats_per_entry=sum(row["nats"] for row in folds) / entries if entries else None,
        mc_se_per_entry=float(np.sqrt(sum(row["mc_se_nats"] ** 2 for row in folds)))
        / entries
        if entries
        else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sources = [
        "notebooks/multi_map_mechanism_validation.py",
        "src/state_space_practice/multi_map_field_uncertainty.py",
        "src/state_space_practice/multi_map_comparison.py",
        "src/state_space_practice/simulate/recurrence_mechanisms.py",
    ]
    hashes = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources}
    output = dict(
        reviewer="/root/phase2_independent_review",
        review_id="phase3-selected-model-stability-20261014",
        audit_only=True,
        candidate_selection_repeated=False,
        practical_margin=0.002,
        source_hashes=hashes,
        records=[],
    )
    started = time.perf_counter()

    def save():
        output["elapsed_seconds"] = time.perf_counter() - started
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")

    for path in args.record:
        record = json.loads(path.read_text())
        family = (
            "continuous-map_uncertainty"
            if record["config"]["scenario"] == "markov_oracle"
            else "continuous-within_gain"
        )
        case = dict(
            path=path.name,
            frozen_record_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            family=family,
            results=[],
        )
        output["records"].append(case)
        try:
            model, data, metadata = reconstruct(record, family)
            case.update(status="reconstructed", metadata=metadata)
        except Exception as exc:
            case.update(
                status="failed_reconstruction", error=f"{type(exc).__name__}: {exc}"
            )
            save()
            print(json.dumps(case), flush=True)
            continue
        model_hash = hashlib.sha256()
        for array in (
            model.posterior_mean,
            model.posterior_covariance,
            model.model.weights_,
            model.model.transition_matrix_,
            model.model.init_map_prob_,
            model.modes,
        ):
            model_hash.update(np.ascontiguousarray(array).tobytes())
        case["fixed_model_sha256"] = model_hash.hexdigest()
        for draws in (256, 1024):
            for offset in (0, 10000, 20000):
                result = score(
                    model,
                    data,
                    record["protocol"],
                    record["config"]["seed"] + 1990 + offset,
                    draws,
                    collect_states=family == "continuous-map_uncertainty",
                )
                result.update(draws=draws, seed_offset=offset)
                if result.get("nats_per_entry") is not None:
                    result["difference_from_frozen"] = (
                        result["nats_per_entry"]
                        - case["metadata"]["frozen_prediction"]["nats_per_entry"]
                    )
                    result["within_practical_margin_of_frozen"] = (
                        abs(result["difference_from_frozen"]) <= 0.002
                    )
                case["results"].append(result)
                save()
                print(
                    json.dumps(
                        dict(path=path.name, draws=draws, offset=offset, result=result)
                    ),
                    flush=True,
                )
        values = [
            r["nats_per_entry"]
            for r in case["results"]
            if r.get("nats_per_entry") is not None
        ]
        case["score_range"] = [min(values), max(values)] if values else None
        case["score_range_width"] = max(values) - min(values) if values else None
        case["all_attempts_resolved"] = all(r["resolved"] for r in case["results"])
        case["all_estimates_within_practical_margin"] = all(
            r.get("within_practical_margin_of_frozen", False) for r in case["results"]
        )
        save()
    assert hashes == {
        p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources
    }
    output["source_changed_during_run"] = False
    save()


if __name__ == "__main__":
    main()
