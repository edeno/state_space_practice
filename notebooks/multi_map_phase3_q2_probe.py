"""One fixed development-only Question2 numerical canary, never a job grid.

Largest joint family only: shared spatial/directional drift amplitudes within
each map. Training uses visits0–3; one A→B integrated prediction uses visits4–5.
Visits6–7 remain held out. A complete scientific comparison needs other families,
both folds, independent integration repeats, validation selection and fresh seeds.
An external process watchdog must enforce the declared180second whole-run budget.
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import hashlib
import json
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np
from multi_map_mechanism_validation import measured_design, panels, save, support_masks

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice import multi_map_field_uncertainty as uncertainty
from state_space_practice.multi_map_comparison import score_static_panels
from state_space_practice.multi_map_field_uncertainty import (
    FieldDriftReference,
    drift_modes,
)
from state_space_practice.simulate.recurrence_mechanisms import (
    MechanismConfig,
    simulate_mechanism,
)

CONFIG = dict(
    schema="phase3-question2-numerical-canary-v1",
    role="development",
    seed=4100,
    scenario="mixed",
    n_neurons=4,
    spatial_rank=4,
    bins_per_visit=1200,
    dt=0.2,
    n_visits=8,
    penalty=0.5,
    starts=[0, 1],
    max_em_iter=100,
    max_drift_iter=300,
    q=0.2,
    draws=512,
    min_ess=16,
    max_parameters=512,
    mc_seed=71,
)


def config(raw):
    if not isinstance(raw, dict) or set(raw) - set(CONFIG) or CONFIG | raw != CONFIG:
        raise ValueError("Canary config must match the fixed development4100 protocol")
    return CONFIG.copy()


def sources():
    root = Path(__file__).resolve().parents[1]
    paths = sorted((root / "src/state_space_practice").rglob("*.py"))
    paths += [Path(__file__), root / "notebooks/multi_map_mechanism_validation.py"]
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in paths
        if "/tests/" not in str(p)
    }


def data_hash(data):
    h = hashlib.sha256()
    for array in (*data.design, *data.counts, *data.masks, data.clocks):
        value = np.ascontiguousarray(array)
        h.update(str((value.shape, value.dtype.str)).encode())
        h.update(value.tobytes())
    h.update(str(data.dt).encode())
    h.update(json.dumps(data.metadata, sort_keys=True).encode())
    return h.hexdigest()


def measured_fixture(cfg):
    """Truth is discarded before returning the measured-only fitting boundary."""
    obs = simulate_mechanism(
        MechanismConfig(
            scenario=cfg["scenario"],
            seed=cfg["seed"],
            n_neurons=cfg["n_neurons"],
            n_visits=cfg["n_visits"],
            bins_per_visit=cfg["bins_per_visit"],
            dt=cfg["dt"],
            spatial_rank=cfg["spatial_rank"],
            observation_corruption=False,
        )
    ).observations
    data, heading, precision = measured_design(obs, 1, "elapsed")
    data = replace(
        data, metadata=data.metadata | {"field_probability_algorithm": "parallel"}
    )
    masks, support = support_masks(obs, data.masks)
    return (
        data.take_visits((0, 1, 2, 3)),
        data.take_visits((4, 5)),
        heading,
        precision,
        masks[4:6],
        support,
    )


def shared_modes(weights, spatial_rank):
    return np.concatenate(
        [
            drift_modes(
                weights,
                kind=kind,
                spatial_rank=spatial_rank,
                shared=True,
                map_specific=True,
            )
            for kind in ("spatial", "directional")
        ],
        axis=-1,
    )


def warm_fit(train, precision, start, cfg):
    x, y, mask = train.dense_fit_inputs()
    return MultiMapPlaceFieldModel(
        2,
        train.dt,
        penalty=cfg["penalty"] * precision,
        seed=start,
        init_window_bins=max(40, train.n_basis + 2),
    ).fit(x, y, obs_mask=mask, max_iter=cfg["max_em_iter"])


def eligible(model):
    return bool(
        model.converged_
        and np.all(model.glm_converged_)
        and np.all(model.glm_supported_)
    )


@contextmanager
def normalizer_trace(result, output):
    """Time unchanged A/AB integral calls; restore the helper even after failure."""
    original = uncertainty.gaussian_importance_integral

    def traced(*args, **kwargs):
        rows = result.setdefault("normalizers", [])
        row = dict(panel="A" if not rows else "AB", status="running")
        rows.append(row)
        save(output, result)
        tick = time.monotonic()
        try:
            value = original(*args, **kwargs)
            row.update(
                status="completed",
                log_normalizer=value.log_normalizer,
                ess=value.ess,
                relative_se=value.relative_se,
                proposal_modes=value.proposal_modes,
            )
            return value
        except Exception as error:
            row.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            row["seconds"] = time.monotonic() - tick
            save(output, result)

    uncertainty.gaussian_importance_integral = traced
    try:
        yield
    finally:
        uncertainty.gaussian_importance_integral = original


def run(cfg, output):
    if output.exists():
        raise ValueError("Preserve previous canary receipts; choose a new output path")
    started, initial_sources = time.monotonic(), sources()
    tick = started
    result = dict(
        config=cfg,
        source_hashes=initial_sources,
        status="running",
        phase="measured_setup",
        qualification_scope="One development numerical probe; no scientific mechanism conclusion",
        query_scope="validation visits4–5 only; heldout visits6–7 never scored or hashed",
        training_visits=[0, 1, 2, 3],
        validation_visits=[4, 5],
        heldout_visits=[6, 7],
        field_probability_algorithm="parallel",
        drift_amplitudes="shared within each map; map-specific",
        wall_budget_seconds=180,
        wall_budget_enforced_by="external whole-process watchdog",
        attempts=[],
    )
    result["identity_sha256"] = hashlib.sha256(
        json.dumps(dict(config=cfg, sources=initial_sources), sort_keys=True).encode()
    ).hexdigest()
    save(output, result)
    try:
        train, validation, heading, precision, target_masks, support = measured_fixture(
            cfg
        )
        result.update(
            training_sha256=data_hash(train),
            validation_sha256=data_hash(validation),
            measured_basis=train.n_basis,
            support=support,
            validation_supported_entries=sum(int(m.sum()) for m in target_masks),
            validation_observed_entries=sum(int(m.sum()) for m in validation.masks),
        )
        candidates = []
        for start in cfg["starts"]:
            tick = time.monotonic()
            row = dict(start=start, status="running")
            result["attempts"].append(row)
            result["phase"] = f"warm_start{start}"
            save(output, result)
            try:
                model = warm_fit(train, precision, start, cfg)
                weights = np.asarray(model.weights_)
                ll = score_static_panels(
                    model, train, (), tuple(range(train.n_neurons))
                ).log_likelihood
                objective = ll - 0.5 * np.einsum(
                    "nbk,bc,nck->", weights, cfg["penalty"] * precision, weights
                )
                row.update(
                    status="fit",
                    seconds=time.monotonic() - tick,
                    qualified=eligible(model),
                    converged=bool(model.converged_),
                    glm_converged=np.asarray(model.glm_converged_),
                    glm_supported=np.asarray(model.glm_supported_),
                    training_objective=float(objective),
                )
                if row["qualified"]:
                    candidates.append((float(objective), model, start))
            except Exception as error:
                row.update(
                    status="failed",
                    error=f"{type(error).__name__}: {error}",
                    seconds=time.monotonic() - tick,
                )
            save(output, result)
        if not candidates:
            raise ValueError(
                "No training-qualified static warm start; stop before joint fitting"
            )
        _, base, chosen_start = max(candidates, key=lambda item: item[0])
        modes = shared_modes(np.asarray(base.weights_), heading.n_spatial_basis)
        result.update(
            selected_start=chosen_start,
            drift_columns=modes.shape[-1],
            training_coordinates=base.weights_.size
            + (len(train.clocks) - 1) * modes.shape[-1],
            predictive_coordinates=base.weights_.size
            + (len(train.clocks) + len(validation.clocks) - 1) * modes.shape[-1],
            phase="joint_training",
        )
        save(output, result)
        tick = time.monotonic()
        reference = FieldDriftReference.fit(
            train,
            base,
            precision=cfg["penalty"] * precision,
            modes=modes,
            q=cfg["q"],
            max_iter=cfg["max_drift_iter"],
            max_parameters=cfg["max_parameters"],
        )
        result.update(
            joint_training_seconds=time.monotonic() - tick,
            joint_converged=bool(reference.converged),
            joint_objective=reference.objective,
        )
        checkpoint = output.with_suffix(".npz")
        temporary = checkpoint.with_suffix(".npz.tmp")
        with temporary.open("wb") as stream:
            np.savez(
                stream,
                weights=reference.model.weights_,
                transition=reference.model.transition_matrix_,
                initial=reference.model.init_map_prob_,
                modes=reference.modes,
                field_transform=reference.field_transform,
                training_clocks=reference.training_clocks,
                posterior_mean=reference.posterior_mean,
                posterior_covariance=reference.posterior_covariance,
                objective=reference.objective,
            )
        temporary.replace(checkpoint)
        result.update(
            checkpoint=str(checkpoint),
            checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            phase="validation_prediction",
        )
        save(output, result)
        conditioning, target = panels(train.n_neurons)[0]
        tick = time.monotonic()
        with normalizer_trace(result, output):
            prediction = reference.predict(
                validation,
                conditioning,
                target,
                draws=cfg["draws"],
                seed=cfg["mc_seed"],
                min_ess=cfg["min_ess"],
                target_masks=target_masks,
            )
        entries = prediction.observed_target_entries
        mc_se = prediction.monte_carlo_se / entries if entries else None
        result.update(
            prediction_seconds=time.monotonic() - tick,
            observed_target_entries=entries,
            log_likelihood=prediction.log_likelihood,
            log_normalizer_conditioning=prediction.log_normalizer_conditioning,
            log_normalizer_joint=prediction.log_normalizer_joint,
            nats_per_entry=prediction.nats_per_entry,
            mc_se_per_entry=mc_se,
            ess_conditioning=prediction.ess_conditioning,
            ess_joint=prediction.ess_joint,
            proposal_modes_conditioning=prediction.proposal_modes_conditioning,
            proposal_modes_joint=prediction.proposal_modes_joint,
            resolved=bool(prediction.resolved),
            conditioning_neurons=conditioning,
            target_neurons=target,
            numerical_gate=bool(
                prediction.resolved and entries and mc_se is not None and mc_se <= 0.001
            ),
            status="prediction_executed",
            phase="finished",
        )
    except Exception as error:
        result.update(
            status="failed",
            error=f"{type(error).__name__}: {error}",
            failed_phase=result["phase"],
            failed_stage_seconds=time.monotonic() - tick,
            numerical_gate=False,
        )
    final_sources = sources()
    result.update(
        source_unchanged_during_run=final_sources == initial_sources,
        ending_source_hashes=final_sources,
        total_seconds=time.monotonic() - started,
    )
    if final_sources != initial_sources:
        result.update(status="invalid_mutating_source", numerical_gate=False)
    save(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = config(json.loads(args.config.read_text()) if args.config else {})
    run(cfg, args.output)


if __name__ == "__main__":
    main()
