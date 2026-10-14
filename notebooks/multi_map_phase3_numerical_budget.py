"""Pre-freeze draw/seed audit at the largest feasible K3 joint reference shape."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np
from multi_map_mechanism_validation import measured_design, panels, save

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_field_uncertainty import (
    FieldDriftReference,
    drift_modes,
)
from state_space_practice.simulate.recurrence_mechanisms import (
    MechanismConfig,
    simulate_mechanism,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=2101)
    a = p.parse_args()
    if a.seed not in (2100, 2101):
        raise ValueError("Numerical budgets are chosen on validation seeds only")
    obs = simulate_mechanism(
        MechanismConfig(
            scenario="balanced_return",
            seed=a.seed,
            n_neurons=6,
            bins_per_visit=2400,
            dt=0.2,
            spatial_rank=8,
            observation_corruption=False,
            remap_fraction=1,
        )
    ).observations
    data, heading, prior = measured_design(obs, 1, "elapsed")
    train, query = data.take_visits((0, 1, 2, 3)), data.take_visits((5, 6))
    x, y, m = train.dense_fit_inputs()
    result = dict(
        schema="phase3-largest-joint-budget-v3",
        config=dict(
            neurons=6,
            spatial_rank=8,
            k=3,
            train_bins=sum(train.lengths),
            q=0.02,
            clock="elapsed",
            map_specific=True,
        ),
        expected_predictions=12,
        attempts=[],
        status="running",
    )
    save(a.out, result)
    try:
        t = time.perf_counter()
        base = MultiMapPlaceFieldModel(
            3,
            data.dt,
            penalty=0.5 * prior,
            seed=0,
            init_window_bins=max(40, data.n_basis + 2),
        ).fit(x, y, obs_mask=m, max_iter=60)
        modes = drift_modes(
            np.asarray(base.weights_),
            kind="spatial",
            spatial_rank=heading.n_spatial_basis,
            map_specific=True,
        )
        model = FieldDriftReference.fit(
            train, base, precision=0.5 * prior, modes=modes, q=0.02, max_parameters=768
        )
        result.update(
            fit_seconds=time.perf_counter() - t,
            training_coordinates=len(model.posterior_mean),
            query_coordinates=len(model.posterior_mean)
            + modes.shape[-1] * len(query.clocks),
            base_converged=bool(base.converged_),
        )
        for draws in (512, 2048, 8192):
            for seed in (71, 83):
                for fold, (conditioning, target) in enumerate(panels(6)):
                    entry = dict(
                        name=f"draws{draws}-seed{seed}-fold{fold}",
                        draws=draws,
                        mc_seed=seed,
                        fold=fold,
                        status="running",
                    )
                    result["attempts"].append(entry)
                    save(a.out, result)
                    t = time.perf_counter()
                    try:
                        prediction = model.predict(
                            query,
                            conditioning,
                            target,
                            draws=draws,
                            seed=seed,
                            min_ess=16,
                            collect_state_probabilities=True,
                        )
                        entry.update(
                            status="executed",
                            nats_per_entry=prediction.log_likelihood
                            / prediction.observed_target_entries,
                            mc_se_per_entry=prediction.monte_carlo_se
                            / prediction.observed_target_entries,
                            ess_a=prediction.ess_conditioning,
                            ess_ab=prediction.ess_joint,
                            resolved=prediction.resolved,
                            state_probabilities=[
                                g.tolist()
                                for g in prediction.conditioning_probabilities
                            ],
                            ambiguous_label_mass=prediction.label_ambiguous_mass,
                        )
                    except Exception as error:
                        entry.update(
                            status="failed", error=f"{type(error).__name__}: {error}"
                        )
                    entry["seconds"] = time.perf_counter() - t
                    save(a.out, result)
        folds = []
        for fold in (0, 1):
            rows = [
                r
                for r in result["attempts"]
                if r["fold"] == fold and r["status"] == "executed"
            ]
            spread = (
                max(r["nats_per_entry"] for r in rows)
                - min(r["nats_per_entry"] for r in rows)
                if rows
                else None
            )
            allowance = 2 * max(r["mc_se_per_entry"] for r in rows) if rows else None
            probability_spread = (
                max(
                    float(
                        np.max(
                            np.abs(
                                np.asarray(a["state_probabilities"])
                                - np.asarray(b["state_probabilities"])
                            )
                        )
                    )
                    for a in rows
                    for b in rows
                )
                if rows
                else None
            )
            folds.append(
                dict(
                    fold=fold,
                    predictions=len(rows),
                    spread=spread,
                    numerical_allowance=allowance,
                    state_probability_max_spread=probability_spread,
                    qualified=len(rows) == 6
                    and all(r["resolved"] for r in rows)
                    and spread + allowance <= 0.002,
                    state_qualified=len(rows) == 6
                    and probability_spread <= 0.05
                    and all(
                        r["ess_a"] >= 256 and r["ambiguous_label_mass"] <= 0.05
                        for r in rows
                    ),
                )
            )
        result.update(
            status="executed",
            folds=folds,
            qualified=bool(base.converged_ and all(row["qualified"] for row in folds)),
            scope="Fixed validation model; draws/seeds vary without retuning fields/hyperparameters. Failure remains an unmet numerical gate. Pooled targets stress the program even when scientific common support is empty.",
        )
    except Exception as error:
        result.update(
            status="failed", qualified=False, error=f"{type(error).__name__}: {error}"
        )
    save(a.out, result)


if __name__ == "__main__":
    main()
