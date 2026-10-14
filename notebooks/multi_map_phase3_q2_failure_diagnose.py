"""Fixed Q2 failure replays with observation-only instrumentation; never refit.

An external watchdog caps each process at60seconds. Curvature replays use the
saved return4300 drift_k2 fold0 seed71; low-ESS replays use drift4300 seeds71/1071.
Every objective, proposal start, sample, draw count and acceptance rule is retained.
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
from multi_map_mechanism_validation import measured_design, panels, save, support_masks
from multi_map_phase3_q2 import (
    PROTOCOL,
    SCHEMA,
    digest,
    measured_hash,
    reference_parameters,
    source_hashes,
    validate_request,
)

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice import multi_map_field_uncertainty as uncertainty
from state_space_practice.simulate.recurrence_mechanisms import (
    MechanismConfig,
    simulate_mechanism,
)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tail_summary(values):
    weights = np.asarray(values["normalized"])
    order = np.argsort(weights)[::-1]
    choices = np.asarray(values["choices"])
    modes = values["modes"]
    result = dict(
        ess=float(1 / np.sum(weights**2)),
        top1_mass=float(weights[order[0]]),
        top5_mass=float(weights[order[:5]].sum()),
        top10_mass=float(weights[order[:10]].sum()),
        draws_for_95percent_mass=int(
            np.searchsorted(np.cumsum(weights[order]), 0.95) + 1
        ),
        components=[
            dict(
                index=i,
                kind="defensive_prior" if i == len(modes) else "fitted_mode",
                draws=int((choices == i).sum()),
                target_mass=float(weights[choices == i].sum()),
            )
            for i in range(len(modes) + 1)
        ],
        top_draws=[
            dict(
                index=int(i),
                component=int(choices[i]),
                weight=float(weights[i]),
                corrected_log_likelihood=float(values["values"][i]),
                log_prior=float(values["log_prior"][i]),
                log_proposal=float(values["log_proposal"][i]),
                log_weight=float(values["log_weights"][i]),
            )
            for i in order[:10]
        ],
        mode_separations=[],
    )
    for a, (mean, covariance, mass) in enumerate(modes):
        for b in range(a):
            delta = mean - modes[b][0]
            result["mode_separations"].append(
                dict(
                    a=a,
                    b=b,
                    euclidean=float(np.linalg.norm(delta)),
                    squared_mahalanobis_a=float(
                        delta @ np.linalg.solve(covariance, delta)
                    ),
                    squared_mahalanobis_b=float(
                        delta @ np.linalg.solve(modes[b][1], delta)
                    ),
                    log_mass_difference=float(mass - modes[b][2]),
                )
            )
    result["logweight_decomposition_max_error"] = float(
        np.max(
            np.abs(
                values["log_weights"]
                - (values["values"] + values["log_prior"] - values["log_proposal"])
            )
        )
    )
    result["likelihood_scope"] = (
        "Exact corrected integrand, including training posterior/prior correction; not count likelihood alone"
    )
    return result


class Observer:
    """Call through unchanged helpers and capture original integral return locals."""

    def __init__(self, result, output):
        self.result, self.output = result, output
        self.current, self.optimizer, self.hessian_point = None, None, None

    def persist(self):
        try:
            save(self.output, self.result)
        except Exception as error:
            self.result.setdefault("observer_errors", []).append(
                f"{type(error).__name__}: {error}"
            )

    def capture(self, frame):
        local = frame.f_locals
        row = self.current
        names = (
            "choices",
            "samples",
            "values",
            "log_prior",
            "log_proposal",
            "log_weights",
            "normalized",
            "components",
            "log_mixture_weights",
            "defensive_density",
            "defensive_center",
            "defensive_factor",
        )
        arrays = {key: np.asarray(local[key]).copy() for key in names if key in local}
        modes = local.get("modes", [])
        if modes:
            arrays.update(
                mode_means=np.stack([m[0] for m in modes]),
                mode_covariances=np.stack([m[1] for m in modes]),
                mode_log_masses=np.array([m[2] for m in modes]),
            )
        row["sampling_reached"] = "samples" in arrays
        if "normalized" in arrays:
            row["tail_concentration"] = tail_summary(local)
        if arrays:
            path = self.output.with_name(
                f"{self.output.stem}-seed{row['seed']}-{row['panel']}.npz"
            )
            temporary = path.with_suffix(".npz.tmp")
            with temporary.open("wb") as stream:
                np.savez(stream, **arrays)
            temporary.replace(path)
            row.update(
                captured_arrays=sorted(arrays),
                arrays_path=str(path),
                arrays_sha256=file_sha(path),
            )
        self.persist()

    @contextmanager
    def installed(self):
        module = uncertainty
        names = (
            "minimize",
            "checked_covariance",
            "qualified_stationarity",
            "gaussian_importance_integral",
            "_importance_kernels",
        )
        originals = {name: getattr(module, name) for name in names}
        previous_profile = sys.getprofile()
        panel_calls = 0

        def profile(frame, event, arg):
            if previous_profile is not None:
                previous_profile(frame, event, arg)
            if (
                event == "return"
                and frame.f_code is originals["gaussian_importance_integral"].__code__
            ):
                try:
                    self.capture(frame)
                except Exception as error:
                    self.result.setdefault("observer_errors", []).append(
                        f"capture: {type(error).__name__}: {error}"
                    )

        def minimize(*args, **kwargs):
            row = dict(
                index=len(self.current["optimizers"]),
                initial_point=np.asarray(args[1]).copy(),
                status="running",
            )
            self.current["optimizers"].append(row)
            self.optimizer = row
            self.persist()
            tick = time.monotonic()
            try:
                value = originals["minimize"](*args, **kwargs)
                row.update(
                    status="returned",
                    success=bool(value.success),
                    scipy_status=int(value.status),
                    message=str(value.message),
                    iterations=int(value.nit),
                    evaluations=int(value.nfev),
                    objective=float(value.fun),
                    point=np.asarray(value.x).copy(),
                    gradient=np.asarray(value.jac).copy(),
                    max_gradient=float(np.max(np.abs(value.jac))),
                )
                return value
            finally:
                row["seconds"] = time.monotonic() - tick
                self.persist()

        def kernels(factory):
            def wrapped(log_likelihood):
                value_grad, hessian, likelihood = factory(log_likelihood)

                def observed_hessian(*args, **kwargs):
                    value = hessian(*args, **kwargs)
                    self.hessian_point = np.asarray(args[0]).copy()
                    return value

                return value_grad, observed_hessian, likelihood

            return wrapped

        def checked(hessian):
            symmetric = (np.asarray(hessian) + np.asarray(hessian).T) / 2
            row = dict(
                point=self.hessian_point, finite=bool(np.isfinite(symmetric).all())
            )
            caller = sys._getframe(1)
            gradient = (
                caller.f_locals.get("gradient")
                if caller.f_code.co_name == "_polish_proposal_mode"
                else getattr(caller.f_locals.get("result"), "jac", None)
            )
            if row["finite"]:
                eigenvalues, vectors = np.linalg.eigh(symmetric)
                row.update(
                    eigenvalues=eigenvalues,
                    minimum_eigenvalue=float(eigenvalues[0]),
                    maximum_eigenvalue=float(eigenvalues[-1]),
                    negative_eigenvalues=int((eigenvalues < 0).sum()),
                    unresolved_eigenvalues=int((eigenvalues <= 1e-8).sum()),
                    eigenvalue_condition=float(eigenvalues[-1] / eigenvalues[0])
                    if eigenvalues[0] > 0
                    else None,
                )
                if gradient is not None:
                    row["gradient_negative_eigenspace_projections"] = vectors[
                        :, eigenvalues < 0
                    ].T @ np.asarray(gradient)
                    row["max_gradient"] = float(np.max(np.abs(gradient)))
            self.optimizer.setdefault("curvatures", []).append(row)
            self.persist()
            try:
                value = originals["checked_covariance"](hessian)
                row["accepted"] = True
                if gradient is not None:
                    step = value @ np.asarray(gradient)
                    row.update(
                        max_newton_step=float(np.max(np.abs(step))),
                        squared_newton_decrement=float(np.asarray(gradient) @ step),
                    )
                return value
            except Exception as error:
                row.update(accepted=False, error=f"{type(error).__name__}: {error}")
                raise
            finally:
                self.persist()

        def stationary(result, covariance):
            accepted = originals["qualified_stationarity"](result, covariance)
            self.optimizer.setdefault("stationarity", []).append(
                dict(
                    success=bool(result.success),
                    accepted=bool(accepted),
                    objective=float(result.fun),
                    max_gradient=float(np.max(np.abs(result.jac))),
                    max_newton_step=float(np.max(np.abs(covariance @ result.jac))),
                    squared_newton_decrement=float(
                        result.jac @ covariance @ result.jac
                    ),
                )
            )
            self.persist()
            return accepted

        def integral(*args, **kwargs):
            nonlocal panel_calls
            rows = self.result.setdefault("normalizers", [])
            row = dict(
                seed=int(kwargs.get("seed", 0)),
                panel="A" if panel_calls == 0 else "AB",
                optimizers=[],
                status="running",
            )
            rows.append(row)
            panel_calls += 1
            self.current = row
            self.persist()
            tick = time.monotonic()
            try:
                value = originals["gaussian_importance_integral"](*args, **kwargs)
                row.update(
                    status="completed",
                    log_normalizer=value.log_normalizer,
                    ess=value.ess,
                    relative_se=value.relative_se,
                    mode_optimizer_diagnostics=value.mode_optimizer_diagnostics,
                )
                return value
            except Exception as error:
                row.update(status="failed", error=f"{type(error).__name__}: {error}")
                raise
            finally:
                row["seconds"] = time.monotonic() - tick
                self.persist()

        observed_kernels = kernels(originals["_importance_kernels"])
        observed_kernels.__wrapped__ = kernels(
            originals["_importance_kernels"].__wrapped__
        )
        replacements = dict(
            minimize=minimize,
            checked_covariance=checked,
            qualified_stationarity=stationary,
            gaussian_importance_integral=integral,
            _importance_kernels=observed_kernels,
        )
        for name, value in replacements.items():
            setattr(module, name, value)
        sys.setprofile(profile)
        try:
            yield self
        finally:
            sys.setprofile(previous_profile)
            for name, value in originals.items():
                setattr(module, name, value)


def reconstruct(journal, freeze, family, fold, seeds):
    result = json.loads(journal.read_bytes())
    sources = source_hashes()
    scenario = result.get("scenario")
    if (
        family != "drift_k2"
        or fold != 0
        or result.get("seed") != 4300
        or scenario not in ("return", "drift")
    ):
        raise ValueError(
            "Only the declared confirmation4300/fold0/drift_k2 failures may be replayed"
        )
    if seeds != ([71] if scenario == "return" else [71, 1071]):
        raise ValueError("Only the declared unchanged MC repeats may be replayed")
    freeze_sha = validate_request(scenario, 4300, "confirmation", sources, freeze)
    if (
        result.get("schema") != SCHEMA
        or result.get("status") != "completed"
        or result.get("role") != "confirmation"
        or result.get("protocol_sha256") != digest(PROTOCOL)
        or digest(result.get("protocol")) != digest(PROTOCOL)
        or result.get("source_hashes") != sources
        or result.get("ending_source_hashes") != sources
        or result.get("source_inventory_sha256") != digest(sources)
        or result.get("source_unchanged_during_run") is not True
        or result.get("freeze_sha256") != freeze_sha
        or result.get("identity_sha256")
        != digest(
            dict(
                scenario=scenario,
                seed=4300,
                role="confirmation",
                protocol=PROTOCOL,
                sources=sources,
            )
        )
    ):
        raise ValueError(
            "Original journal protocol/source/identity/freeze binding mismatch"
        )
    observations = simulate_mechanism(
        MechanismConfig(
            scenario=scenario,
            seed=4300,
            n_neurons=4,
            spatial_rank=4,
            bins_per_visit=1200,
            dt=0.2,
            n_visits=8,
            observation_corruption=False,
        )
    ).observations
    data, _, precision = measured_design(observations, 1, "elapsed")
    data = replace(
        data,
        metadata=data.metadata
        | {"field_probability_algorithm": PROTOCOL["field_probability_algorithm"]},
    )
    train, query = data.take_visits((0, 1, 2, 3)), data.take_visits((6, 7))
    masks, _ = support_masks(
        observations, data.masks, threshold=PROTOCOL["matching_confidence"]
    )
    target_masks = tuple(masks[v] for v in (6, 7))
    if (
        measured_hash(train) != result["training_measured_sha256"]
        or measured_hash(query) != result["query_measured_sha256"]
        or digest(target_masks) != result["target_masks_sha256"]
    ):
        raise ValueError("Original measured data or target mask checksum mismatch")
    row = result["families"][family]
    if row.get("status") != "completed":
        raise ValueError("Original reference fitting did not complete")
    par = row["parameters"]
    model = MultiMapPlaceFieldModel.from_parameters(
        par["model"]["weights"],
        par["model"]["transition"],
        par["model"]["initial"],
        data.dt,
        penalty=PROTOCOL["penalty"] * precision,
    )
    reference = uncertainty.FieldDriftReference(
        model,
        np.asarray(par["modes"]),
        par["q"],
        np.asarray(par["field_transform"]),
        np.asarray(par["training_clocks"]),
        np.asarray(par["posterior_mean"]),
        np.asarray(par["posterior_covariance"]),
        row["training_objective"],
        True,
        train,
    )
    if (
        digest(reference_parameters(reference)) != row["frozen_parameters_sha256"]
        or row.get("frozen_parameters_unchanged") is not True
    ):
        raise ValueError("Original frozen parameter checksum mismatch")
    return result, reference, query, target_masks


def replay_agreement(replay, original):
    if replay["status"] != original.get("status"):
        return dict(matched=False, reason="prediction_status_changed")
    if replay["status"] == "failed":
        return dict(
            matched=replay["error"] == original.get("error"),
            reason="original_exception_text",
        )
    pairs = dict(
        log_likelihood="log_likelihood",
        log_a="log_normalizer_conditioning",
        log_ab="log_normalizer_joint",
        ess_a="ess_conditioning",
        ess_ab="ess_joint",
        mc_se_nats="mc_se_nats",
    )
    differences = {
        key: abs(float(replay[key]) - float(original[other]))
        for key, other in pairs.items()
    }
    return dict(
        matched=bool(
            all(np.isfinite(value) and value <= 1e-8 for value in differences.values())
            and replay["entries"] == original.get("entries")
            and replay["resolved"] == original.get("api_resolved")
        ),
        absolute_differences=differences,
        absolute_tolerance=1e-8,
        entries_equal=replay["entries"] == original.get("entries"),
        api_resolved_equal=replay["resolved"] == original.get("api_resolved"),
    )


def run(journal, family, fold, seeds, output, freeze):
    if output.exists():
        raise ValueError(
            "Preserve previous diagnostics; no automatic retries or overwrite"
        )
    started, sources = time.monotonic(), source_hashes()
    original, reference, query, masks = reconstruct(
        journal, freeze, family, fold, seeds
    )
    result = dict(
        schema="phase3-question2-failure-diagnosis-v1",
        status="running",
        source_hashes=sources,
        diagnostic_source_sha256=file_sha(Path(__file__)),
        input=str(journal),
        input_sha256=file_sha(journal),
        freeze_sha256=file_sha(freeze),
        family=family,
        fold=fold,
        seeds=seeds,
        scenario=original["scenario"],
        training_refits=0,
        prediction_settings_unchanged=True,
        predictions=[],
        normalizers=[],
        parameter_sha256=digest(reference_parameters(reference)),
    )
    save(output, result)
    observer = Observer(result, output)
    a, b = panels(query.n_neurons)[fold]
    for seed in seeds:
        prediction_row = dict(
            seed=seed, collect_state_probabilities=seed == 71, status="running"
        )
        result["predictions"].append(prediction_row)
        result["active_prediction_seed"] = seed
        observer.persist()
        tick = time.monotonic()
        previous_count = len(result["normalizers"])
        try:
            with observer.installed():
                prediction = reference.predict(
                    query,
                    a,
                    b,
                    draws=PROTOCOL["draws"],
                    seed=seed,
                    min_ess=PROTOCOL["min_ess"],
                    collect_state_probabilities=seed == 71,
                    target_masks=masks,
                )
            prediction_row.update(
                status="completed",
                log_likelihood=prediction.log_likelihood,
                log_a=prediction.log_normalizer_conditioning,
                log_ab=prediction.log_normalizer_joint,
                ess_a=prediction.ess_conditioning,
                ess_ab=prediction.ess_joint,
                mc_se_nats=prediction.monte_carlo_se,
                entries=prediction.observed_target_entries,
                resolved=bool(prediction.resolved),
            )
        except Exception as error:
            prediction_row.update(
                status="failed", error=f"{type(error).__name__}: {error}"
            )
        prediction_row["seconds"] = time.monotonic() - tick
        expected = next(
            row
            for row in original["families"][family]["folds"][fold]["repeats"]
            if row["seed"] == seed
        )
        prediction_row["original_replay_agreement"] = replay_agreement(
            prediction_row, expected
        )
        reached = [r["panel"] for r in result["normalizers"][previous_count:]]
        prediction_row["normalizer_panels_reached"] = reached
        prediction_row["normalizers_unexecuted"] = [
            panel for panel in ("A", "AB") if panel not in reached
        ]
        if digest(reference_parameters(reference)) != result["parameter_sha256"]:
            result.update(
                status="invalid_observation",
                fatal_error="Frozen reference parameters changed during replay",
            )
            save(output, result)
            raise ValueError(result["fatal_error"])
        if not prediction_row["original_replay_agreement"]["matched"]:
            result.update(
                status="invalid_observation",
                fatal_error="Prediction replay differs from original frozen result",
            )
            save(output, result)
            raise ValueError(result["fatal_error"])
        observer.persist()
    result.update(
        status="completed",
        total_seconds=time.monotonic() - started,
        source_unchanged_during_run=source_hashes() == sources,
        diagnostic_source_unchanged=file_sha(Path(__file__))
        == result["diagnostic_source_sha256"],
        frozen_parameters_unchanged=digest(reference_parameters(reference))
        == result["parameter_sha256"],
    )
    if (
        result.get("observer_errors")
        or not result["source_unchanged_during_run"]
        or not result["diagnostic_source_unchanged"]
        or not result["frozen_parameters_unchanged"]
    ):
        result["status"] = "invalid_observation"
    save(output, result)
    if result["status"] == "invalid_observation":
        raise ValueError(
            "Diagnostic integrity/observer/source check failed; stop subsequent cases"
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--family", default="drift_k2")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    run(
        args.input,
        args.family,
        args.fold,
        args.seeds,
        args.output,
        args.freeze or args.input.parent / "confirmation-frozen.json",
    )


if __name__ == "__main__":
    main()
