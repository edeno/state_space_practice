"""One opt-in Q2 development repair pilot from archived fitted references.

Historical journals retain their original source binding. A separate candidate
freeze binds the new runtime and this pilot. No training is rerun; changed scores
are development observations, not new confirmation evidence. External watchdogs
enforce each process cap and the180second campaign allowance.
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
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
    prediction_record,
    reference_parameters,
    repeat_check,
    source_hashes,
)
from multi_map_phase3_q2_failure_diagnose import Observer, file_sha

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice import multi_map_field_uncertainty as uncertainty
from state_space_practice.simulate.recurrence_mechanisms import (
    MechanismConfig,
    simulate_mechanism,
)

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_DIRECTORY = "docs/validation/multi-map-place-fields/question-2-switching-drift"
STRATEGY = "robust"


def archived_bytes(commit, path):
    if commit != "bab4af0":
        raise ValueError(
            "Original source archive must be the declared immutable Q2 commit"
        )
    return subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT)


def validate_bindings(raw, freeze):
    original = json.loads(raw)
    scenario = original.get("scenario")
    if scenario not in ("return", "drift") or original.get("seed") != 4300:
        raise ValueError(
            "Only the declared development reuse of confirmation4300 failures is admitted"
        )
    commit = freeze.get("original_archive_commit", "bab4af0")
    archived = archived_bytes(
        commit, f"{ARCHIVE_DIRECTORY}/confirmation-4300-{scenario}.json"
    )
    old_freeze_bytes = archived_bytes(
        commit, f"{ARCHIVE_DIRECTORY}/confirmation-frozen.json"
    )
    old = json.loads(old_freeze_bytes)
    if raw != archived:
        raise ValueError(
            "Historical journal differs from the immutable archived recording"
        )
    old_sources = old["source_hashes"]
    if (
        original.get("schema") != SCHEMA
        or original.get("status") != "completed"
        or original.get("role") != "confirmation"
        or digest(original.get("protocol")) != digest(PROTOCOL)
        or original.get("protocol_sha256") != digest(PROTOCOL)
        or old.get("protocol_sha256") != digest(PROTOCOL)
        or original.get("source_hashes") != old_sources
        or original.get("ending_source_hashes") != old_sources
        or original.get("source_inventory_sha256") != digest(old_sources)
        or old.get("source_inventory_sha256") != digest(old_sources)
        or original.get("source_unchanged_during_run") is not True
        or original.get("freeze_sha256") != hashlib.sha256(old_freeze_bytes).hexdigest()
        or original.get("identity_sha256")
        != digest(
            dict(
                scenario=scenario,
                seed=4300,
                role="confirmation",
                protocol=PROTOCOL,
                sources=old_sources,
            )
        )
    ):
        raise ValueError("Historical protocol/source/identity/freeze binding mismatch")
    runtime = source_hashes()
    changed_path = "src/state_space_practice/multi_map_field_uncertainty.py"
    for path in (
        changed_path,
        "notebooks/multi_map_phase3_q2.py",
        "notebooks/multi_map_mechanism_validation.py",
    ):
        if hashlib.sha256(archived_bytes(commit, path)).hexdigest() != old_sources.get(
            path
        ):
            raise ValueError(
                "Archived original numerical/runner/helper bytes do not match the historical inventory"
            )
    if set(runtime) != set(old_sources) or any(
        runtime[path] != old_sources[path] for path in runtime if path != changed_path
    ):
        raise ValueError(
            "Unapproved runtime change outside the opt-in numerical module"
        )
    frozen_sources = freeze.get("runtime_source_hashes", freeze.get("source_hashes"))
    frozen_inventory = freeze.get(
        "runtime_source_inventory_sha256", freeze.get("source_inventory_sha256")
    )
    if (
        frozen_sources != runtime
        or frozen_inventory != digest(runtime)
        or freeze.get("pilot_source_sha256") != file_sha(Path(__file__))
        or freeze.get("proposal_strategy") != STRATEGY
    ):
        raise ValueError("New candidate runtime/pilot/strategy freeze binding mismatch")
    helper = "notebooks/multi_map_phase3_q2_failure_diagnose.py"
    if (ROOT / helper).read_bytes() != archived_bytes(commit, helper):
        raise ValueError("Observation helper changed from its reviewed archived source")
    return (
        original,
        runtime,
        dict(
            original_archive_commit=commit,
            original_journal_sha256=hashlib.sha256(raw).hexdigest(),
            original_source_inventory_sha256=digest(old_sources),
            original_freeze_sha256=hashlib.sha256(old_freeze_bytes).hexdigest(),
        ),
    )


def reconstruct(original, family):
    scenario = original["scenario"]
    obs = simulate_mechanism(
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
    data, _, precision = measured_design(obs, 1, "elapsed")
    data = replace(
        data,
        metadata=data.metadata
        | {"field_probability_algorithm": PROTOCOL["field_probability_algorithm"]},
    )
    train, query = data.take_visits((0, 1, 2, 3)), data.take_visits((6, 7))
    masks, _ = support_masks(obs, data.masks, threshold=PROTOCOL["matching_confidence"])
    targets = tuple(masks[v] for v in (6, 7))
    if (
        measured_hash(train) != original["training_measured_sha256"]
        or measured_hash(query) != original["query_measured_sha256"]
        or digest(targets) != original["target_masks_sha256"]
    ):
        raise ValueError("Original measured data/mask binding mismatch")
    row = original["families"][family]
    if (
        row.get("status") != "completed"
        or row.get("frozen_parameters_unchanged") is not True
    ):
        raise ValueError("Original fitted reference did not finish unchanged")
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
    if digest(reference_parameters(reference)) != row["frozen_parameters_sha256"]:
        raise ValueError("Original parameter binding mismatch")
    return reference, query, targets


def mixture_summary(local):
    weights, choices, modes = local["normalized"], local["choices"], local["modes"]
    order = np.argsort(weights)[::-1]
    count = len(modes)
    return dict(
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
                kind="gaussian_mode"
                if i < count
                else "student_t_mode"
                if i < 2 * count
                else "defensive_prior",
                draws=int((choices == i).sum()),
                target_mass=float(weights[choices == i].sum()),
            )
            for i in range(2 * count + 1)
        ],
        logweight_decomposition_max_error=float(
            np.max(
                np.abs(
                    local["log_weights"]
                    - (local["values"] + local["log_prior"] - local["log_proposal"])
                )
            )
        ),
    )


class RepairObserver(Observer):
    def capture(self, frame):
        local, row = frame.f_locals, self.current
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
            "probabilities",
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
            row["tail_concentration"] = mixture_summary(local)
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
        with super().installed():
            original_minimize = uncertainty.minimize
            original_integral = uncertainty.gaussian_importance_integral

            def minimize(*args, **kwargs):
                index = len(self.current["optimizers"])
                try:
                    return original_minimize(*args, **kwargs)
                finally:
                    self.current["optimizers"][index]["method"] = kwargs.get("method")
                    self.current["optimizers"][index]["optimizer_role"] = (
                        "requested_start"
                        if kwargs.get("method") == "L-BFGS-B"
                        else "same_start_fallback"
                    )
                    self.persist()

            def integral(*args, **kwargs):
                try:
                    value = original_integral(*args, **kwargs)
                    self.current["proposal_metadata"] = value.proposal_metadata
                    self.persist()
                    return value
                except Exception as error:
                    if hasattr(error, "optimizer_diagnostics"):
                        self.current["mode_optimizer_diagnostics"] = (
                            error.optimizer_diagnostics
                        )
                        self.persist()
                    raise

            uncertainty.minimize, uncertainty.gaussian_importance_integral = (
                minimize,
                integral,
            )
            try:
                yield self
            finally:
                uncertainty.minimize, uncertainty.gaussian_importance_integral = (
                    original_minimize,
                    original_integral,
                )


def run(journal, family, fold, seeds, output, freeze_path):
    if output.exists():
        raise ValueError(
            "Preserve previous pilot attempts; no overwrite or automatic retry"
        )
    started = time.monotonic()
    frozen_bytes = freeze_path.read_bytes()
    freeze = json.loads(frozen_bytes)
    original, runtime, archive = validate_bindings(journal.read_bytes(), freeze)
    if (
        family != "drift_k2"
        or fold != 0
        or seeds != ([71] if original["scenario"] == "return" else [71, 1071])
    ):
        raise ValueError(
            "Only the predeclared family/fold/repeats may be reused as development"
        )
    reference, query, masks = reconstruct(original, family)
    parameter_sha = digest(reference_parameters(reference))
    result = dict(
        schema="phase3-question2-development-repair-pilot-v1",
        status="running",
        evidence_role="development_reuse_of_failed_confirmation",
        claim_scope="Numerical repair pilot; changed scores are not fresh scientific confirmation",
        training_refits=0,
        source_hashes=runtime,
        source_inventory_sha256=digest(runtime),
        pilot_source_sha256=file_sha(Path(__file__)),
        candidate_freeze_sha256=hashlib.sha256(frozen_bytes).hexdigest(),
        archive_bindings=archive,
        family=family,
        fold=fold,
        seeds=seeds,
        scenario=original["scenario"],
        proposal_strategy=STRATEGY,
        parameter_sha256=parameter_sha,
        predictions=[],
        normalizers=[],
    )
    save(output, result)
    observer = RepairObserver(result, output)
    a, b = panels(query.n_neurons)[fold]
    entries = sum(int(m[:, b].sum()) for m in masks)
    for seed in seeds:
        row = dict(seed=seed, status="running", collect_state_probabilities=seed == 71)
        result["predictions"].append(row)
        observer.persist()
        count, tick = len(result["normalizers"]), time.monotonic()
        try:
            with observer.installed():
                prediction = reference.predict(
                    query,
                    a,
                    b,
                    draws=PROTOCOL["draws"],
                    seed=seed,
                    min_ess=PROTOCOL["min_ess"],
                    target_masks=masks,
                    collect_state_probabilities=seed == 71,
                    proposal_strategy=STRATEGY,
                )
            row.update(status="completed", **prediction_record(prediction, entries))
            row["training_label_alignment_qualified"] = bool(
                seed == 71
                and row["numerical_resolved"]
                and prediction.label_ambiguous_mass
                <= PROTOCOL["maximum_label_ambiguity"]
                and original["families"][family]["warm_boundary"][
                    "prior_only_field_count"
                ]
                == 0
            )
        except Exception as error:
            row.update(
                status="failed",
                numerical_resolved=False,
                error=f"{type(error).__name__}: {error}",
            )
        row.update(
            seconds=time.monotonic() - tick,
            normalizer_panels_reached=[
                r["panel"] for r in result["normalizers"][count:]
            ],
        )
        row["normalizers_unexecuted"] = [
            panel
            for panel in ("A", "AB")
            if panel not in row["normalizer_panels_reached"]
        ]
        if digest(reference_parameters(reference)) != parameter_sha:
            result.update(
                status="invalid_observation", fatal_error="Frozen reference changed"
            )
            save(output, result)
            raise ValueError(result["fatal_error"])
        observer.persist()
    result.update(
        status="completed",
        total_seconds=time.monotonic() - started,
        repeat_agreement=repeat_check(result["predictions"])
        if len(seeds) == 2
        else dict(resolved=None, reason="one_fixed_repeat_only"),
        source_unchanged_during_run=source_hashes() == runtime,
        pilot_source_unchanged=file_sha(Path(__file__))
        == result["pilot_source_sha256"],
        frozen_parameters_unchanged=digest(reference_parameters(reference))
        == parameter_sha,
    )
    if result.get("observer_errors") or not all(
        result[key]
        for key in (
            "source_unchanged_during_run",
            "pilot_source_unchanged",
            "frozen_parameters_unchanged",
        )
    ):
        result["status"] = "invalid_observation"
    save(output, result)
    if result["status"] == "invalid_observation":
        raise ValueError("Pilot source/reference/observer integrity failed")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--family", default="drift_k2")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    args = parser.parse_args()
    run(args.input, args.family, args.fold, args.seeds, args.output, args.freeze)


if __name__ == "__main__":
    main()
