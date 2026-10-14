"""Correct frozen return qualification without changing fits, scores or selection.

Replay only the already selected static training fit, verify its frozen score,
and require both maps at each contrasted measured context. Legacy calls remain.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import numpy as np

from multi_map_mechanism_validation import (
    PROTOCOL,
    ComparisonVisits,
    MultiMapPlaceFieldModel,
    map_support_fraction,
    measured_input_sha256,
    measured_design,
    panels,
    save,
    score_static_panels,
    scores,
    support_masks,
)
from state_space_practice.simulate.recurrence_mechanisms import (
    MechanismConfig,
    simulate_mechanism,
)


def qualify(record):
    if record.get("source_changed_during_run") is not False:
        raise ValueError("Cannot qualify a changing or incomplete source snapshot")
    legacy = record.get("supported_recurrence_call")
    result = dict(legacy_call=legacy, qualified_call=None, status="pending")
    selected = record.get("selected", {}).get("static-h1-k2", {})
    if "name" not in selected:
        return dict(
            legacy_call=legacy,
            qualified_call=None,
            status="unresolved_reference",
            reason="missing_frozen_K2_reference",
        )
    matched = re.fullmatch(r"static-h1-k2-p([\d.]+)-s(\d+)", selected["name"])
    if matched is None:
        raise ValueError("Unrecognized frozen initializer")
    config = MechanismConfig(**record["config"])
    PROTOCOL["matching_confidence"] = record["protocol"]["matching_confidence"]
    observations = simulate_mechanism(config).observations
    if measured_input_sha256(observations) != record["input_sha256"]:
        raise ValueError("Regenerated measured input hash mismatch")
    directional, _, prior = measured_design(observations, 1, "elapsed")
    shared, _ = support_masks(observations, directional.masks)
    train = directional.take_visits((0, 1, 2, 3))
    final = ComparisonVisits(
        directional.design,
        directional.counts,
        shared,
        directional.dt,
        directional.clocks,
        directional.metadata,
    ).take_visits((5, 6))
    z, y, mask = train.dense_fit_inputs()
    model = MultiMapPlaceFieldModel(
        2,
        directional.dt,
        penalty=float(matched[1]) * prior,
        seed=int(matched[2]),
        init_window_bins=config.bins_per_visit,
        transition_pseudocount=1.0,
    ).fit(
        z, y, obs_mask=mask, max_iter=record["protocol"]["max_em_iterations"], tol=1e-5
    )
    replay = scores(model, final, seed=config.seed + 1990)
    original_score = selected["prediction"]["nats_per_entry"]
    difference = abs(replay["nats_per_entry"] - original_score)
    if not model.converged_ or difference > 1e-7:
        raise ValueError(f"Frozen fit replay mismatch: score difference {difference}")
    integrated = (
        record.get("selected", {})
        .get("continuous-map_uncertainty", {})
        .get("prediction", {})
        .get("folds", [])
    )
    supports = []
    for index, (a, b) in enumerate(panels(config.n_neurons)):
        training = score_static_panels(model, train, a, b).conditioning_probabilities
        query = score_static_panels(model, final, a, b).conditioning_probabilities
        if len(integrated) > index and integrated[index].get(
            "conditioning_probabilities"
        ):
            query = tuple(
                np.asarray(g) for g in integrated[index]["conditioning_probabilities"]
            )
        supports.append(
            map_support_fraction(observations, train, training, query, b, final.masks)
        )
    sufficient = all(
        s["fraction"] is not None
        and s["fraction"] >= 0.8
        and s["map_qualified_target_entries"] >= 100
        for s in supports
    )
    return dict(
        legacy_call=legacy,
        qualified_call=legacy if sufficient else None,
        status="replayed",
        replay_score_difference=difference,
        both_fold_cross_map_support=sufficient,
        support_by_fold=supports,
        reason="legacy_qualifications_retained"
        if sufficient
        else "insufficient_same_context_cross_map_support",
    )


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = {}
    for path in sorted(args.input.glob("*.json")):
        record = json.loads(path.read_text())
        if "config" not in record or "source_changed_during_run" not in record:
            continue
        try:
            result = qualify(record)
        except Exception as error:
            result = dict(
                legacy_call=record.get("supported_recurrence_call"),
                qualified_call=None,
                status="unresolved_replay",
                error=f"{type(error).__name__}: {error}",
            )
        result["frozen_record_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        records[path.name] = result
        save(
            args.output,
            dict(
                version="shared-map-support-contract-correction-v1",
                records=records,
                changes_model_selection=False,
                changes_frozen_scores=False,
            ),
        )
    sources = [Path(__file__), Path("notebooks/multi_map_mechanism_validation.py")]
    save(
        args.output,
        dict(
            version="shared-map-support-contract-correction-v1",
            records=records,
            changes_model_selection=False,
            changes_frozen_scores=False,
            source_hashes={
                str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
            },
            decision_rule="Both compared maps: >=1s in >=2 training visits at the same position/condition/target; >=80% and100 final target entries in both folds. Legacy calls can only stay or become unresolved.",
        ),
    )


if __name__ == "__main__":
    main()
