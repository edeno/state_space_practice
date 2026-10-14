"""Fit-free audit of the frozen barrier controls' true-state context exposure.

This script generates small synthetic recordings and inspects known states only.
It never fits a model, contacts Breeze, or dispatches a benchmark. The truth-state
support fractions describe coverage if the intended maps are correctly recovered;
they are not fitted support fractions or mathematical bounds for incorrect labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_ENABLE_X64", "true")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root", type=Path, default=Path(__file__).resolve().parents[4]
    )
    parser.add_argument("--frozen-source-root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.source_root.resolve()
    sys.path.insert(0, str(root / "src"))

    import numpy as np

    from state_space_practice.multi_map_comparison import ComparisonVisits
    from state_space_practice.multi_map_diagnostics import (
        SharedMapSupport,
        measured_contexts,
    )
    from state_space_practice.simulate.barrier_cycle import (
        BarrierCycleConfig,
        simulate_barrier_cycle,
    )

    manifest_path = root / (
        "docs/validation/multi-map-place-fields/full-phase3/reference-manifest.json"
    )
    manifest = json.loads(manifest_path.read_text())
    protocol = manifest["protocol"]
    source_files = (
        "src/state_space_practice/simulate/barrier_cycle.py",
        "src/state_space_practice/multi_map_diagnostics.py",
        "notebooks/multi_map_phase3_extended.py",
    )
    source = {name: digest(root / name) for name in source_files}
    frozen = (
        {name: digest(args.frozen_source_root / name) for name in source_files}
        if args.frozen_source_root is not None
        else None
    )
    if frozen is not None and source != frozen:
        raise ValueError("Current and supplied frozen source hashes differ")

    def audit(config: dict, *, case: str, role: str) -> dict:
        cfg = BarrierCycleConfig(**config)
        obs, truth = simulate_barrier_cycle(cfg)
        contexts = measured_contexts(obs)
        train_visits = (0, 1, 2, 3, 4, 5)
        train = ComparisonVisits(
            tuple(obs.spatial_design[v] for v in train_visits),
            tuple(obs.counts[v] for v in train_visits),
            tuple(obs.masks[v] for v in train_visits),
            cfg.dt,
            obs.calendar_days[list(train_visits)],
            {},
        )
        gamma = tuple(np.eye(2)[truth.states[v]] for v in train_visits)
        support = SharedMapSupport.fit(
            train,
            tuple(contexts[v] for v in train_visits),
            gamma,
            seconds=protocol["training_support_seconds"],
            visits=protocol["training_support_visits"],
            confidence=protocol["training_map_confidence"],
        )

        def phase(visit_ids: tuple[int, ...]) -> dict:
            by_geometry = {}
            entries = supported = 0
            for v in visit_ids:
                mask = obs.masks[v]
                targets = mask & np.stack(
                    [
                        support.qualified(tuple(int(x) for x in row))
                        for row in contexts[v]
                    ]
                )
                geometry = int(obs.metadata["geometry_epochs"][v])
                row = by_geometry.setdefault(
                    str(geometry), {"entries": 0, "supported_entries": 0}
                )
                row["entries"] += int(mask.sum())
                row["supported_entries"] += int(targets.sum())
                entries += int(mask.sum())
                supported += int(targets.sum())
            for row in by_geometry.values():
                row["fraction"] = row["supported_entries"] / row["entries"]
            return {
                "visits": list(visit_ids),
                "entries": entries,
                "supported_entries": supported,
                "fraction": supported / entries,
                "by_geometry": by_geometry,
            }

        epochs = obs.metadata["geometry_epochs"]
        final = phase((8, 9, 10, 11))
        return {
            "case": case,
            "role": role,
            "seed": cfg.seed,
            "config": config,
            "geometry_epochs": epochs,
            "training_visits_by_geometry": {
                str(epoch): epochs[:6].count(epoch) for epoch in sorted(set(epochs))
            },
            "oracle_validation": phase((6, 7)),
            "oracle_final": final,
            "meets_final_coverage_gate_with_true_states": final["fraction"] >= 0.8,
            "qualified_contexts": sum(
                bool(support.qualified(key).any()) for key in support.exposure
            ),
            "observed_training_contexts": len(support.exposure),
        }

    frozen_controls = []
    for job in manifest["jobs"]:
        config = dict(job["config"])
        if config.get("barrier_mechanism") not in ("return", "map_specific_drift"):
            continue
        config.pop("case_name")
        config.pop("evaluation_role")
        config["mechanism"] = config.pop("barrier_mechanism")
        frozen_controls.append(audit(config, case=job["case"], role=job["role"]))

    validation_duration_checks = []
    for bins in (120, 240):
        for counterbalanced in (False, True):
            for seed in protocol["seed_roles"]["validation"]:
                validation_duration_checks.append(
                    audit(
                        {
                            "seed": seed,
                            "mechanism": "return",
                            "bins_per_trial": bins,
                            "counterbalanced": counterbalanced,
                            "spatial_rank": 4,
                        },
                        case=f"duration-check-{bins}-{'late' if counterbalanced else 'early'}",
                        role="validation",
                    )
                )
    result = {
        "schema": "phase3-barrier-oracle-support-review-v1",
        "scope": "Fit-free true-state context exposure; no fitted recovery, final score selection, remote calls or benchmark dispatch",
        "manifest_sha256": digest(manifest_path),
        "current_source_sha256": source,
        "frozen_source_sha256": frozen,
        "frozen_current_match": source == frozen if frozen is not None else None,
        "support_contract": {
            "seconds": protocol["training_support_seconds"],
            "independent_visits": protocol["training_support_visits"],
            "confidence": protocol["training_map_confidence"],
            "minimum_final_fraction": 0.8,
            "context": "physical bin × direction/stationary × geometry × measured route × phase × speed × registered cell",
        },
        "frozen_controls": frozen_controls,
        "validation_duration_checks": validation_duration_checks,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "out": str(args.out),
                "frozen_controls": len(frozen_controls),
                "validation_duration_checks": len(validation_duration_checks),
                "frozen_current_match": result["frozen_current_match"],
            }
        )
    )


if __name__ == "__main__":
    main()
