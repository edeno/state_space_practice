"""Read-only reporting must preserve source bindings and incomplete denominators."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from state_space_practice.multi_map_comparison import ComparisonVisits

NOTEBOOKS = Path(__file__).resolve().parents[3] / "notebooks"
sys.path.insert(0, str(NOTEBOOKS))
SPEC = importlib.util.spec_from_file_location(
    "phase3_q2_report", NOTEBOOKS / "multi_map_phase3_q2_report.py"
)
assert SPEC is not None and SPEC.loader is not None
reporter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reporter)


def partial_record(scenario, sources, freeze_sha):
    return dict(
        schema=reporter.SCHEMA,
        scenario=scenario,
        seed=4300,
        role="confirmation",
        protocol=reporter.PROTOCOL,
        protocol_sha256=reporter.digest(reporter.PROTOCOL),
        source_hashes=sources,
        source_inventory_sha256=reporter.digest(sources),
        freeze_sha256=freeze_sha,
        status="running",
        families={},
        identity_sha256=reporter.digest(
            dict(
                scenario=scenario,
                seed=4300,
                role="confirmation",
                protocol=reporter.PROTOCOL,
                sources=sources,
            )
        ),
    )


def test_incomplete_paired_truths_count_one_seed_and_preserve_missing_families(
    monkeypatch, tmp_path
):
    sources = {"source.py": "frozen"}
    monkeypatch.setattr(reporter, "source_hashes", lambda: sources)
    monkeypatch.setattr(
        reporter.MultiMapPlaceFieldModel,
        "fit",
        lambda *a, **k: pytest.fail("report must never fit"),
    )
    freeze = tmp_path / "freeze.json"
    reporter.save(
        freeze,
        dict(
            protocol_sha256=reporter.digest(reporter.PROTOCOL),
            source_inventory_sha256=reporter.digest(sources),
            confirmation_seeds=[4300],
        ),
    )
    paths = []
    for scenario in reporter.SCENARIOS:
        path = tmp_path / f"{scenario}.json"
        reporter.save(path, partial_record(scenario, sources, reporter.sha(freeze)))
        paths.append(path)
    output = tmp_path / "report"
    result = reporter.report(paths, output, freeze)
    assert (
        result["attempted_independent_seed_blocks"] == 1 and len(result["records"]) == 4
    )
    assert result["completed_independent_seed_blocks"] == 0
    assert result["comparison_qualified_independent_seed_blocks"] == 0
    assert len(result["ambiguous_or_unresolved"]) == 4
    assert not result["false_discrete_preferences"]
    assert not result["missed_planted_returns"]
    assert all(
        set(row["comparison"]["failed_or_missing_families"]) == set(reporter.FAMILIES)
        for row in result["records"]
    )
    svg = (output / "model-score-matrix.svg").read_bytes()
    assert b"\r" not in svg and all(line == line.rstrip() for line in svg.splitlines())
    checksums = json.loads((output / "artifact-checksums.json").read_text())
    assert checksums["summary.json"] == reporter.sha(output / "summary.json")


def test_freeze_and_source_mutations_are_rejected(monkeypatch):
    sources = {"source.py": "frozen"}
    monkeypatch.setattr(reporter, "source_hashes", lambda: sources)
    result = partial_record("mixed", sources, "original")
    frozen = dict(
        protocol_sha256=reporter.digest(reporter.PROTOCOL),
        source_inventory_sha256=reporter.digest(sources),
        confirmation_seeds=[4300],
    )
    reporter.validate(result, frozen, "original")
    with pytest.raises(ValueError, match="freeze"):
        reporter.validate(result, frozen, "changed")
    result["source_inventory_sha256"] = "changed"
    with pytest.raises(ValueError, match="source"):
        reporter.validate(result, frozen, "original")


def test_completed_result_requires_final_source_verification(monkeypatch):
    sources = {"source.py": "frozen"}
    monkeypatch.setattr(reporter, "source_hashes", lambda: sources)
    result = partial_record("mixed", sources, "original")
    result["status"] = "completed"
    with pytest.raises(ValueError, match="ending-source"):
        reporter.validate(result, None, None)


def test_completed_and_comparison_qualified_seed_blocks_are_separate():
    records = [
        dict(
            seed=seed,
            scenario=scenario,
            input_status="completed",
            comparison=dict(
                status="unresolved"
                if seed == 4301 and scenario == "mixed"
                else "resolved_predictive_comparison"
            ),
        )
        for seed in (4300, 4301)
        for scenario in reporter.SCENARIOS
    ]
    counts = reporter.seed_block_counts(records)
    assert counts["attempted_independent_seed_blocks"] == 2
    assert counts["completed_independent_seed_blocks"] == 2
    assert counts["comparison_qualified_independent_seed_blocks"] == 1
    assert counts["comparison_qualified_confirmation_seeds"] == [4300]


@pytest.mark.parametrize("bad_repeat,bad_agreement", [(True, False), (False, True)])
def test_unresolved_mc_repeat_cannot_qualify_recovered_or_missed_templates(
    bad_repeat, bad_agreement
):
    states = [0, 1, 0, 1, 0, 1, 0, 1]
    data = ComparisonVisits(
        tuple(np.ones((12, 1)) for _ in states),
        tuple(np.full((12, 4), 1 if k == 0 else 10, float) for k in states),
        tuple(np.ones((12, 4), bool) for _ in states),
        1.0,
        np.arange(8, dtype=float),
    )
    obs = SimpleNamespace(
        location_bins=tuple(np.zeros(12, int) for _ in states),
        heading=tuple(np.zeros(12) for _ in states),
        stationary=tuple(np.zeros(12, bool) for _ in states),
        speed=tuple(np.full(12, 20.0) for _ in states),
        valid_behavior=tuple(np.ones(12, bool) for _ in states),
        counts=data.counts,
        metadata={},
    )
    first = dict(
        status="completed",
        numerical_resolved=True,
        training_label_alignment_qualified=True,
        conditioning_probabilities=[
            np.tile([1.0, 0.0], (12, 1)),
            np.tile([0.0, 1.0], (12, 1)),
        ],
    )
    family = dict(
        status="completed",
        parameters=dict(
            model=dict(
                weights=np.broadcast_to(np.log([1.0, 10.0]), (4, 1, 2)).copy(),
                transition=[[0.99, 0.01], [0.01, 0.99]],
                initial=[0.5, 0.5],
            )
        ),
        folds=[
            dict(
                repeats=[first, dict(status="completed", numerical_resolved=True)],
                repeat_agreement=dict(resolved=True),
            )
            for _ in range(2)
        ],
    )
    result = dict(scenario="return", families={"static_k2": family})
    assert (
        reporter.template_diagnostics(result, data, obs)["static_k2"][
            "planted_return_recovered"
        ]
        is True
    )
    family["folds"][0]["repeats"][1]["numerical_resolved"] = not bad_repeat
    family["folds"][0]["repeat_agreement"]["resolved"] = not bad_agreement
    diagnostic = reporter.template_diagnostics(result, data, obs)["static_k2"]
    assert diagnostic["status"] == "unqualified_recurrence_labels"
    assert diagnostic["planted_return_recovered"] is None
    assert not diagnostic["folds"][0]["mc_repeats_qualified"]
