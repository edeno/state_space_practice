"""Actual corrected return branch with known-field Poisson/HMM unit controls."""

# ruff: noqa: E402 -- Configure JAX before package imports.
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_comparison import ComparisonVisits
from state_space_practice.multi_map_diagnostics import (
    SharedMapSupport,
    chronological_state_summary,
)

ROOT = Path(__file__).resolve().parents[4]
RUNNER = ROOT / "notebooks/multi_map_phase3_extended.py"
SOURCE = RUNNER.read_text()
SHA = hashlib.sha256(SOURCE.encode()).hexdigest()


def actual_branch():
    for n in ast.walk(ast.parse(SOURCE)):
        if isinstance(n, ast.If):
            for i, statement in enumerate(n.body):
                if isinstance(statement, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "final_return_counts"
                    for t in statement.targets
                ):
                    return compile(
                        ast.fix_missing_locations(
                            ast.Module(body=n.body[i : i + 3], type_ignores=[])
                        ),
                        "<actual corrected return branch>",
                        "exec",
                    )
    raise AssertionError("Return diagnostic branch missing")


def control(name, states):
    rng = np.random.default_rng(4188)
    rates = np.array([0.1, 100.0])
    masks = [np.ones((10, 2), bool) for _ in states]
    counts = [rng.poisson(0.2 * rates[state], (10, 2)) for state in states]
    contexts = [np.zeros((10, 6), int) for _ in states]
    if name == "unqualified_intervening_context":
        contexts[4][:, 0] = 9
    if name == "ambiguous_intervening_observation":
        masks[4][1:] = False
        counts[4][0] = 3  # LR yields max posterior around .68, below the .8 threshold.
    data = ComparisonVisits(
        (np.ones((10, 1)),) * len(states),
        tuple(counts),
        tuple(masks),
        0.2,
        np.arange(float(len(states))),
    )
    model = MultiMapPlaceFieldModel.from_parameters(
        np.broadcast_to(np.log(rates), (2, 1, 2)),
        [[0.99, 0.01], [0.01, 0.99]],
        [0.5, 0.5],
        0.2,
    )
    training = data.take_visits((0, 1, 2, 3))
    gamma = tuple(
        np.asarray(model.predict_map_posterior(z, y, obs_mask=m).smoothed_prob)
        for z, y, m in zip(
            training.design, training.counts, training.masks, strict=True
        )
    )
    support = SharedMapSupport.fit(training, tuple(contexts[:4]), gamma)
    ns = dict(
        scientific_support=support,
        data=data,
        contexts=tuple(contexts),
        panels=lambda n: (((0,), (1,)), ((1,), (0,))),
        scientific_model=model,
        chronological_state_summary=chronological_state_summary,
        np=np,
        split=((0, 1, 2, 3), (4,), (5,)),
    )
    exec(actual_branch(), ns)
    rows = ns["final_return_counts"]
    expected = 1 if name == "observed_reentry" else 0
    assert [r["returned_training_maps"] for r in rows] == [expected, expected]
    assert all(
        e["transition_time_in_gap"] is None
        for r in rows
        for e in r["confidence_qualified_final_returns"]
    )
    return dict(
        case=name,
        expected_returned_maps=expected,
        folds=rows,
        scope="Known count/HMM parameters isolate return, confidence and shared-support semantics; not a fitted recovery/power result",
    )


def main():
    result = dict(
        reviewer="/root/phase2_independent_review",
        runner_sha256=SHA,
        controls=[
            control("persistent_presence", [0, 1, 0, 1, 1, 1]),
            control("observed_reentry", [0, 1, 0, 1, 0, 1]),
            control("unqualified_intervening_context", [0, 1, 0, 1, 0, 1]),
            control("ambiguous_intervening_observation", [0, 1, 0, 1, 0, 1]),
        ],
        runner_changed_during_checks=hashlib.sha256(RUNNER.read_bytes()).hexdigest()
        != SHA,
    )
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(result, indent=2, default=lambda x: np.asarray(x).tolist()) + "\n"
    )
    print(json.dumps(result, indent=2, default=lambda x: np.asarray(x).tolist()))


if __name__ == "__main__":
    main()
