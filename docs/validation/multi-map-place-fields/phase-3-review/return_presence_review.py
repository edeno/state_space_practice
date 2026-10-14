"""Retained counterexample: later map presence alone is not an observed return."""

# ruff: noqa: E402 -- Configure JAX before package imports.
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

from state_space_practice.multi_map_comparison import ComparisonVisits
from state_space_practice.multi_map_diagnostics import chronological_state_summary


def main():
    lengths = (10,) * 6
    data = ComparisonVisits(
        tuple(np.full((t, 1), v) for v, t in enumerate(lengths)),
        tuple(np.zeros((t, 2), int) for t in lengths),
        tuple(np.ones((t, 2), bool) for t in lengths),
        0.2,
        np.arange(6.0),
    )
    states = (0, 1, 0, 1, 1, 1)
    probability = tuple(np.eye(2)[np.full(10, s)] for s in states)
    final = data.take_visits((5,))

    class Model:
        def predict_map_posterior(self, z, y, obs_mask):
            return SimpleNamespace(smoothed_prob=probability[int(z[0, 0])])

    snapshot = json.loads(
        Path(__file__).with_name("retained-return-presence-snapshot.json").read_text()
    )
    ns = dict(
        panels=lambda n: (((0,), (1,)), ((1,), (0,))),
        data=data,
        scientific_k=2,
        final=final,
        scientific_masks=final.masks,
        scientific_model=Model(),
        np=np,
    )
    exec(compile(snapshot["code"], "<retained actual presence-only gate>", "exec"), ns)
    chronology = chronological_state_summary(data, probability)
    returns = chronology["returns"]
    final_returns = [
        r for r in returns if r["return_expression_start_seconds"] >= 5 * 86400
    ]
    assert all(x["returned_training_maps"] == 1 for x in ns["final_return_counts"])
    assert len(final_returns) == 0
    result = dict(
        reviewer="/root/phase2_independent_review",
        retained_source_sha256=snapshot["source_sha256"],
        retained_source_line=snapshot["source_line"],
        state_expressions=states,
        training_visits=[0, 1, 2, 3],
        validation_visit=4,
        final_visit=5,
        presence_gate_report=ns["final_return_counts"],
        actual_final_returns=final_returns,
        expected="No observed final return: B persists after the last training B expression",
        incorrect_presence_gate_passes=True,
    )
    destination = Path(__file__).with_suffix(".json")
    destination.write_text(
        json.dumps(result, indent=2, default=lambda x: np.asarray(x).tolist()) + "\n"
    )
    print(json.dumps(result, indent=2, default=lambda x: np.asarray(x).tolist()))


if __name__ == "__main__":
    main()
