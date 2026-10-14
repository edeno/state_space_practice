# ruff: noqa: E402
"""Independent assigned-map versus cross-map support counterexample.

Read historical helper directly from frozen 9905b49 and compare the current helper.
The fixture intentionally supplies known assignments to isolate support semantics;
it makes no assertion that a fitted HMM recovers those assignments from spikes.
"""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

from state_space_practice.multi_map_comparison import ComparisonVisits


def helper(source: str, label: str):
    parsed = ast.parse(source)
    function = next(
        item
        for item in parsed.body
        if isinstance(item, ast.FunctionDef) and item.name == "map_support_fraction"
    )
    module = ast.Module(body=[function], type_ignores=[])
    namespace = {"np": np, "PROTOCOL": {"support_seconds": 1.0, "support_visits": 2}}
    exec(compile(module, label, "exec"), namespace)
    return namespace["map_support_fraction"]


def main():
    root = Path(__file__).resolve().parents[4]
    relative = "notebooks/multi_map_mechanism_validation.py"
    frozen_source = subprocess.run(
        ["git", "show", f"9905b49:{relative}"],
        cwd=root,
        text=True,
        capture_output=True,
        check=True,
    ).stdout
    current_source = (root / relative).read_text()
    frozen, current = (
        helper(frozen_source, "frozen-9905b49"),
        helper(current_source, "current-working-tree"),
    )
    bins = 100
    train = ComparisonVisits(
        tuple(np.ones((bins, 1)) for _ in range(4)),
        tuple(np.zeros((bins, 2)) for _ in range(4)),
        tuple(np.ones((bins, 2), bool) for _ in range(4)),
        0.1,
        np.arange(4, dtype=float),
    )
    obs = SimpleNamespace(
        grid_position=np.ones((64, 2)),
        location_bins=tuple(np.full(bins, 0 if v % 2 == 0 else 32) for v in range(7)),
        stationary=tuple(np.zeros(bins, bool) for _ in range(7)),
        heading=tuple(np.zeros(bins) for _ in range(7)),
    )
    probabilities = tuple(
        np.tile([1.0, 0.0] if v % 2 == 0 else [0.0, 1.0], (bins, 1)) for v in range(7)
    )
    arguments = (
        obs,
        train,
        probabilities[:4],
        probabilities[5:],
        (1,),
        train.masks[:2],
    )
    historical = frozen(*arguments)
    corrected = current(*arguments)
    assert historical["fraction"] == 1.0
    assert historical["map_qualified_target_entries"] == 200
    assert corrected["fraction"] == 0.0
    assert corrected["map_qualified_target_entries"] == 0
    assert corrected["assigned_map_fraction"] == 1.0
    # Keep the same neural masks, assigned states, visit counts, and thresholds,
    # but provide a same-position contrast. This is the necessary positive control.
    obs.location_bins = tuple(np.zeros(bins, int) for _ in range(7))
    balanced = current(*arguments)
    assert balanced["fraction"] == 1.0
    output = dict(
        reviewer="/root/phase2_independent_review",
        review_id="phase3-shared-support-followup-20261014",
        source_hashes={
            "frozen_9905b49": hashlib.sha256(frozen_source.encode()).hexdigest(),
            "current_working_tree": hashlib.sha256(current_source.encode()).hexdigest(),
        },
        fixture="Map0 only location0, map1 only location32; each has two training visits and twenty seconds per target cell",
        final_entries=200,
        frozen_assigned_map_support=historical,
        corrected_cross_map_support=corrected,
        same_position_positive_control=balanced,
    )
    destination = Path(__file__).with_name("shared-support-probe.json")
    destination.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
