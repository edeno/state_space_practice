"""Actual first-forecast counterfactuals; later adaptation is allowed to change."""

from __future__ import annotations

import argparse
from pathlib import Path

from multi_map_mechanism_validation import save
from multi_map_phase3_gaussian_forecast import forecast
from multi_map_phase3_prediction import prequential


def compare(a, b):
    original = {
        tuple(row[k] for k in ("q", "visit", "context")): row["forecast_hash"]
        for row in a
    }
    changed = {
        tuple(row[k] for k in ("q", "visit", "context")): row["forecast_hash"]
        for row in b
    }
    common = original.keys() & changed.keys()
    first = [key for key in common if key[1] == 2]
    later = [key for key in common if key[1] > 2]
    return dict(
        first_forecasts=len(first),
        first_unchanged=all(original[key] == changed[key] for key in first),
        later_forecasts=len(later),
        later_changed=sum(original[key] != changed[key] for key in later),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=2101)
    p.add_argument("--draws", type=int, default=4096)
    a = p.parse_args()
    original = forecast(a.seed, "proper_static_prior", a.draws)
    spike_mutation = forecast(a.seed, "proper_static_prior", a.draws, future_shift=100)
    trajectory_mutation = forecast(
        a.seed, "proper_static_prior", a.draws, future_trajectory=True
    )
    results = dict(
        gaussian_count_mutation=compare(original, spike_mutation),
        gaussian_trajectory_mutation=compare(original, trajectory_mutation),
    )
    before = prequential(a.seed, "proper_prior")
    after = prequential(a.seed, "proper_prior", future_count_shift=100)
    results["gamma_count_mutation"] = dict(
        first_unchanged=all(
            x["receipt"]["forecast_hash"] == y["receipt"]["forecast_hash"]
            for x, y in zip(before, after, strict=True)
            if x["visit"] == 2
        ),
        later_changed=any(
            x["receipt"]["forecast_hash"] != y["receipt"]["forecast_hash"]
            for x, y in zip(before, after, strict=True)
            if x["visit"] > 2
        ),
    )
    results.update(
        seed=a.seed,
        draws=a.draws,
        scope="Common registered physical-coordinate forecasts saved before any first-future counts; later forecasts refit completed past visits. Trajectory change moves query rows but never changes the known physical basis.",
    )
    save(a.out, results)
    if not all(
        value["first_unchanged"]
        for value in results.values()
        if isinstance(value, dict)
    ):
        raise AssertionError("First-forecast information boundary failed")


if __name__ == "__main__":
    main()
