"""Supplement the frozen Gamma mutation control with explicit denominators."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from multi_map_phase3_prediction import prequential


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=2200)
    a = p.parse_args()
    before = prequential(a.seed, "proper_prior")
    after = prequential(a.seed, "proper_prior", future_count_shift=100)
    first = [
        (x["receipt"]["forecast_hash"], y["receipt"]["forecast_hash"])
        for x, y in zip(before, after, strict=True)
        if x["visit"] == 2
    ]
    later = [
        (x["receipt"]["forecast_hash"], y["receipt"]["forecast_hash"])
        for x, y in zip(before, after, strict=True)
        if x["visit"] > 2
    ]
    source = Path(prequential.__code__.co_filename)
    result = dict(
        seed=a.seed,
        numerical_module="notebooks/multi_map_phase3_prediction.py",
        numerical_module_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        first_forecasts=len(first),
        first_unchanged=all(x == y for x, y in first),
        first_hash_pairs=first,
        later_forecasts=len(later),
        later_changed=sum(x != y for x, y in later),
        scope="Actual repeated frozen-source Gamma counterfactual; added denominator receipt, no numerical method or selection change",
    )
    a.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
