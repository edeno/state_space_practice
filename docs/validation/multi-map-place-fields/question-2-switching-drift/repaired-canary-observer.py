"""Record proposal refinement without editing the frozen first canary script."""

import hashlib
import json
from pathlib import Path

import multi_map_phase3_q2_probe as probe

import state_space_practice.multi_map_field_uncertainty as uncertainty

base = Path(__file__).resolve().parent
output = base / "development-4100-repaired-canary.json"
trace = base / "development-4100-repaired-optimizers.json"
assert not output.exists() and not trace.exists(), "Preserve previous attempts"
original = uncertainty.gaussian_importance_integral
record = dict(
    observer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    source_hashes=probe.sources(),
    normalizers=[],
)


def observe(*args, **kwargs):
    value = original(*args, **kwargs)
    record["normalizers"].append(
        dict(
            panel="A" if not record["normalizers"] else "AB",
            mode_optimizer_diagnostics=value.mode_optimizer_diagnostics,
        )
    )
    probe.save(trace, record)
    return value


uncertainty.gaussian_importance_integral = observe
try:
    probe.run(
        probe.config(json.loads((base / "development-4100-config.json").read_text())),
        output,
    )
finally:
    uncertainty.gaussian_importance_integral = original
    record["source_unchanged_during_run"] = probe.sources() == record["source_hashes"]
    probe.save(trace, record)
