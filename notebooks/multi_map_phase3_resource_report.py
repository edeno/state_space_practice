"""Collect measured scale outcomes, preserving caps and known-context scope."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def stage(manifest_path, root):
    manifest = json.loads(manifest_path.read_text())
    execution = json.loads((root / "execution-receipt.json").read_text())
    if (
        execution["manifest_sha256"]
        != hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    ):
        raise ValueError("Scale manifest mismatch")
    rows = []
    for job in manifest["jobs"]:
        folder = root / job["name"]
        path = folder / "job-receipt.json"
        if not path.exists():
            rows.append(dict(name=job["name"], status="not_started"))
            continue
        receipt = json.loads(path.read_text())
        if receipt["job"] != job or any(
            receipt[k] != execution[k] for k in ("source_sha256", "manifest_sha256")
        ):
            raise ValueError(f"Scale receipt mismatch: {job['name']}")
        resource = folder / "resource.json"
        result = folder / "result.json"
        value = json.loads(result.read_text()) if result.exists() else {}
        metrics = json.loads(resource.read_text()) if resource.exists() else {}
        args = job["args"]
        config = value.get("config", {})
        for flag in (
            "units",
            "hours",
            "visits",
            "basis",
            "grid",
            "maps",
            "dt",
            "seed",
            "family",
            "max-iter",
            "gpu-budget",
        ):
            option = "--" + flag
            if (
                option in args
                and config
                and str(config.get(flag.replace("-", "_")))
                != args[args.index(option) + 1]
            ):
                # JSON float spelling can differ from an equivalent CLI integer.
                try:
                    equivalent = float(config.get(flag.replace("-", "_"))) == float(
                        args[args.index(option) + 1]
                    )
                except (TypeError, ValueError):
                    equivalent = False
                if not equivalent:
                    raise ValueError(f"Scale config mismatch: {job['name']}/{flag}")
        rows.append(
            dict(
                name=job["name"],
                status=receipt["status"],
                config=config,
                resource=metrics,
                result_sha256=hashlib.sha256(result.read_bytes()).hexdigest()
                if result.exists()
                else None,
                analysis_status=value.get("status", "missing_result"),
                error=value.get("error"),
                attempts=value.get("attempts", []),
                generation_seconds=value.get("generation_seconds_across_replays"),
                generated_bytes=value.get("generated_bytes_across_replays"),
                compile_seconds=value.get("logged_xla_compilation_seconds"),
                compilation_events=value.get("compilation_events", []),
                setup_seconds=value.get("setup_seconds"),
                design_seconds=value.get("design_seconds"),
                checkpoint_disk_bytes=value.get("checkpoint_disk_bytes"),
                return_domain_status=value.get(
                    "return_domain_status", "see_static_target_denominator"
                ),
                large_joint_gate=value.get(
                    "large_gaussian_joint_mechanism_gate", "unmet_or_not_reached"
                ),
            )
        )
    return dict(
        execution=execution,
        records=rows,
        expected_jobs=len(rows),
        statuses=dict(Counter(r["status"] for r in rows)),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, action="append", required=True)
    p.add_argument("--root", type=Path, action="append", required=True)
    p.add_argument("--io", type=Path, action="append", default=[])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    stages = [
        stage(manifest, root) for manifest, root in zip(a.manifest, a.root, strict=True)
    ]
    summary = dict(
        schema="phase3-scale-resources-v3",
        stages=stages,
        io_probes=[json.loads(f.read_text()) for f in a.io],
        scope="Measured concurrent-host outcomes; every family has its own four-hour/64-GiB/24-or-80-GiB allocation budget. First visits cannot qualify two independent training visits. Frozen indexed Gamma receives complete known contexts even in tracking gaps and is a count-resource diagnostic, not a missing-position scientific comparison. Gaussian/trial reference API caps are distinct from hardware failure. No large Gaussian joint equivalence or chronic biological claim.",
    )
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "resources.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    lines = [
        "# Full physical scale execution",
        "",
        summary["scope"],
        "",
        "| Workload/family | Outcome | Wall seconds | Host GiB | GPU GiB |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for s in stages:
        for r in s["records"]:
            m = r.get("resource", {})
            lines.append(
                f"| {r['name']} | {m.get('status', r['status'])} | {m.get('wall_seconds', '')} | {m.get('host_peak_gib', '')} | {m.get('sampled_gpu_peak_gib', '')} |"
            )
    (a.out / "resources.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
