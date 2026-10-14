"""Development-only replay and actual source fingerprint mutation controls."""

# ruff: noqa: E402 -- Configure JAX before package imports.
from __future__ import annotations

import ast
import hashlib
import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[4]
RUNNER = ROOT / "notebooks/multi_map_phase3_extended.py"
SOURCE = RUNNER.read_text()
BEFORE = hashlib.sha256(SOURCE.encode()).hexdigest()

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")
import numpy as np

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.simulate.recurrence_mechanisms import (
    MechanismConfig,
    simulate_mechanism,
)

sys.path.insert(0, str(ROOT / "notebooks"))
import multi_map_phase3_extended as runner


def fingerprint_guard():
    run = next(
        n
        for n in ast.parse(SOURCE).body
        if isinstance(n, ast.FunctionDef) and n.name == "run"
    )
    declaration = next(
        n
        for n in run.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "result" for t in n.targets)
    )
    guard = next(
        n
        for n in run.body
        if isinstance(n, ast.If)
        and any(
            isinstance(x, ast.Constant)
            and x.value
            == "Resume requires identical measured input, features and frozen protocol"
            for x in ast.walk(n)
        )
    )
    declare = compile(
        ast.fix_missing_locations(ast.Module(body=[declaration], type_ignores=[])),
        "<actual journal declaration>",
        "exec",
    )
    check = compile(
        ast.fix_missing_locations(ast.Module(body=[guard], type_ignores=[])),
        "<actual resume guard>",
        "exec",
    )
    cfg = MechanismConfig(
        scenario="registration_error",
        seed=2000,
        n_neurons=4,
        spatial_rank=2,
        bins_per_visit=240,
        dt=0.2,
    )
    exp = simulate_mechanism(cfg)
    data, _, p = runner.measured_design(exp.observations, 1, "elapsed")

    def receipt(dataset, threshold, previous=None):
        ns = vars(runner) | dict(
            cfg=cfg,
            role="development",
            case_name="independent-guard",
            split=((0, 1, 2, 3), (4,), (5, 6)),
            data=dataset,
            p=p,
            obs=exp.observations,
            attempts=[],
            only_arms=None,
            matching_threshold=threshold,
            identity_components=1,
            block_seconds=None,
            registration_null=False,
            config=dict(scenario=cfg.scenario, seed=cfg.seed),
            runtime_config_sha256=hashlib.sha256(b"independent-guard-runtime").hexdigest(),
            previous=previous,
        )
        exec(declare, ns)
        rejected = False
        try:
            exec(check, ns)
        except ValueError:
            rejected = True
        return ns["result"], rejected

    original, _ = receipt(data, 0.9)
    confidence = np.asarray(exp.observations.metadata["matching_confidence"])
    strict_masks = tuple(
        m & (confidence[v] >= 0.98)[None] for v, m in enumerate(data.masks)
    )
    strict = replace(data, masks=strict_masks)
    sr, sreject = receipt(strict, 0.98, original)
    blocked = replace(
        data,
        metadata=data.metadata
        | dict(
            drift_blocks=[np.zeros(len(z), int) + v for v, z in enumerate(data.design)],
            drift_clocks=np.arange(7.0) * 3,
        ),
    )
    br, breject = receipt(blocked, 0.9, original)
    return dict(
        effective_mask_entries_changed=sum(
            int(np.count_nonzero(a != b))
            for a, b in zip(data.masks, strict.masks, strict=True)
        ),
        changed_matching_masks_rejected=sreject,
        changed_drift_metadata_rejected=breject,
        original_feature_sha256=original["feature_sha256"],
        strict_feature_sha256=sr["feature_sha256"],
        blocked_feature_sha256=br["feature_sha256"],
    )


def actual_core_resume():
    config = dict(
        scenario="markov_oracle",
        seed=2000,
        n_neurons=4,
        spatial_rank=2,
        bins_per_visit=240,
        dt=0.2,
        observation_corruption=False,
        evaluation_role="development",
        case_name="independent-cache-replay",
    )
    protocol = runner.PROTOCOL | dict(penalties=[0.5], starts=[0])
    with (
        tempfile.TemporaryDirectory(
            prefix="ssp-independent-core-replay-", dir="/private/tmp"
        ) as folder,
        patch.object(runner, "PROTOCOL", protocol),
    ):
        out = Path(folder) / "result.json"
        runner.run(config, out, core_only=True)
        first = json.loads(out.read_text())
        assert len([e for e in first["attempts"] if "parameters" in e]) == 3
        with patch.object(
            MultiMapPlaceFieldModel,
            "fit",
            side_effect=AssertionError("Resume attempted to refit cached core"),
        ):
            runner.run(config, out, core_only=True, resume=True)
        second = json.loads(out.read_text())
        assert first["attempts"] == second["attempts"]
        assert first["domain"] == second["domain"]
        return dict(
            development_seed=2000,
            config=config,
            probe_only_tuning_budget=dict(penalties=[0.5], starts=[0]),
            restored_k=[e["family"] for e in second["attempts"]],
            parameters_training_gamma_objectives_validation_and_convergence_exact=True,
            support_domain_exact=True,
            resume_performed_no_fit=True,
        )


def main():
    result = dict(
        reviewer="/root/phase2_independent_review", runner_sha256=BEFORE, checks={}
    )
    for check in (fingerprint_guard, actual_core_resume):
        try:
            result["checks"][check.__name__] = dict(executed=True, evidence=check())
        except Exception as e:
            result["checks"][check.__name__] = dict(
                executed=False, error=f"{type(e).__name__}: {e}"
            )
    result["runner_changed_during_checks"] = (
        hashlib.sha256(RUNNER.read_bytes()).hexdigest() != BEFORE
    )
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
