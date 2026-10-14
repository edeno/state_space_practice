"""Current-source journal guards and an actual development cached-core replay."""

# ruff: noqa: E402 -- Configure JAX before package imports.
from __future__ import annotations

import ast
import hashlib
import json
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import cached_resume_review as replay


def extended_guards():
    run = next(
        node
        for node in ast.parse(replay.SOURCE).body
        if isinstance(node, ast.FunctionDef) and node.name == "run"
    )
    declaration = next(
        node
        for node in run.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "result"
            for target in node.targets
        )
    )
    guard = next(
        node
        for node in run.body
        if isinstance(node, ast.If)
        and any(
            isinstance(part, ast.Constant)
            and part.value
            == "Resume requires identical measured input, features and frozen protocol"
            for part in ast.walk(node)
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
    cfg = replay.MechanismConfig(
        scenario="markov_oracle",
        seed=2000,
        n_neurons=4,
        spatial_rank=2,
        bins_per_visit=240,
        dt=0.2,
    )
    experiment = replay.simulate_mechanism(cfg)
    data, _, precision = replay.runner.measured_design(
        experiment.observations, 1, "elapsed"
    )
    data = replace(
        data,
        metadata=data.metadata
        | dict(
            expression_clocks=list(range(7)), field_probability_algorithm="sequential"
        ),
    )

    def receipt(dataset, runtime="same", previous=None):
        namespace = vars(replay.runner) | dict(
            cfg=cfg,
            role="development",
            case_name="independent-guard",
            split=((0, 1, 2, 3), (4,), (5, 6)),
            data=dataset,
            p=precision,
            obs=experiment.observations,
            attempts=[],
            only_arms=None,
            matching_threshold=0.9,
            identity_components=1,
            block_seconds=None,
            registration_null=False,
            config=dict(scenario=cfg.scenario, seed=cfg.seed),
            runtime_config_sha256=hashlib.sha256(runtime.encode()).hexdigest(),
            previous=previous,
        )
        exec(declare, namespace)
        rejected = False
        try:
            exec(check, namespace)
        except ValueError:
            rejected = True
        return namespace["result"], rejected

    original, rejected = receipt(data)
    assert not rejected
    controls = []
    for name, dataset, runtime in (
        ("runtime_config", data, "changed"),
        (
            "expression_clocks",
            replace(
                data,
                metadata=data.metadata | dict(expression_clocks=[0, 1, 2, 3, 4, 8, 9]),
            ),
            "same",
        ),
        (
            "field_algorithm",
            replace(
                data,
                metadata=data.metadata | dict(field_probability_algorithm="parallel"),
            ),
            "same",
        ),
    ):
        changed, rejected = receipt(dataset, runtime, original)
        assert rejected, name
        controls.append(
            dict(
                case=name,
                rejected=True,
                feature_changed=changed["feature_sha256"] != original["feature_sha256"],
                runtime_changed=changed["runtime_config_sha256"]
                != original["runtime_config_sha256"],
            )
        )
    return controls


def final_budget_guards():
    config = dict(
        scenario="markov_oracle",
        seed=2200,
        evaluation_role="final",
        case_name="fixture-only",
    )
    results = []
    with tempfile.TemporaryDirectory(
        prefix="ssp-final-budget-guard-", dir="/private/tmp"
    ) as folder:
        for name, protocol, kwargs in (
            ("core_only", replay.runner.PROTOCOL, dict(core_only=True)),
            ("arm_subset", replay.runner.PROTOCOL, dict(only_arms=["static_k1"])),
            ("changed_draw_budget", replay.runner.PROTOCOL | dict(draws=64), {}),
            ("single_start", replay.runner.PROTOCOL | dict(starts=[0]), {}),
        ):
            error = None
            with patch.object(replay.runner, "PROTOCOL", protocol):
                try:
                    replay.runner.run(config, Path(folder) / "result.json", **kwargs)
                except ValueError as exception:
                    error = str(exception)
            assert (
                error
                == "Final roles require the complete frozen arm grid and numerical budget"
            ), (name, error)
            results.append(dict(case=name, rejected=True))
    return results


def main():
    result = dict(
        reviewer="/root/phase2_independent_review",
        runner_sha256=replay.BEFORE,
        scope="Development-only fit/replay; final role tests reject before simulation or model selection",
        extended_journal_guards=extended_guards(),
        final_budget_guards=final_budget_guards(),
        actual_core_resume=replay.actual_core_resume(),
        source_changed_during_checks=hashlib.sha256(
            replay.RUNNER.read_bytes()
        ).hexdigest()
        != replay.BEFORE,
    )
    assert result["source_changed_during_checks"] is False
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
