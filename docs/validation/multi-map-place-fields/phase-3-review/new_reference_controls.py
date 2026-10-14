"""Independent bounded controls for the unfrozen expanded Phase 3 references."""

# ruff: noqa: E402 -- Configure JAX before package imports.
from __future__ import annotations

import ast
import hashlib
import json
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[4]
PATHS = [
    "notebooks/multi_map_phase3_extended.py",
    "src/state_space_practice/multi_map_gain_grid.py",
    "src/state_space_practice/multi_map_local_fields.py",
    "src/state_space_practice/multi_map_field_uncertainty.py",
    "src/state_space_practice/simulate/recurrence_mechanisms.py",
    "src/state_space_practice/simulate/barrier_cycle.py",
    "scripts/phase3_resource_monitor.py",
]
BEFORE = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in PATHS}
RUNNER_SOURCE = (ROOT / PATHS[0]).read_text()

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import logsumexp
from scipy.stats import poisson

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_comparison import ComparisonVisits
from state_space_practice.multi_map_field_uncertainty import drift_modes
from state_space_practice.multi_map_local_fields import TrialPatternReference
from state_space_practice.simulate.barrier_cycle import (
    BarrierCycleConfig,
    simulate_barrier_cycle,
)
from state_space_practice.simulate.recurrence_mechanisms import (
    MechanismConfig,
    simulate_mechanism,
)

sys.path.insert(0, str(ROOT / "notebooks"))
from multi_map_phase3_extended import daily_decomposition


def trial_block_paths():
    y = np.array([[1, 0], [0, 1], [1, 1], [2, 0]])
    mask = np.ones(y.shape, bool)
    mask[2, 1] = False
    data = ComparisonVisits(
        (np.ones((4, 1)),),
        (y,),
        (mask,),
        0.2,
        np.array([0.0]),
        dict(trial_blocks=[np.array([0, 0, 1, 1])]),
    )
    weights = np.log(np.array([[1.3, 3.2], [2.0, 0.7]]))[:, None]
    pi = np.array([0.8, 0.2])
    transition = np.array([[0.95, 0.05], [0.15, 0.85]])
    base = MultiMapPlaceFieldModel.from_parameters(weights, transition, pi, 0.2)
    model = TrialPatternReference(
        base,
        np.array([[[0.3, -0.4]], [[-0.2, 0.5]]]),
        np.zeros(2),
        np.array([0.3, 0.7]),
    )
    values = []
    reset_values = []
    for bits in product((0, 1), repeat=4):
        patterns = np.array(bits).reshape(2, 2)
        pattern_log = np.log(
            np.where(
                patterns, model.pattern_probabilities, 1 - model.pattern_probabilities
            )
        ).sum()
        for states in product(range(2), repeat=4):
            context_log = np.log(pi[states[0]])
            context_log += sum(
                np.log(transition[states[t - 1], states[t]]) for t in (1, 2, 3)
            )
            wrong_context_log = np.log(pi[states[0]] * pi[states[2]])
            wrong_context_log += sum(
                np.log(transition[states[t - 1], states[t]]) for t in (1, 3)
            )
            ell = 0.0
            for t, state in enumerate(states):
                w = (
                    weights[:, 0, state]
                    + (2 * patterns[t // 2] - 1) * model.contrast[:, 0, state]
                )
                ell += poisson.logpmf(y[t], 0.2 * np.exp(w))[mask[t]].sum()
            values.append(pattern_log + context_log + ell)
            reset_values.append(pattern_log + wrong_context_log + ell)
    exact = float(logsumexp(values))
    actual = float(model._log_probability(data, data.masks))
    assert_allclose(actual, exact, atol=1e-12)
    return dict(
        exact=exact,
        actual=actual,
        incorrect_context_reset=float(logsumexp(reset_values)),
    )


def physical_gain_constant():
    obs, _ = simulate_barrier_cycle(
        BarrierCycleConfig(seed=2000, spatial_rank=6, bins_per_trial=80)
    )
    w = np.zeros((4, 6, 2))
    old = drift_modes(w, kind="gain", spatial_rank=6)
    coefficients = np.linalg.lstsq(obs.grid_design, np.ones(10), rcond=None)[0]
    corrected = drift_modes(
        w, kind="gain", spatial_rank=6, constant_coefficients=coefficients
    )
    old_physical = np.einsum("gb,nbkr->gnkr", obs.grid_design, old)
    new_physical = np.einsum("gb,nbkr->gnkr", obs.grid_design, corrected)
    assert_allclose(new_physical, 1.0, atol=1e-12)
    assert np.std(old_physical) > 0.5
    return dict(
        historical_nonconstant_sd=float(np.std(old_physical)),
        corrected_max_error=float(np.max(abs(new_physical - 1))),
    )


def balanced_and_latent_prefixes():
    config = dict(
        scenario="balanced_return",
        seed=2000,
        n_neurons=4,
        n_visits=7,
        bins_per_visit=1800,
        dt=0.1,
        spatial_rank=4,
        dwell_seconds=30,
    )
    a = simulate_mechanism(MechanismConfig(**config))
    b = simulate_mechanism(
        MechanismConfig(**(config | dict(n_neurons=6, n_visits=8, spatial_rank=6)))
    )
    for v in range(7):
        assert_array_equal(a.observations.position[v], b.observations.position[v])
        assert_array_equal(a.truth.states[v], b.truth.states[v])
        assert_allclose(
            a.truth.realized_rates[v], b.truth.realized_rates[v][:, :4], atol=0, rtol=0
        )
        assert_array_equal(a.observations.counts[v], b.observations.counts[v][:, :4])
        motion = np.linalg.norm(np.diff(a.truth.clean_position[v], axis=0), axis=1)
        assert motion.max() <= 35 * 0.1 + 1e-10
    x, tx = simulate_barrier_cycle(
        BarrierCycleConfig(
            seed=2000, mechanism="latent_learning", n_neurons=4, bins_per_trial=80
        )
    )
    y, ty = simulate_barrier_cycle(
        BarrierCycleConfig(
            seed=2000,
            mechanism="latent_learning",
            n_neurons=6,
            n_visits=13,
            bins_per_trial=80,
        )
    )
    for v in range(12):
        assert_array_equal(x.position[v], y.position[v])
        assert_array_equal(x.counts[v], y.counts[v][:, :4])
        assert_allclose(
            tx.realized_rates[v], ty.realized_rates[v][:, :4], atol=0, rtol=0
        )
    assert_array_equal(
        tx.choice_probabilities, ty.choice_probabilities[: len(tx.choice_probabilities)]
    )
    return dict(
        balanced_prefix_visits=7,
        latent_prefix_visits=12,
        balanced_switch_counts=[
            int(np.count_nonzero(np.diff(s))) for s in a.truth.states
        ],
        oracle_probabilities_evaluator_only=True,
        maximum_motion_cm=float(
            max(
                np.linalg.norm(np.diff(p, axis=0), axis=1).max()
                for p in a.truth.clean_position
            )
        ),
    )


def unsupported_daily_reference():
    mask = np.array([[True, True, False]])
    data = ComparisonVisits(
        (np.ones((1, 1)),), (np.array([[2, 1, 999]]),), (mask,), 1.0, np.array([0.0])
    )
    base = MultiMapPlaceFieldModel.from_parameters(
        np.log(np.array([2.0, 1.0, 1000.0]))[:, None, None],
        np.ones((1, 1)),
        np.ones(1),
        1.0,
    )
    row = daily_decomposition(
        base, data, (np.array([[0, 0]]),), (mask,), (0,), (1, 2), training_visits=(0,)
    )[0][0]
    return dict(
        expected_training_qualified_reference=1.0,
        actual_frozen_training_reference=row["frozen_training_reference_mixture"],
        query_context_reference=row["global_occupancy_equal_context_mixture"],
        query_sampling_effect=row["query_sampling_effect"],
        correctly_excludes_unsupported_cell=bool(
            np.isclose(row["frozen_training_reference_mixture"], 1)
        ),
    )


def native_grid_selection_leakage():
    syntax = ast.parse(RUNNER_SOURCE)
    branch = next(
        n
        for n in ast.walk(syntax)
        if isinstance(n, ast.If)
        and ast.unparse(n.test) == "isinstance(model, GainGridReference)"
    )
    code = compile(
        ast.fix_missing_locations(ast.Module(body=branch.body, type_ignores=[])),
        "<actual native-grid qualification>",
        "exec",
    )

    @dataclass
    class Gain:
        grid: object = None
        gain_initial: object = None
        gain_transition: object = None
        tau: float = 3.0
        sigma: float = 0.6

    def evaluate(final_delta):
        entry = {
            phase: dict(folds=[dict(nats=-10.0, entries=100)], resolved=True)
            for phase in ("validation", "final")
        }

        def predict(_model, query, _masks, _ctx):
            return dict(
                folds=[
                    dict(
                        nats=-10.0 + (final_delta if query == "final" else 0.0),
                        entries=100,
                    )
                ],
                resolved=True,
            )

        import dataclasses

        ns = dict(
            model=Gain(),
            entry=entry,
            data=type("Data", (), dict(dt=0.2))(),
            ou_grid=lambda *args: (None, None, None),
            replace=dataclasses.replace,
            predict=predict,
            vquery="validation",
            fquery="final",
            vm=None,
            fm=None,
            valctx=None,
            finalctx=None,
            PROTOCOL=dict(score_margin=0.002),
        )
        exec(code, ns)
        return entry

    quiet, difficult = evaluate(0.0), evaluate(0.2)
    return dict(
        quiet_validation_eligible=quiet["validation"]["resolved"],
        changed_final_validation_eligible=difficult["validation"]["resolved"],
        final_mutation_changes_validation_eligibility=quiet["validation"]["resolved"]
        != difficult["validation"]["resolved"],
        final_unresolved=not difficult["final"]["resolved"],
    )


def conservative_decision_margin():
    syntax = ast.parse(RUNNER_SOURCE)
    effects_loop = next(
        n
        for n in ast.walk(syntax)
        if isinstance(n, ast.For)
        and isinstance(n.target, ast.Name)
        and n.target.id == "family"
        and any(isinstance(x, ast.Name) and x.id == "effects" for x in ast.walk(n))
    )
    flag = next(
        n
        for n in ast.walk(syntax)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "flag" for t in n.targets)
    )
    candidate = dict(
        name="fixed_validation_candidate",
        final=dict(
            nats_per_entry=-0.010,
            resolved=True,
            folds=[dict(nats=-10.0, entries=1000, mc_se=1.0)],
        ),
    )
    competitor = dict(
        final=dict(
            nats_per_entry=-0.013,
            resolved=True,
            folds=[dict(nats=-13.0, entries=1000, mc_se=1.0)],
        )
    )
    ns = dict(
        candidate=candidate,
        by_family=dict(static_k1=competitor),
        null_families={"static_k1"},
        effects=[],
        qualified_call=True,
        PROTOCOL=dict(score_margin=0.002),
    )
    exec(
        compile(
            ast.fix_missing_locations(
                ast.Module(body=[effects_loop, flag], type_ignores=[])
            ),
            "<actual decision margin>",
            "exec",
        ),
        ns,
    )
    effect = ns["effects"][0]
    assert_allclose(effect["folds"], [0.003], atol=1e-14)
    assert_allclose(effect["numerical_lower_folds"], [-0.001], atol=1e-14)
    assert not ns["flag"]
    return dict(
        raw_gain_per_entry=0.003,
        conservative_numerical_gain=-0.001,
        procedure_flag=ns["flag"],
    )


def selected_repertoire_stability():
    syntax = ast.parse(RUNNER_SOURCE)
    run = next(
        n for n in syntax.body if isinstance(n, ast.FunctionDef) and n.name == "run"
    )
    first = next(
        i
        for i, n in enumerate(run.body)
        if isinstance(n, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "selected_starts" for t in n.targets
        )
    )
    last = next(
        i
        for i, n in enumerate(run.body)
        if i > first
        and isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "stable" for t in n.targets)
    )
    code = compile(
        ast.fix_missing_locations(
            ast.Module(body=run.body[first : last + 1], type_ignores=[])
        ),
        "<actual selected repertoire stability>",
        "exec",
    )
    gate = next(
        n
        for n in ast.walk(run)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "qualified_call" for t in n.targets)
    )
    gamma = np.array([[0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]])
    m3 = SimpleNamespace(n_maps=3, smoothed_map_prob_=gamma[None])
    m2 = SimpleNamespace(n_maps=2, smoothed_map_prob_=gamma[None, :, :2])
    attempts = [
        (dict(name="k2_other", converged=True), m2, 0.5),
        (dict(name="k3_start0", converged=True), m3, 0.5),
        (dict(name="k3_start1", converged=True), m3, 0.5),
        (dict(name="k3_other_penalty", converged=True), m3, 2.0),
    ]

    def evaluate(second_converged):
        attempts[2][0]["converged"] = second_converged
        ns = dict(
            candidate={},
            scientific_k=3,
            static_attempts=attempts,
            statics={3: (None, m3, 0.5)},
            scientific_g=(gamma,),
            train=SimpleNamespace(design=(np.ones((3, 1)),), lengths=(3,)),
            np=np,
            permutations=__import__("itertools").permutations,
            result={},
            gates=dict(missing_competitors=[]),
            supported=True,
            separated=True,
            effects=[dict(resolved=True)],
            PROTOCOL=dict(starts=[0, 1]),
        )
        exec(code, ns)
        exec(
            compile(
                ast.fix_missing_locations(ast.Module(body=[gate], type_ignores=[])),
                "<actual start gate>",
                "exec",
            ),
            ns,
        )
        return ns

    complete, incomplete = evaluate(True), evaluate(False)
    assert [r["name"] for r in complete["selected_starts"]] == [
        "k3_start0",
        "k3_start1",
    ]
    assert complete["qualified_call"] and not incomplete["qualified_call"]
    return dict(
        included_starts=[r["name"] for r in complete["selected_starts"]],
        two_converged_starts_eligible=complete["qualified_call"],
        one_converged_start_eligible=incomplete["qualified_call"],
    )


def main():
    result = dict(
        reviewer="/root/phase2_independent_review", source_sha256=BEFORE, checks={}
    )
    for check in (
        trial_block_paths,
        physical_gain_constant,
        balanced_and_latent_prefixes,
        unsupported_daily_reference,
        native_grid_selection_leakage,
        conservative_decision_margin,
        selected_repertoire_stability,
    ):
        try:
            result["checks"][check.__name__] = dict(executed=True, evidence=check())
        except Exception as error:
            result["checks"][check.__name__] = dict(
                executed=False, error=f"{type(error).__name__}: {error}"
            )
    result["source_changed_during_checks"] = [
        p
        for p in PATHS
        if hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != BEFORE[p]
    ]
    destination = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_suffix(".json")
    )
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
