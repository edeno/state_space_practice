"""Independent primitive probes; failures are retained in the output, not hidden.

Run with UV_CACHE_DIR=/private/tmp/ssp-uv-cache MPLCONFIGDIR=/private/tmp/ssp-mpl
LOKY_MAX_CPU_COUNT=8 uv run --no-sync python <this file>.
"""

# ruff: noqa: E402 -- JAX precision must be enabled before package imports.
from __future__ import annotations

import hashlib
import json
import tempfile
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import logsumexp
from scipy.stats import poisson

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_comparison import ComparisonVisits
from state_space_practice.multi_map_diagnostics import (
    SharedMapSupport,
    measured_contexts,
)
from state_space_practice.multi_map_gamma_fields import GammaFieldReference
from state_space_practice.multi_map_indexed_gamma import IndexedGammaFieldReference
from state_space_practice.multi_map_local_fields import (
    LearnedFieldSupports,
    LocalFieldReference,
)
from state_space_practice.recordings import ArrayRecording, NpyRecording
from state_space_practice.simulate.barrier_cycle import (
    BarrierCycleConfig,
    simulate_barrier_cycle,
)
from state_space_practice.simulate.physical_chronic import PhysicalChronicRecording


def physical_export():
    r = PhysicalChronicRecording(
        n_neurons=3, n_grid=100, n_basis=16, lengths=(240,), dropout=False
    )
    with tempfile.TemporaryDirectory(
        prefix="ssp-review-physical-", dir="/private/tmp"
    ) as folder:
        path = r.export(Path(folder) / "export", chunk_size=23, neuron_batch_size=2)
        disk = NpyRecording(path)
        before = r.read_counts(0, 0, 240, slice(None))
        after = disk.read_counts(0, 0, 240, slice(None))
        assert_array_equal(before.counts, after.counts)
        assert_array_equal(before.mask, after.mask)
        return {
            "observed_entries": int(before.mask.sum()),
            "mask_differences": int((before.mask != after.mask).sum()),
        }


def physical_replay():
    mechanisms = (
        "stationary",
        "return",
        "drift",
        "local",
        "mixed",
        "registration_null",
    )
    checks = 0
    for mechanism in mechanisms:
        for noisy in (False, True):
            kwargs = dict(
                n_neurons=7,
                n_grid=100,
                n_basis=16,
                lengths=(127,) * 6,
                mechanism=mechanism,
                noisy=noisy,
                seed=2037,
            )
            r = PhysicalChronicRecording(**kwargs)
            restart = PhysicalChronicRecording(**kwargs)
            enlarged = PhysicalChronicRecording(
                **(kwargs | dict(n_neurons=11, n_basis=31, lengths=(127,) * 7))
            )
            for v in range(6):
                whole = r.read_counts(v, 0, 127, slice(None))
                chunks = [
                    r.read_counts(v, t, min(t + 17, 127), slice(None))
                    for t in range(0, 127, 17)
                ]
                cells = [
                    r.read_counts(v, 0, 127, slice(n, min(n + 3, 7)))
                    for n in range(0, 7, 3)
                ]
                for name in ("counts", "mask"):
                    expected = getattr(whole, name)
                    assert_array_equal(
                        expected, np.concatenate([getattr(c, name) for c in chunks])
                    )
                    assert_array_equal(
                        expected,
                        np.concatenate([getattr(c, name) for c in cells], axis=1),
                    )
                    assert_array_equal(
                        expected,
                        getattr(restart.read_counts(v, 0, 127, slice(None)), name),
                    )
                    assert_array_equal(
                        expected,
                        getattr(enlarged.read_counts(v, 0, 127, slice(0, 7)), name),
                    )
                    checks += 4
                assert_array_equal(
                    r.read_indices(v, 0, 127), enlarged.read_indices(v, 0, 127)
                )
                assert_array_equal(
                    r.true_states(v, 0, 127), enlarged.true_states(v, 0, 127)
                )
    r = PhysicalChronicRecording(
        n_neurons=1000,
        n_grid=1000,
        n_basis=16,
        lengths=(3, 3),
        mechanism="drift",
        day_gap=5,
        drift_cm_per_day=1,
    )
    ids = np.arange(1000)
    old, new = r._realized_centers(0, 0, ids), r._realized_centers(1, 0, ids)
    distance = r._distances(old, new).diagonal()
    assert_array_equal(r.node_edge[old], r.node_edge[new])
    assert np.isfinite(distance).all() and distance.max() < 6.5
    return {
        "array_equality_checks": checks,
        "mechanism_noise_combinations": 12,
        "maximum_five_day_drift_cm": float(distance.max()),
    }


def gamma_unseen():
    grid = np.eye(2)
    train = ComparisonVisits(
        (grid[[0, 0]],) * 2,
        (np.zeros((2, 2), int),) * 2,
        (np.ones((2, 2), bool),) * 2,
        0.2,
        np.array([0.0, 1.0]),
    )

    def recording(data, rows):
        r = ArrayRecording(
            data.design, data.counts, masks=data.masks, metadata={"dt": data.dt}
        )
        r.design_grid = lambda: grid
        r.read_indices = lambda v, lo, hi: rows[v][lo:hi]
        return r

    ref = IndexedGammaFieldReference.fit_recording(
        recording(train, (np.zeros(2, int),) * 2),
        clocks=train.clocks,
        discount_rate=0.5,
        chunk_size=1,
    )
    dense = GammaFieldReference.fit(
        train, (np.zeros((2, 1), int),) * 2, discount_rate=0.5
    )
    scores = []
    for observed_first in (True, False):
        masks = (np.array([[observed_first, True]]), np.ones((1, 2), bool))
        query = ComparisonVisits(
            (grid[[1]],) * 2,
            (np.array([[1, 0]]), np.array([[0, 0]])),
            masks,
            0.2,
            np.array([2.0, 4.0]),
        )
        expected = dense.predict(
            query, (1,), (0,), contexts=(np.ones((1, 1), int),) * 2
        ).log_likelihood
        actual = ref.predict_recording(
            recording(query, (np.ones(1, int),) * 2),
            cells=(0,),
            clocks=query.clocks,
            chunk_size=1,
        )["log_likelihood"]
        assert_allclose(actual, expected, atol=1e-12)
        scores.append(
            {
                "first_query_observed": observed_first,
                "score": actual,
                "difference": actual - expected,
            }
        )
    return scores


def physical_support():
    locations = (np.array([0, 1, 0, 1]),) * 2
    data = ComparisonVisits(
        (np.eye(2)[locations[0]],) * 2,
        (np.zeros((4, 1), int),) * 2,
        (np.ones((4, 1), bool),) * 2,
        1.0,
        np.array([0.0, 1.0]),
    )
    obs = SimpleNamespace(
        location_bins=locations,
        heading=(np.zeros(4),) * 2,
        stationary=(np.zeros(4, bool),) * 2,
        speed=(np.full(4, 20.0),) * 2,
        counts=data.counts,
        grid_position=np.c_[np.arange(12) * 100.0, np.zeros(12)],
        metadata={"geometry_version": "registered-graph-12"},
    )
    ctx = measured_contexts(obs)
    assert_array_equal(ctx[0][:, 0], locations[0])
    support = SharedMapSupport.fit(data, ctx, (np.eye(2)[locations[0]],) * 2)
    qualified = support.target_masks(data, ctx)
    assert not any(m.any() for m in qualified)
    repeated = ComparisonVisits(
        (np.tile(np.eye(2), (4, 1)),) * 2,
        (np.zeros((8, 1), int),) * 2,
        (np.ones((8, 1), bool),) * 2,
        0.2,
        np.array([0.0, 1.0]),
    )
    support = SharedMapSupport.fit(
        repeated,
        (np.zeros((8, 1), int),) * 2,
        (np.tile(np.eye(2), (4, 1)),) * 2,
        seconds=0.8,
    )
    weights = np.array([[[1.0, -1.0], [-1.0, 1.0]]])
    rms = support.separation(weights, (0,))[0]
    assert_allclose(rms, 2.0, atol=1e-13)
    rotation = np.linalg.qr(np.random.default_rng(150).normal(size=(2, 2)))[0]
    rotated = ComparisonVisits(
        tuple(z @ rotation for z in repeated.design),
        repeated.counts,
        repeated.masks,
        repeated.dt,
        repeated.clocks,
    )
    other = SharedMapSupport.fit(
        rotated,
        (np.zeros((8, 1), int),) * 2,
        (np.tile(np.eye(2), (4, 1)),) * 2,
        seconds=0.8,
    )
    assert_allclose(
        other.separation(np.einsum("bc,nck->nbk", rotation.T, weights), (0,)),
        [rms],
        atol=1e-13,
    )
    return {
        "qualified_entries_for_separated_locations": 0,
        "physical_rms": rms,
        "rotation_preserved": True,
    }


def local_clock():
    base = MultiMapPlaceFieldModel.from_parameters(
        np.zeros((1, 1, 1)), np.ones((1, 1)), np.ones(1), 0.2
    )
    supports = LearnedFieldSupports(np.ones((1, 1, 1)), np.zeros((1, 1), int), 14.0)
    transition = np.array([[0.9, 0.1], [0.2, 0.8]])
    terminal = np.array([0.8, 0.2])
    reference = LocalFieldReference(
        base,
        ((0,),),
        supports,
        (np.array([0.0, 0.5]),),
        (transition,),
        (np.array([[0.0], [1.0]]),),
        (terminal,),
        True,
        0.0,
        2.0,
    )
    query = ComparisonVisits(
        (np.ones((1, 1)),) * 2,
        (np.array([[1]]), np.array([[0]])),
        (np.ones((1, 1), bool),) * 2,
        0.2,
        np.array([5.0, 8.0]),
        {"expression_clocks": [5, 8]},
    )
    actual = reference.predict(
        query, (), (0,), indices=(np.zeros(1, int),) * 2
    ).log_likelihood
    initial = terminal @ np.linalg.matrix_power(transition, 3)
    between = np.linalg.matrix_power(transition, 3)
    oracle = logsumexp(
        [
            np.log(initial[a] * between[a, b])
            + poisson.logpmf(1, 0.2 * np.exp(2 * 0.5 * a - 0.5))
            + poisson.logpmf(0, 0.2 * np.exp(2 * 0.5 * b - 0.5))
            for a, b in product(range(2), repeat=2)
        ]
    )
    assert_allclose(actual, oracle, atol=1e-12)
    counts = tuple(
        np.array([[1 if clock == 5 else 0 if clock == 8 else 9999]])
        for clock in range(3, 9)
    )
    masks = tuple(np.full((1, 1), clock in (5, 8)) for clock in range(3, 9))
    expanded = ComparisonVisits(
        (np.ones((1, 1)),) * 6,
        counts,
        masks,
        0.2,
        np.arange(3.0, 9.0),
        {"expression_clocks": list(range(3, 9))},
    )
    full = reference.predict(
        expanded, (), (0,), indices=(np.zeros(1, int),) * 6
    ).log_likelihood
    assert_allclose(full, actual, atol=1e-12)
    assert_array_equal(
        expanded.take_visits((2, 5)).metadata["expression_clocks"], [5, 8]
    )
    return {
        "score": actual,
        "enumeration_difference": actual - oracle,
        "masked_skipped_slot_difference": full - actual,
    }


def barrier_replay():
    mechanism_names = (
        "sampling_only",
        "local_response",
        "return",
        "gradual_learning",
        "map_specific_drift",
    )
    for mechanism in mechanism_names:
        for sham in (False, True):
            for balanced in (False, True):
                cfg = BarrierCycleConfig(
                    mechanism=mechanism,
                    sham=sham,
                    counterbalanced=balanced,
                    bins_per_trial=80,
                )
                obs, truth = simulate_barrier_cycle(cfg)
                bigger, extra = simulate_barrier_cycle(
                    BarrierCycleConfig(
                        **(cfg.__dict__ | {"n_neurons": 6, "n_visits": 13})
                    )
                )
                for v in range(12):
                    assert_array_equal(obs.position[v], bigger.position[v])
                    assert_array_equal(obs.counts[v], bigger.counts[v][:, :4])
                    assert_array_equal(
                        truth.realized_rates[v], extra.realized_rates[v][:, :4]
                    )
                    assert_array_equal(truth.map_rates[v], extra.map_rates[v][:, :4])
                    assert (
                        np.linalg.norm(np.diff(obs.position[v], axis=0), axis=1).max()
                        <= 22 * cfg.dt + 1e-12
                    )
                assert (
                    len(bigger.counts)
                    == len(bigger.calendar_days)
                    == len(bigger.metadata["timestamps"])
                )
                events = obs.metadata["events"]
                for choice in obs.metadata["choices"]:
                    past = sum(
                        e["type"] == "encounter"
                        and (e["visit"], e["bin"]) < (choice["visit"], choice["bin"])
                        for e in events
                    )
                    assert choice["past_encounters"] == past
    normal, _ = simulate_barrier_cycle(BarrierCycleConfig(bins_per_trial=80))
    reverse, _ = simulate_barrier_cycle(
        BarrierCycleConfig(bins_per_trial=80, reverse_routes=True)
    )
    assert any(
        not np.array_equal(a, b)
        for a, b in zip(normal.position, reverse.position, strict=True)
    )
    return {
        "mechanism_sham_timing_counterbalance_combinations": 20,
        "population_visit_prefix_preserved": True,
        "trajectory_bound_cm_per_bin": 4.4,
        "counterbalance_changes_paths": True,
    }


def barrier_truth():
    obs, truth = simulate_barrier_cycle(
        BarrierCycleConfig(mechanism="sampling_only", bins_per_trial=40)
    )
    delta = float(np.max(np.abs(truth.grid_rates[0] - truth.grid_rates[1])))
    assert np.all(np.concatenate(truth.states) == 0)
    assert delta == 0, f"Stationary null grid truth alternates by {delta} Hz"
    return {"null_grid_change_hz": delta}


def barrier_interventions():
    schedules = []
    for balanced in (False, True):
        obs, _ = simulate_barrier_cycle(
            BarrierCycleConfig(bins_per_trial=40, n_visits=13, counterbalanced=balanced)
        )
        epochs = obs.metadata["geometry_epochs"]
        changes = [v for v in range(1, len(epochs)) if epochs[v] != epochs[v - 1]]
        intervention = [
            e
            for e in obs.metadata["events"]
            if e["type"] in ("insertion", "removal", "delayed_reintroduction")
        ]
        assert changes == [e["visit"] for e in intervention]
        assert intervention[2]["calendar_day"] - intervention[1]["calendar_day"] == 14
        assert [e["visit"] for e in intervention[:3]] == (
            [4, 8, 10] if balanced else [2, 6, 8]
        )
        schedules.append(
            {
                "counterbalanced": balanced,
                "geometry_change_visits": changes,
                "removal_reintroduction_days": 14,
            }
        )
    return schedules


def main():
    root = Path(__file__).resolve().parents[4]
    source_files = [
        "multi_map_diagnostics.py",
        "multi_map_gamma_fields.py",
        "multi_map_indexed_gamma.py",
        "multi_map_local_fields.py",
        "multi_map_geometry_epochs.py",
        "multi_map_comparison.py",
        "multi_map_field_uncertainty.py",
        "simulate/physical_chronic.py",
        "simulate/barrier_cycle.py",
    ]
    result = {
        "reviewer": "/root/phase2_independent_review",
        "source_sha256": {
            name: hashlib.sha256(
                (root / "src/state_space_practice" / name).read_bytes()
            ).hexdigest()
            for name in source_files
        },
        "checks": {},
    }
    for check in (
        physical_export,
        physical_replay,
        gamma_unseen,
        physical_support,
        local_clock,
        barrier_replay,
        barrier_truth,
        barrier_interventions,
    ):
        try:
            result["checks"][check.__name__] = {"passed": True, "evidence": check()}
        except Exception as error:
            result["checks"][check.__name__] = {
                "passed": False,
                "error": f"{type(error).__name__}: {error}",
            }
    output = Path(__file__).with_name("new-primitives-checks.json")
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["checks"], indent=2))


if __name__ == "__main__":
    main()
