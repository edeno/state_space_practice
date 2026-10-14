# ruff: noqa: E402
"""Small independent-visit A-B-A recovery with dropout and unsupported fields.

Run through uv. Truth enters only the evaluator. Large recordings/parameters stay
under ignored output; compact metrics and figures can be copied to docs/validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import platform
import tempfile
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402

from state_space_practice import MultiMapPlaceFieldModel  # noqa: E402
from state_space_practice.simulate.multi_map_evaluation import rate_nrmse
from state_space_practice.recordings import VisitSubset  # noqa: E402
from state_space_practice.simulate.chronic_multi_map import (
    ChronicMultiMapRecording,  # noqa: E402
)


class PureVisitRecording:
    """Each observed visit uses the first half of a predeclared long simulated visit.

    Starts are A-B-A-B-A; no compute chunk creates a visit. The fitter reads only
    the observed design/count/mask API, not simulator truth or fitted coefficients.
    """

    def __init__(self, seed: int) -> None:
        self.generator = ChronicMultiMapRecording(
            n_neurons=16,
            n_basis=8,
            n_grid=64,
            lengths=(6400,) * 5,
            dt=0.1,
            seed=seed,
            dropout=True,
            dwell_bins=3200,
        )
        self.lengths = (3200,) * 5
        self.n_neurons, self.n_basis, self.n_covariates = 16, 8, 0
        self.metadata = {
            **self.generator.metadata,
            "observed_visit_bins": 3200,
            "scenario": "independent A-B-A training, B-A held-out visits",
        }
        self.fingerprint = hashlib.sha256(
            (self.generator.fingerprint + ":first-half-visits").encode()
        ).hexdigest()

    def read_design(self, visit: int, start: int, stop: int):
        return self.generator.read_design(visit, start, stop)

    def read_counts(self, visit: int, start: int, stop: int, neurons: slice):
        return self.generator.read_counts(visit, start, stop, neurons)

    def read_covariates(self, visit: int, start: int, stop: int):
        return None

    def design_grid(self):
        return self.generator.design_grid()

    def read_indices(self, visit: int, start: int, stop: int):
        return self.generator.read_indices(visit, start, stop)


def run_seed(seed: int, out: Path) -> dict:
    """Execute the declared pure A-B-A experiment; truth enters evaluation only."""
    recording = PureVisitRecording(seed)
    work = Path(tempfile.mkdtemp(prefix=f"seed-{seed}-", dir=out))
    train = VisitSubset(recording, (0, 1, 2))
    heldout = VisitSubset(recording, (3, 4))
    model = MultiMapPlaceFieldModel(
        2, 0.1, penalty=0.2, seed=seed, init_window_bins=400, neuron_batch_size=8
    )
    start = time.perf_counter()
    model.fit_recording(
        train,
        work_dir=work,
        chunk_size=400,
        max_iter=30,
        retain_posterior=True,
        support_neurons=tuple(range(16)),
        hmm_algorithm="parallel",
    )
    elapsed = time.perf_counter() - start
    assert model.streaming_result_.path is not None
    inferred = model.streaming_result_.read("smoothed", sequence=0).argmax(1)
    permutation = np.array([0, 1]) if np.mean(inferred == 0) > 0.5 else np.array([1, 0])
    accuracy = []
    for visit in range(3):
        inferred = model.streaming_result_.read("smoothed", sequence=visit).argmax(1)
        accuracy.append(float(np.mean(permutation[inferred] == visit % 2)))
    evaluation = model.predict_recording(
        heldout,
        chunk_size=400,
        algorithm="parallel",
        retention="disk",
        output=work / "heldout",
    )
    future_accuracy = [
        float(
            np.mean(
                permutation[evaluation.read("smoothed", sequence=visit).argmax(1)]
                == (visit + 3) % 2
            )
        )
        for visit in range(2)
    ]
    grid = recording.design_grid()
    actual = np.exp(np.einsum("gb,nbk->gnk", grid, np.asarray(model.weights_)))
    expected = np.exp(
        np.einsum(
            "gb,nbk->gnk",
            grid,
            recording.generator.truth_weights[:, :, permutation],
        )
    )
    correlation = np.array(
        [
            [
                np.corrcoef(actual[:, n, k], expected[:, n, k])[0, 1]
                if actual[:, n, k].std() > 0 and expected[:, n, k].std() > 0
                else np.nan
                for k in range(2)
            ]
            for n in range(16)
        ]
    )
    qualified = np.asarray(model.glm_supported_) & (
        model.recording_support_.confident_seconds.sum(0) >= 1.0
    )
    metrics = dict(
        seed=seed,
        status=(
            "unresolved"
            if not qualified.any() or not np.isfinite(correlation[qualified]).all()
            else "converged"
            if model.converged_
            else "nonconverged"
        ),
        training_accuracy=accuracy,
        heldout_conditional_state_accuracy=future_accuracy,
        minimum_qualified_field_correlation=float(correlation[qualified].min())
        if qualified.any() and np.isfinite(correlation[qualified]).all()
        else None,
        qualified_field_count=int(qualified.sum()),
        qualified_field_counts_by_map=qualified.sum(0).tolist(),
        field_correlations=[
            [float(v) if np.isfinite(v) else None for v in row] for row in correlation
        ],
        undefined_correlations=int((~np.isfinite(correlation)).sum()),
        qualified_fields=qualified.tolist(),
        qualified_rate_nrmse=rate_nrmse(actual[:, qualified], expected[:, qualified])
        if qualified.any()
        else None,
        unconditional_rate_nrmse=rate_nrmse(
            actual.reshape(len(grid), -1), expected.reshape(len(grid), -1)
        ),
        maximum_independent_visits_by_map=model.recording_support_.independent_visits.max(
            axis=(0, 1)
        ).tolist(),
        minimum_unconditional_field_correlation=float(correlation.min())
        if np.isfinite(correlation).all()
        else None,
        unsupported_neuron_map_count=int((~qualified).sum()),
        identity_overlap_connected=model.identity_overlap_connected_,
        heldout_forward_score=model.score_recording(
            heldout, chunk_size=400, algorithm="parallel"
        ),
        converged=model.converged_,
        accepted_objectives=model.log_likelihood_history_,
        fit_seconds=elapsed,
        input_fingerprint=recording.fingerprint,
    )
    np.savez(
        out / f"fields-{seed}.npz",
        fitted=actual,
        truth=expected,
        qualified=qualified,
        weights=np.asarray(model.weights_),
        transition=np.asarray(model.transition_matrix_),
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("output/multi-map-place-fields/chronic-validation-v2"),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[921, 922, 923])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in args.seeds:
        try:
            results.append(run_seed(seed, args.out))
        except Exception as error:
            results.append(
                dict(
                    seed=seed,
                    status="failed",
                    error_type=type(error).__name__,
                    error=str(error),
                )
            )
    source_root = Path(__file__).resolve().parents[1]
    sources = [
        Path(__file__).resolve(),
        *[
            source_root / "src/state_space_practice" / name
            for name in (
                "simulate/chronic_multi_map.py",
                "multi_map_place_field.py",
                "recordings.py",
                "streaming_hmm.py",
                "streaming_fit.py",
                "recording_support.py",
            )
        ],
    ]
    summary = dict(
        protocol="pure-visit-recovery-v2",
        generator_version="chronic-matched-v2",
        precision="float64/highest",
        software=dict(
            python=platform.python_version(), jax=jax.__version__, numpy=np.__version__
        ),
        seed_roles=dict(
            declared_recovery=args.seeds,
            tuning="fixed legacy settings; no final-test tuning",
        ),
        support_thresholds=dict(
            confident_probability=0.8,
            confident_seconds=1.0,
            effective_bins="B+1",
            repeated_visit_threshold=2,
            qualification="GLM/exposure qualification is distinct from repeated-visit support",
        ),
        source_hashes={
            str(p.relative_to(source_root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sources
        },
        outcomes={
            status: sum(r["status"] == status for r in results)
            for status in ("converged", "nonconverged", "unresolved", "failed")
        },
        attempted=len(args.seeds),
        scope="Matched static Poisson maps; training A-B-A visits and untouched B-A visits, changing unit availability. Label permutation frozen on training visit 0. Unsupported fields remain in unconditional recovery metrics. No drift, gain, identity-error or biological-recurrence claim.",
        configuration=dict(
            dt=0.1,
            n_neurons=16,
            n_basis=8,
            n_grid=64,
            training_visits=3,
            heldout_visits=2,
            bins_per_visit=3200,
        ),
        results=results,
    )
    (args.out / "results.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
