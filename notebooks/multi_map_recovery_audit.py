# %%
"""Default population-spline recovery with evaluator-only sampling diagnostics.

Run with ``uv run --no-sync python notebooks/multi_map_recovery_audit.py``.
No planted states or centers enter the ordinary fit. The separate oracle GLM
is explicitly diagnostic; it cannot select fit settings or validate extrapolation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402

from state_space_practice import MultiMapPlaceFieldModel  # noqa: E402
from state_space_practice.multi_map_place_field import update_map_weights  # noqa: E402
from state_space_practice.place_field_model import evaluate_basis  # noqa: E402
from state_space_practice.simulate.multi_map_evaluation import (  # noqa: E402
    field_center_support,
)
from state_space_practice.simulate_data import (  # noqa: E402
    gaussian_place_field_rate,
    simulate_multi_map_session,
)
from state_space_practice.utils import find_permutation  # noqa: E402


def field_correlations(prediction: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [
                np.corrcoef(prediction[:, n, k], truth[:, n, k])[0, 1]
                for k in range(truth.shape[2])
            ]
            for n in range(truth.shape[1])
        ]
    )


def run_audit() -> dict[str, Any]:
    settings = dict(
        n_neurons=8,
        total_time=300.0,
        dt=0.02,
        dwell_time=20.0,
        map_separation=1.0,
    )
    session = simulate_multi_map_session(**settings, rng=np.random.default_rng(0))
    z, counts = session["design_matrix"], session["spikes"]
    fit_start = time.perf_counter()
    model = MultiMapPlaceFieldModel(2, session["dt"]).fit(z, counts, max_iter=50)
    fit_seconds = time.perf_counter() - fit_start
    path = np.asarray(model.viterbi_path())
    permutation = np.asarray(find_permutation(session["states"], path))
    x, y = np.meshgrid(np.linspace(0, 80, 20), np.linspace(0, 80, 20), indexing="ij")
    grid = np.column_stack([x.ravel(), y.ravel()])
    grid_design = np.asarray(evaluate_basis(grid, session["basis_info"]))
    prediction = np.asarray(model.predict_rate_map(grid_design))[:, :, permutation]
    truth = np.stack(
        [
            gaussian_place_field_rate(grid, session["centers"][:, :, k], 30, 1, 10)
            for k in range(2)
        ],
        axis=-1,
    )
    correlations = field_correlations(prediction, truth)
    seconds, visits = field_center_support(
        session["position"], session["states"], session["centers"], session["dt"], 10
    )
    supported = (seconds >= 1.0) & (visits >= 2)
    # Evaluator-only truth diagnostic, never an initialization or selection arm.
    oracle = update_map_weights(
        z,
        counts,
        np.eye(2)[session["states"]],
        np.eye(z.shape[1]),
        np.asarray(model.weights_)[:, :, permutation],
        session["dt"],
    )
    oracle_rates = np.exp(np.einsum("gb,nbk->gnk", grid_design, oracle.weights))
    oracle_correlations = field_correlations(oracle_rates, truth)
    interior = np.all((grid > 0) & (grid < 80), axis=1)
    interior_correlations = field_correlations(prediction[interior], truth[interior])
    fields = []
    for n in range(8):
        for k in range(2):
            map_positions = session["position"][session["states"] == k]
            fields.append(
                dict(
                    neuron=n,
                    true_map=k,
                    center_cm=session["centers"][n, :, k].tolist(),
                    center_neighborhood_seconds=float(seconds[n, k]),
                    independent_visits=int(visits[n, k]),
                    supported=bool(supported[n, k]),
                    nearest_observation_cm=float(
                        np.linalg.norm(
                            map_positions - session["centers"][n, :, k], axis=1
                        ).min()
                    ),
                    full_grid_correlation=float(correlations[n, k]),
                    interior_grid_correlation=float(interior_correlations[n, k]),
                    oracle_responsibility_correlation=float(oracle_correlations[n, k]),
                )
            )
    root = Path(__file__).resolve().parents[1]
    sources = [
        "notebooks/multi_map_recovery_audit.py",
        "src/state_space_practice/multi_map_place_field.py",
        "src/state_space_practice/place_field_model.py",
        "src/state_space_practice/simulate_data.py",
        "src/state_space_practice/simulate/multi_map_evaluation.py",
        "src/state_space_practice/utils.py",
    ]
    rss_divisor = 1024**2 if sys.platform == "darwin" else 1024
    return dict(
        settings={**settings, "seed": 0, "max_iter": 50, "penalty": "identity"},
        support_screen=dict(
            radius_cm=10.0,
            min_seconds=1.0,
            min_independent_visits=2,
            independent_visit_gap_seconds=1.0,
            adopted_after_independent_review=True,
            purpose="Evaluator-only planted-field support; not a field-uncertainty guarantee",
        ),
        fit=dict(
            converged=model.converged_,
            state_accuracy=float(
                np.mean(np.argsort(permutation)[path] == session["states"])
            ),
            map_label_permutation=permutation.tolist(),
            transition_diagonals_by_true_map=np.diag(model.transition_matrix_)[
                permutation
            ].tolist(),
            true_transition_diagonals=np.diag(session["transition_matrix"]).tolist(),
            seconds=fit_seconds,
            process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / rss_divisor,
            devices=[str(device) for device in jax.devices()],
            dtype=str(model.weights_.dtype),
            compilation_included=True,
        ),
        original_unconditional_gate=dict(
            threshold=0.9,
            passed=bool(np.all(correlations >= 0.9)),
            minimum_correlation=float(correlations.min()),
            minimum_oracle_responsibility_correlation=float(oracle_correlations.min()),
        ),
        support_qualified_gate=dict(
            threshold=0.9,
            fields_per_map=supported.sum(0).tolist(),
            passes_nonempty_guard=bool(np.all(supported.sum(0) >= 5)),
            passed=bool(
                np.all(supported.sum(0) >= 5) and np.all(correlations[supported] >= 0.9)
            ),
            minimum_correlation=float(correlations[supported].min()),
        ),
        diagnostics=dict(
            oracle_only=True,
            oracle_glm_all_converged=bool(np.all(oracle.converged)),
            zero_design_grid_rows=int(np.sum(np.all(grid_design == 0, axis=1))),
            y_interval_edges_cm=np.arange(0, 85, 5).tolist(),
            y_exposure_seconds_by_true_map=[
                (
                    np.histogram(
                        session["position"][session["states"] == k, 1],
                        bins=np.arange(0, 85, 5),
                    )[0]
                    * session["dt"]
                ).tolist()
                for k in range(2)
            ],
            map_exposure_seconds=(
                np.bincount(session["states"], minlength=2) * session["dt"]
            ).tolist(),
        ),
        fields=fields,
        source_sha256={
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in sources
        },
        limits=[
            "Training reconstruction and evaluator-only planted-field support, not held-out field calibration",
            "The original unsupported-field failure is preserved; ordinary fitting receives only design and spikes",
            "No fit settings or seeds were selected using these correlations",
            "The support screen is descriptive and does not establish calibrated extrapolation or biological map identity",
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/multi-map-place-fields/recovery-audit.json"),
    )
    args = parser.parse_args()
    result = run_audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                key: result[key]
                for key in ["original_unconditional_gate", "support_qualified_gate"]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
