"""Held-out cross-panel comparison of multi-map field families.

Shared steps for mechanism comparisons on chronological visits: fit static
maps from several EM starts, build drift directions, and score query visits by
frozen-field cross-panel prediction summed over even/odd neuron folds. Scores
apply to drifting-field references and to shared population-rate references
(:class:`~state_space_practice.multi_map_gain_grid.GainGridReference`).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from state_space_practice.multi_map_comparison import ComparisonVisits
from state_space_practice.multi_map_field_uncertainty import (
    FieldDriftReference,
    drift_modes,
)
from state_space_practice.multi_map_gain_grid import GainGridReference
from state_space_practice.multi_map_place_field import MultiMapPlaceFieldModel


class PanelScore(NamedTuple):
    """Held-out log-likelihood summed over both neuron folds."""

    log_likelihood: float
    entries: int
    converged: bool

    @property
    def nats_per_entry(self) -> float:
        return self.log_likelihood / self.entries if self.entries else float("nan")


def even_odd_panels(
    n_neurons: int,
) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
    """Two folds: even neurons condition and odd are scored, then the reverse."""
    even, odd = tuple(range(0, n_neurons, 2)), tuple(range(1, n_neurons, 2))
    return ((even, odd), (odd, even))


def best_static_fit(
    train: ComparisonVisits,
    n_maps: int,
    precision: NDArray[np.float64],
    *,
    starts: tuple[int, ...] = (0, 1),
    init_windows: tuple[int, ...] = (40,),
    max_iter: int = 100,
    max_newton_iter: int = 150,
) -> tuple[MultiMapPlaceFieldModel | None, list[dict[str, Any]]]:
    """Highest penalized training objective over initialization windows and starts.

    Each (window, start) pair runs EM from k-means on population vectors over
    ``window`` bins (at least ``n_basis + 2``). Short windows are noisy and
    long ones blur within-visit switches, so several scales are searched. The
    objective is the masked training log-likelihood minus the quadratic field
    penalty. Every attempt, including errors, is returned. Returns
    ``(None, attempts)`` when no attempt gives a finite objective.
    """
    x, y, mask = train.dense_fit_inputs()
    attempts: list[dict[str, Any]] = []
    best: tuple[float, MultiMapPlaceFieldModel] | None = None
    for window, start in [(w, s) for w in init_windows for s in starts]:
        try:
            model = MultiMapPlaceFieldModel(
                n_maps,
                train.dt,
                penalty=precision,
                seed=start,
                init_window_bins=max(window, train.n_basis + 2),
            ).fit(
                x, y, obs_mask=mask, max_iter=max_iter, max_newton_iter=max_newton_iter
            )
        except Exception as error:
            attempts.append(
                dict(
                    start=start, window=window, error=f"{type(error).__name__}: {error}"
                )
            )
            continue
        w = np.asarray(model.weights_)
        objective = float(model.score(x, y, obs_mask=mask)) - 0.5 * float(
            np.einsum("nbk,bc,nck->", w, precision, w)
        )
        attempts.append(
            dict(
                start=start,
                window=window,
                objective=objective,
                converged=bool(model.converged_),
            )
        )
        if np.isfinite(objective) and (best is None or objective > best[0]):
            best = (objective, model)
    return (None if best is None else best[1]), attempts


def drift_directions(
    model: MultiMapPlaceFieldModel, spatial_rank: int
) -> NDArray[np.float64]:
    """Shared spatial-deformation and heading-change amplitudes per map.

    Returns
    -------
    NDArray, shape (n_neurons, n_basis, n_maps, n_modes)
    """
    return np.concatenate(
        [
            drift_modes(
                np.asarray(model.weights_),
                kind=kind,
                spatial_rank=spatial_rank,
                shared=True,
                map_specific=model.n_maps == 2,
            )
            for kind in ("spatial", "directional")
        ],
        axis=-1,
    )


def panel_score(
    reference: FieldDriftReference | GainGridReference,
    query: ComparisonVisits,
    target_masks: tuple[NDArray[np.bool_], ...],
) -> PanelScore:
    """Frozen-field log p(target panel | conditioning panel), both folds summed.

    A population-rate reference marginalizes its rate path exactly on its grid;
    its score is converged when its field EM converged.
    """
    panels = even_odd_panels(query.n_neurons)
    if isinstance(reference, GainGridReference):
        folds = [
            reference.predict(query, a, b, target_masks=target_masks) for a, b in panels
        ]
        return PanelScore(
            float(sum(f.log_likelihood for f in folds)),
            int(sum(f.observed_target_entries for f in folds)),
            reference.converged,
        )
    frozen = [
        reference.predict_frozen_fields(query, a, b, target_masks=target_masks)
        for a, b in panels
    ]
    return PanelScore(
        float(sum(f.log_likelihood for f in frozen)),
        int(sum(f.observed_target_entries for f in frozen)),
        all(f.converged for f in frozen),
    )


def paired_contrast(values: NDArray[np.float64]) -> dict[str, float]:
    """Across-seed mean, t 95% CI half-width and fraction of seeds above zero."""
    values = np.asarray(values, float)
    half = (
        float(
            stats.t.ppf(0.975, len(values) - 1)
            * values.std(ddof=1)
            / np.sqrt(len(values))
        )
        if len(values) > 1
        else float("nan")
    )
    return dict(
        mean=float(values.mean()) if len(values) else float("nan"),
        ci95_half_width=half,
        fraction_positive=float((values > 0).mean()) if len(values) else float("nan"),
    )
