"""Common-map support and chronological diagnostics for mechanism comparisons."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
from numpy.typing import NDArray

from state_space_practice.multi_map_comparison import ComparisonVisits

FloatArray = NDArray[np.float64]
Context = tuple[int, ...]


def measured_contexts(observations: Any) -> tuple[NDArray[np.int64], ...]:
    """Position, travel direction, geometry, route, phase and speed strata.

    Physical bins/geometry come from the supplied registry. Route is the measured
    current edge/history, never the eventual destination. Defaults denote a single
    recorded route/task condition, not a guessed behavioral label.
    """
    position_bin_width = int(observations.metadata.get("position_bin_width", 1))
    if position_bin_width < 1:
        raise ValueError("Positive declared position bin width required")
    epochs = observations.metadata.get(
        "geometry_epochs", [0] * len(observations.counts)
    )
    result = []
    for v, (position, heading, stationary, speed) in enumerate(
        zip(
            observations.location_bins,
            observations.heading,
            observations.stationary,
            observations.speed,
            strict=True,
        )
    ):
        direction = np.where(
            stationary,
            4,
            ((np.nan_to_num(heading) + np.pi) % (2 * np.pi) / (np.pi / 2)).astype(int),
        )
        geometry = np.broadcast_to(np.asarray(epochs[v], dtype=int), position.shape)
        route = np.asarray(
            observations.metadata.get(
                "route_ids", [np.zeros(len(x), int) for x in observations.counts]
            )[v],
            dtype=int,
        )
        phase = np.asarray(
            observations.metadata.get(
                "task_phases", [np.zeros(len(x), int) for x in observations.counts]
            )[v],
            dtype=int,
        )
        speed_bin = np.digitize(speed, [1.0, 10.0, 25.0])
        context = np.column_stack(
            (
                position // position_bin_width,
                direction,
                geometry,
                route,
                phase,
                speed_bin,
            )
        ).astype(np.int64)
        # Unmeasured heading/speed is not a context, never a real stratum.
        unknown = (
            ~np.asarray(stationary, bool) & ~np.isfinite(heading)
        ) | ~np.isfinite(speed)
        context[~np.asarray(observations.valid_behavior[v], bool) | unknown] = -1
        result.append(context)
    return tuple(result)


@dataclass(frozen=True)
class SharedMapSupport:
    """Training-only support for every compared map at exactly the same context."""

    exposure: dict[Context, FloatArray]
    effective_exposure: dict[Context, FloatArray]
    independent_visits: dict[Context, NDArray[np.int64]]
    mean_design: dict[Context, FloatArray]
    second_moment: dict[Context, FloatArray]
    seconds: float
    visits: int
    n_neurons: int
    n_maps: int

    @classmethod
    def fit(
        cls,
        train: ComparisonVisits,
        contexts: tuple[NDArray[np.int64], ...],
        probabilities: tuple[FloatArray, ...],
        *,
        seconds: float = 1.0,
        visits: int = 2,
        confidence: float = 0.8,
    ) -> SharedMapSupport:
        if seconds <= 0 or visits < 1 or not 0.5 < confidence <= 1:
            raise ValueError(
                "Positive exposure/visit thresholds and confident map assignment required"
            )
        if len(contexts) != len(train.design) or len(probabilities) != len(
            train.design
        ):
            raise ValueError("Context/probability visit axes must match training")
        k = probabilities[0].shape[1]
        exposure: dict[Context, FloatArray] = {}
        effective: dict[Context, FloatArray] = {}
        independent: dict[Context, NDArray[np.int64]] = {}
        design_sum: dict[Context, FloatArray] = {}
        design_count: dict[Context, int] = {}
        design_moments: dict[Context, FloatArray] = {}
        for z, masks, ctx, gamma in zip(
            train.design, train.masks, contexts, probabilities, strict=True
        ):
            if (
                len(ctx) != len(z)
                or gamma.shape != (len(z), k)
                or np.any(gamma < 0)
                or not np.allclose(gamma.sum(1), 1)
            ):
                raise ValueError(
                    "Normalized map probabilities and measured contexts required"
                )
            contributions: dict[Context, FloatArray] = {}
            for t in range(len(z)):
                if not masks[t].any():
                    continue
                key = tuple(int(x) for x in ctx[t])
                if key not in exposure:
                    exposure[key] = np.zeros((k, train.n_neurons))
                    effective[key] = np.zeros_like(exposure[key])
                    independent[key] = np.zeros((k, train.n_neurons), dtype=np.int64)
                    design_sum[key] = np.zeros(train.n_basis)
                    design_count[key] = 0
                    design_moments[key] = np.zeros((train.n_basis, train.n_basis))
                effective[key] += train.dt * gamma[t, :, None] * masks[t]
                design_sum[key] += z[t]
                design_moments[key] += np.outer(z[t], z[t])
                design_count[key] += 1
                if gamma[t].max() >= confidence:
                    value = contributions.setdefault(
                        key, np.zeros((k, train.n_neurons))
                    )
                    value[int(gamma[t].argmax())] += train.dt * masks[t]
            for key, value in contributions.items():
                exposure[key] += value
                independent[key] += value > 0
        mean = {key: value / design_count[key] for key, value in design_sum.items()}
        moments = {
            key: value / design_count[key] for key, value in design_moments.items()
        }
        for values in (exposure, effective, independent, mean, moments):
            for array in values.values():
                array.setflags(write=False)
        return cls(
            exposure,
            effective,
            independent,
            mean,
            moments,
            seconds,
            visits,
            train.n_neurons,
            k,
        )

    def qualified(self, key: Context) -> NDArray[np.bool_]:
        if key not in self.exposure:
            return np.zeros(self.n_neurons, bool)
        return np.asarray(
            (
                (self.exposure[key] >= self.seconds - 1e-10)
                & (self.independent_visits[key] >= self.visits)
            ).all(0),
            dtype=bool,
        )

    def target_masks(
        self, query: ComparisonVisits, contexts: tuple[NDArray[np.int64], ...]
    ) -> tuple[NDArray[np.bool_], ...]:
        if query.n_neurons != self.n_neurons or len(contexts) != len(query.design):
            raise ValueError("Registered context/neuron axes must match query")
        result = []
        for ctx, masks in zip(contexts, query.masks, strict=True):
            if len(ctx) != len(masks):
                raise ValueError("Query context time axis does not match observations")
            result.append(
                masks
                & np.stack([self.qualified(tuple(int(x) for x in row)) for row in ctx])
            )
        return tuple(result)

    def separation(
        self, weights: FloatArray, targets: tuple[int, ...]
    ) -> list[float | None]:
        """Log-rate RMS on equally weighted common training contexts/target cells."""
        if weights.shape != (
            self.n_neurons,
            len(next(iter(self.mean_design.values())))
            if self.mean_design
            else weights.shape[1],
            self.n_maps,
        ):
            raise ValueError("Fields must match the training support axes")
        sums = np.zeros((self.n_maps, self.n_maps))
        count = 0
        for key in self.mean_design:
            neurons = [n for n in targets if self.qualified(key)[n]]
            if not neurons:
                continue
            for a in range(self.n_maps):
                for b in range(a + 1, self.n_maps):
                    delta = weights[neurons, :, a] - weights[neurons, :, b]
                    sums[a, b] += np.einsum(
                        "nb,bc,nc->", delta, self.second_moment[key], delta
                    )
            count += len(neurons)
        return [
            float(np.sqrt(max(0.0, sums[a, b]) / count)) if count else None
            for a in range(self.n_maps)
            for b in range(a + 1, self.n_maps)
        ]


def chronological_state_summary(
    data: ComparisonVisits,
    probabilities: tuple[FloatArray, ...],
    *,
    observed: tuple[NDArray[np.bool_], ...] | None = None,
    confidence: float = 0.8,
) -> dict[str, Any]:
    """Confidence-qualified expression/return intervals; gaps censor dwell times.

    Probabilities may be filtered or smoothed; the caller records which. No state
    or transition time is filled into an unobserved bin or an overnight gap.
    """
    visible = (
        tuple(np.asarray(m.any(1), dtype=bool) for m in data.masks)
        if observed is None
        else observed
    )
    timestamps = data.metadata.get("timestamps")
    starts = (
        np.array([datetime.fromisoformat(str(x)).timestamp() for x in timestamps])
        if timestamps is not None
        else data.clocks * 86400
    )
    if len(starts) != len(data.design):
        raise ValueError("One timestamp at each real visit boundary required")
    dwell: list[dict[str, Any]] = []
    returns: list[dict[str, Any]] = []
    expression: list[dict[str, Any]] = []
    last: dict[int, float] = {}
    interrupted: set[int] = set()
    occupancy = []
    for visit, (g, mask) in enumerate(zip(probabilities, visible, strict=True)):
        if g.shape[0] != len(mask) or not np.allclose(g.sum(1), 1):
            raise ValueError("Normalized probabilities and observed rows required")
        path = np.where(mask & (g.max(1) >= confidence), g.argmax(1), -1)
        occupancy.append(g[np.asarray(mask)].mean(0).tolist() if np.any(mask) else None)
        boundaries = np.r_[0, np.flatnonzero(path[1:] != path[:-1]) + 1, len(path)]
        for lo, hi in zip(boundaries[:-1], boundaries[1:], strict=True):
            state = int(path[lo])
            if state < 0:
                continue
            start = float(starts[visit] + lo * data.dt)
            end = float(starts[visit] + hi * data.dt)
            dwell.append(
                dict(
                    visit=visit,
                    map=state,
                    start_seconds=start,
                    end_seconds=end,
                    duration_seconds=(hi - lo) * data.dt,
                    left_censored=lo == 0 or path[lo - 1] < 0,
                    right_censored=hi == len(path) or path[hi] < 0,
                )
            )
            if state in last and state in interrupted:
                returns.append(
                    dict(
                        map=state,
                        previous_expression_end_seconds=last[state],
                        return_expression_start_seconds=start,
                        calendar_gap_days=(start - last[state]) / 86400,
                        transition_time_in_gap=None,
                    )
                )
                interrupted.discard(state)
            interrupted.update(k for k in last if k != state)
            last[state] = end
            expression.append(
                dict(
                    visit=visit,
                    map=state,
                    first_observed_seconds=start,
                    last_observed_seconds=end,
                )
            )
    return dict(
        occupancy_by_visit=occupancy,
        expressions=expression,
        returns=returns,
        dwell_segments=dwell,
        description="Observed confidence-qualified segments, not a fitted general duration law",
        overnight_transition_times_imputed=False,
    )


def learned_local_groups(
    residuals: FloatArray,
    *,
    max_group_size: int = 3,
    minimum_correlation: float = 0.25,
    observed: NDArray[np.bool_] | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Greedy training-residual groups; held-out activity cannot define assemblies."""
    r = np.asarray(residuals, float)
    if r.ndim != 2 or len(r) < 3 or max_group_size < 1 or not np.isfinite(r).all():
        raise ValueError(
            "Finite training-window residuals and a positive group cap required"
        )
    mask = np.ones(r.shape, bool) if observed is None else np.asarray(observed)
    if mask.shape != r.shape or mask.dtype != np.bool_:
        raise ValueError("Training residual observation masks must match cells/windows")
    corr = np.eye(r.shape[1])
    for first in range(r.shape[1]):
        for second in range(first + 1, r.shape[1]):
            common = mask[:, first] & mask[:, second]
            if common.sum() < 3:
                value = 0.0
            else:
                a = r[common, first] - r[common, first].mean()
                b = r[common, second] - r[common, second].mean()
                norm = np.linalg.norm(a) * np.linalg.norm(b)
                value = float(a @ b / norm) if norm > 0 else 0.0
            corr[first, second] = corr[second, first] = value
    remaining = set(range(r.shape[1]))
    groups = []
    while remaining:
        seed = min(remaining)
        group = [seed]
        remaining.remove(seed)
        while remaining and len(group) < max_group_size:
            candidates = sorted(remaining)
            similarities = np.array(
                [min(corr[n, g] for g in group) for n in candidates]
            )
            best = int(similarities.argmax())
            if similarities[best] < minimum_correlation:
                break
            group.append(candidates[best])
            remaining.remove(candidates[best])
        groups.append(tuple(sorted(group)))
    return tuple(groups)
