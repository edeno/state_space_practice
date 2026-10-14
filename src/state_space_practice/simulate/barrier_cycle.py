"""Synthetic manipulation chronology with measured past-available behavior.

Insertion, encounter and successful detour are separate recorded events. Paths
never cross an unavailable edge. Sham and counterbalanced task orders share the
physical registry. Place-field truth is evaluator-only and is not a route label.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
from scipy.sparse.csgraph import shortest_path

from state_space_practice.simulate.recurrence_mechanisms import (
    MeasuredVisits,
    MechanismTruth,
    _graph,
    coordinate_poisson,
    coordinate_uniform,
)


@dataclass(frozen=True)
class BarrierCycleConfig:
    seed: int = 2000
    mechanism: str = "sampling_only"
    n_neurons: int = 4
    n_visits: int = 12
    trials_per_visit: int = 12
    bins_per_trial: int = 120
    dt: float = 0.2
    sham: bool = False
    counterbalanced: bool = False
    reverse_routes: bool = False
    spatial_rank: int = 4
    field_width_cm: float = 14.0


def simulate_barrier_cycle(
    config: BarrierCycleConfig,
) -> tuple[MeasuredVisits, MechanismTruth]:
    if (
        config.mechanism
        not in (
            "sampling_only",
            "local_response",
            "return",
            "gradual_learning",
            "map_specific_drift",
            "latent_learning",
        )
        or config.n_visits < 12
        or not 1 <= config.spatial_rank <= 10
    ):
        raise ValueError(
            "Declared barrier mechanism, full cycle, and valid rank required"
        )
    grid, adjacency = _graph()
    available = (adjacency > 0).astype(float)
    blocked = adjacency.copy()
    blocked[1, 2] = blocked[2, 1] = 0
    laplacian = np.diag(available.sum(1)) - available
    _, vectors = np.linalg.eigh(laplacian)
    basis = vectors[:, : config.spatial_rank]
    precision = np.eye(config.spatial_rank) + basis.T @ laplacian @ basis
    ids = np.arange(config.n_neurons)
    centers = (
        10 * coordinate_uniform(config.seed, 0, np.arange(2), ids, stream=41).T
    ).astype(int)
    second = (
        10 * coordinate_uniform(config.seed, 0, np.arange(2), ids, stream=42).T
    ).astype(int)
    peaks = (
        8 + 10 * coordinate_uniform(config.seed, 0, np.array([0]), ids, stream=43)[0]
    )
    directions = (
        -0.6
        + 1.2 * coordinate_uniform(config.seed, 0, np.array([0]), ids, stream=44)[0]
    )
    distance = shortest_path(adjacency, directed=False)
    rates = 0.15 + peaks[None, :, None] * (
        np.exp(-0.5 * (distance[:, centers] / config.field_width_cm) ** 2)
        + 0.35 * np.exp(-0.5 * (distance[:, second] / config.field_width_cm) ** 2)
    )
    position = []
    design = []
    heading = []
    stationary = []
    speed = []
    valid = []
    counts = []
    masks = []
    locations = []
    truth_rates = []
    truth_states = []
    grid_rates = []
    map_rates = []
    events = []
    choices = []
    route_ids = []
    task_phases = []
    epochs = []
    accessibility = []
    days = np.r_[
        np.array([0, 1, 2, 3, 4, 5, 6, 7, 20, 21, 22, 23], float),
        np.arange(max(0, config.n_visits - 12)) + 24.0,
    ]
    if config.counterbalanced:
        days[:12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 22, 23]
    insertion, removal, reintroduction = (
        (4, 8, 10) if config.counterbalanced else (2, 6, 8)
    )
    encounter_count = 0
    latent_ability = -1.5
    choice_probabilities = []
    for visit in range(config.n_visits):
        epoch = int(
            insertion <= visit < removal or reintroduction <= visit < reintroduction + 2
        )
        physical_epoch = 0 if config.sham else epoch
        epochs.append(physical_epoch)
        accessibility.append((blocked if physical_epoch else adjacency).tolist())
        event_type = (
            "insertion"
            if visit == insertion
            else "removal"
            if visit == removal or visit == reintroduction + 2
            else "delayed_reintroduction"
            if visit == reintroduction
            else None
        )
        if event_type:
            events.append(
                dict(
                    type=event_type,
                    visit=visit,
                    bin=0,
                    calendar_day=float(days[visit]),
                    sham=config.sham,
                    available_at_bin=0,
                )
            )
        nt = config.trials_per_visit * config.bins_per_trial
        p = np.empty((nt, 2))
        nodes = np.empty(nt, int)
        h = np.empty(nt)
        s = np.zeros(nt, bool)
        sp = np.full(nt, 22.0)
        route = np.empty(nt, int)
        states = np.zeros(nt, int)
        ability_trace = np.zeros(nt)
        active_a, active_b = 1, (6 if physical_epoch else 2)
        carried_distance = 0.0
        current_adjacency = blocked if physical_epoch else adjacency
        for trial in range(config.trials_per_visit):
            lo = trial * config.bins_per_trial
            hi = lo + config.bins_per_trial
            ability = 1 - np.exp(-encounter_count / 30)
            if config.mechanism == "latent_learning":
                ability = 1 / (1 + np.exp(-latent_ability))
            probability = 0.15 + 0.75 * ability if epoch else 0.85
            choice_probabilities.append(float(probability))
            chosen = bool(
                coordinate_uniform(
                    config.seed, visit, np.array([trial]), np.array([0]), stream=45
                )[0, 0]
                < probability
            )
            choice = dict(
                visit=visit,
                bin=lo,
                choice_correct=chosen,
                reward=int(chosen),
                error=int(not chosen),
                barrier=epoch,
                physical_barrier=physical_epoch,
                past_encounters=encounter_count,
                feature_available_bin=lo,
                reward_available_bin=hi - 1,
                sham=config.sham,
            )
            choices.append(choice)
            desired = (
                ([1, 6, 7, 2, 3, 4, 5, 0, 1] if chosen else [1, 0, 1, 6, 1, 0, 5, 0, 1])
                if physical_epoch
                else ([1, 2, 3, 4, 5, 0, 1] if chosen else [1, 0, 5, 4, 3, 2, 7, 6, 1])
            )
            if config.reverse_routes:
                desired = desired[::-1]
            _, predecessor = shortest_path(
                current_adjacency,
                directed=False,
                indices=active_b,
                return_predecessors=True,
            )
            bridge = [1]
            while bridge[-1] != active_b:
                bridge.append(int(predecessor[bridge[-1]]))
            bridge = bridge[::-1]
            prefix = [active_a, active_b] + bridge[1:]
            cycle_start = len(prefix) - 1
            path = prefix + desired[1:]
            edge = 0
            distance_along = carried_distance
            encountered = False
            successful = False
            for t in range(lo, hi):
                a, b = path[edge], path[edge + 1]
                edge_length = current_adjacency[a, b]
                if edge_length <= 0:
                    raise RuntimeError("Trajectory crossed unavailable edge")
                fraction = min(1.0, distance_along / edge_length)
                p[t] = grid[a] + fraction * (grid[b] - grid[a])
                nodes[t] = a if fraction < 0.5 else b
                h[t] = np.arctan2(*(grid[b] - grid[a])[::-1])
                route[t] = a * 10 + b
                s[t] = (t - lo) % 47 < 3
                ability_trace[t] = (
                    ability
                    if config.mechanism == "latent_learning"
                    else 1 - np.exp(-encounter_count / 30)
                )
                if epoch and not encountered and np.linalg.norm(p[t] - grid[1]) <= 5:
                    encountered = True
                    encounter_count += 1
                    events.append(
                        dict(
                            type="encounter",
                            visit=visit,
                            bin=t,
                            calendar_day=float(days[visit] + t * config.dt / 86400),
                            available_at_bin=t,
                            sham=config.sham,
                        )
                    )
                if (
                    physical_epoch
                    and chosen
                    and encountered
                    and not successful
                    and np.linalg.norm(p[t] - grid[2]) <= 5
                ):
                    successful = True
                    events.append(
                        dict(
                            type="successful_detour",
                            visit=visit,
                            bin=t,
                            calendar_day=float(days[visit] + t * config.dt / 86400),
                            available_at_bin=t,
                        )
                    )
                if s[t]:
                    h[t] = np.nan
                    sp[t] = 0
                else:
                    distance_along += 22 * config.dt
                if distance_along >= edge_length:
                    distance_along -= edge_length
                    edge += 1
                    if edge == len(path) - 1:
                        edge = cycle_start
                states[t] = (
                    (t // max(1, int(12 / config.dt)) + visit) % 2
                    if config.mechanism in ("return", "map_specific_drift")
                    else 0
                )
            active_a, active_b = path[edge], path[edge + 1]
            carried_distance = distance_along
            if config.mechanism == "latent_learning":
                # Persistent unmeasured proficiency changes both future choices
                # and preceding activity. Its independent innovations never enter
                # measured features; no causal interpretation is implied.
                innovation = np.random.default_rng(
                    np.random.SeedSequence([config.seed, 83, visit, trial])
                ).normal(0, 0.25)
                latent_ability = 0.98 * latent_ability + 0.035 * epoch + innovation
        contrast = np.broadcast_to(directions, (nt, config.n_neurons)).copy()
        if config.mechanism == "gradual_learning":
            contrast *= 0.1 + 0.9 * ability_trace[:, None]
        r = rates[
            nodes[:, None], np.arange(config.n_neurons)[None, :], states[:, None]
        ] * np.exp(np.nan_to_num(np.cos(h))[:, None] * contrast)
        maps = rates[nodes] * np.exp(
            np.nan_to_num(np.cos(h))[:, None, None] * contrast[:, :, None]
        )
        if config.mechanism == "latent_learning":
            cell_loading = np.where(ids % 2, -1.0, 1.0)
            modulation = np.exp(2 * (ability_trace[:, None] - 0.5) * cell_loading)
            r *= modulation
            maps *= modulation[..., None]
        if config.mechanism == "local_response" and physical_epoch:
            local = np.isin(nodes, [1, 2, 6, 7])
            r[local, :2] *= 0.2
            maps[local, :2] *= 0.2
        if config.mechanism == "map_specific_drift":
            shift = (
                0.08
                * visit
                * np.sin(nodes[:, None] + np.arange(config.n_neurons)[None, :])
            )
            r *= np.exp(shift * (states[:, None] == 0))
            maps[:, :, 0] *= np.exp(shift)
        y = coordinate_poisson(config.dt * r, config.seed, visit)
        mask = np.ones(y.shape, bool)
        mask[nt // 3 : nt // 3 + 3] = False
        position.append(p)
        design.append(basis[nodes])
        heading.append(h)
        stationary.append(s)
        speed.append(sp)
        valid.append(np.ones(nt, bool))
        counts.append(y.astype(float))
        masks.append(mask)
        locations.append(nodes)
        truth_rates.append(r)
        truth_states.append(states)
        physical_maps = rates.copy()
        if config.mechanism == "local_response" and physical_epoch:
            physical_maps[np.array([1, 2, 6, 7]), :2] *= 0.2
        if config.mechanism == "map_specific_drift":
            physical_maps[:, :, 0] *= np.exp(
                0.08
                * visit
                * np.sin(np.arange(10)[:, None] + np.arange(config.n_neurons)[None, :])
            )
        occupancy = np.bincount(states, minlength=2) / len(states)
        grid_rates.append(
            np.einsum("gnk,k->gn", physical_maps, occupancy)
            * np.exp(contrast).mean(0)[None, :]
        )
        map_rates.append(maps)
        route_ids.append(route)
        task_phases.append(np.zeros(nt, int))
    meta = dict(
        generator_version="barrier-cycle-v2-learning-controls",
        geometry_kind="registered_graph",
        geometry_epochs=epochs,
        edges=np.argwhere(np.triu(adjacency) > 0).tolist(),
        adjacency=adjacency.tolist(),
        available_adjacencies=accessibility,
        events=events,
        choices=choices,
        route_ids=[x.tolist() for x in route_ids],
        task_phases=[x.tolist() for x in task_phases],
        trial_blocks=[
            np.repeat(
                np.arange(config.trials_per_visit), config.bins_per_trial
            ).tolist()
            for _ in range(config.n_visits)
        ],
        matching_confidence=np.ones((config.n_visits, config.n_neurons)).tolist(),
        neuron_ids=[f"unit-{n}" for n in range(config.n_neurons)],
        timestamps=[
            (
                datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(days=float(d))
            ).isoformat()
            for d in days
        ],
        bin_width_seconds=config.dt,
        sham=config.sham,
        counterbalanced=config.counterbalanced,
        reverse_routes=config.reverse_routes,
        manipulation_schedule=dict(
            insertion_visit=insertion,
            removal_visit=removal,
            reintroduction_visit=reintroduction,
        ),
        field_truth_unavailable_to_fitter=True,
    )
    obs = MeasuredVisits(
        tuple(position),
        tuple(design),
        tuple(heading),
        tuple(stationary),
        tuple(speed),
        tuple(valid),
        tuple(counts),
        tuple(masks),
        tuple(locations),
        days,
        np.arange(config.n_visits, dtype=float),
        grid,
        basis,
        precision,
        meta,
    )
    truth = MechanismTruth(
        tuple(truth_rates),
        tuple(truth_states),
        tuple(np.asarray(y, int) for y in counts),
        tuple(position),
        tuple(grid_rates),
        (),
        tuple(map_rates),
        tuple(choice_probabilities),
    )
    return obs, truth
