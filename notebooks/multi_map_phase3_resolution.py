"""Physical resolution versus spectral rank, with a validated exact local alternative."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")
import numpy as np
from multi_map_mechanism_validation import save
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import eigsh

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_indexed_gamma import IndexedGammaFieldReference
from state_space_practice.recordings import VisitSubset
from state_space_practice.simulate.physical_chronic import PhysicalChronicRecording


def physical_laplacian(reader):
    rows = []
    cols = []
    weights = []
    junction_ends = {j: [] for j in range(len(reader.junctions))}
    for edge, (a, b) in enumerate(reader.edges):
        ids = np.flatnonzero(reader.node_edge == edge)
        length = reader.edge_lengths[edge] / len(ids)
        for x, y in zip(ids[:-1], ids[1:], strict=True):
            rows.extend([int(x), int(y)])
            cols.extend([int(y), int(x)])
            weights.extend([1 / length] * 2)
        junction_ends[a].append((int(ids[0]), length / 2))
        junction_ends[b].append((int(ids[-1]), length / 2))
    for ends in junction_ends.values():
        for i, (a, x) in enumerate(ends):
            for b, y in ends[i + 1 :]:
                rows.extend([a, b])
                cols.extend([b, a])
                weights.extend([1 / (x + y)] * 2)
    adjacency = coo_matrix(
        (weights, (rows, cols)), shape=(reader.n_grid, reader.n_grid)
    ).tocsr()
    return diags(np.asarray(adjacency.sum(1)).ravel()) - adjacency


class SpectralReader:
    def __init__(self, physical, vectors, eigenvalues):
        self.physical = physical
        self.n_neurons = physical.n_neurons
        self.n_basis = 1 + 3 * vectors.shape[1]
        self.n_covariates = 0
        self.lengths = physical.lengths
        self.metadata = physical.metadata | dict(
            basis_version=f"spectral-{vectors.shape[1]}-v1"
        )
        self.grid = np.zeros((3 * physical.n_grid, self.n_basis))
        self.grid[:, 0] = 1
        for direction in range(3):
            self.grid[
                direction * physical.n_grid : (direction + 1) * physical.n_grid,
                1 + direction * vectors.shape[1] : 1
                + (direction + 1) * vectors.shape[1],
            ] = vectors
        self.fingerprint = hashlib.sha256(
            physical.fingerprint.encode() + self.grid.tobytes()
        ).hexdigest()
        self.precision = np.diag(np.r_[0.5, np.tile(0.5 + eigenvalues, 3)])

    def read_indices(self, *args):
        return self.physical.read_indices(*args)

    def read_design(self, visit, start, stop):
        return self.grid[self.read_indices(visit, start, stop)]

    def read_counts(self, *args):
        return self.physical.read_counts(*args)

    def read_covariates(self, *args):
        return None

    def design_grid(self):
        return self.grid


def run(seed, out, development=False):
    rows = []
    for grid in (100,) if development else (100, 1000, 10000):
        for width in (14.0,) if development else (6.0, 14.0, 28.0):
            physical = PhysicalChronicRecording(
                n_neurons=4,
                n_basis=16,
                n_grid=grid,
                n_maps=2,
                lengths=(2000,) * 6,
                dt=0.1,
                seed=seed,
                mechanism="stationary",
                dropout=True,
                width_cm=width,
            )
            started = time.perf_counter()
            lap = physical_laplacian(physical)
            maximum = 8 if development else 32
            eigenvalues, vectors = eigsh(
                lap, k=maximum, which="SM", tol=1e-8, v0=np.ones(grid)
            )
            order = np.argsort(eigenvalues)
            eigenvalues, vectors = (
                np.maximum(eigenvalues[order], 0) * grid,
                vectors[:, order] * np.sqrt(grid),
            )
            basis_seconds = time.perf_counter() - started
            # Independent physical fields, evaluator only. No fitted-rank truth.
            centers = physical._realized_centers(0, 0, np.arange(4))
            d = physical._distances(np.arange(grid), centers)
            second = physical._distances(
                np.arange(grid), physical.second_centers[:4, 0]
            )
            truth = 0.15 + physical.peaks[:4][None] * (
                np.exp(-0.5 * (d / width) ** 2)
                + 0.4 * np.exp(-0.5 * (second / width) ** 2)
            )
            log_truth = np.log(truth)
            for rank in (4, 8) if development else (4, 8, 16, 32):
                reader = SpectralReader(physical, vectors[:, :rank], eigenvalues[:rank])
                train = VisitSubset(reader, (0, 1, 2, 3))
                query = VisitSubset(reader, (4, 5))
                z = np.concatenate([train.read_design(v, 0, 2000) for v in range(4)])
                blocks = [train.read_counts(v, 0, 2000, slice(None)) for v in range(4)]
                y = np.concatenate([b.counts for b in blocks])
                m = np.concatenate([b.mask for b in blocks])
                t = time.perf_counter()
                record = dict(
                    seed=seed,
                    grid_nodes=grid,
                    spatial_rank=rank,
                    design_basis=reader.n_basis,
                    width_cm=width,
                    basis_seconds=basis_seconds,
                    status="running",
                )
                try:
                    model = MultiMapPlaceFieldModel(
                        1, 0.1, penalty=reader.precision
                    ).fit(z, y, obs_mask=m, max_iter=20)
                    record["fit_seconds"] = time.perf_counter() - t
                    record["converged"] = bool(model.converged_)
                    record["spectral_heldout_count_nats"] = model.score_recording(
                        query, chunk_size=256, algorithm="parallel"
                    )
                    oracle = np.c_[np.ones(grid), vectors[:, :rank]]
                    reconstructed = (
                        oracle @ np.linalg.lstsq(oracle, log_truth, rcond=None)[0]
                    )
                    record["oracle_log_field_representation_rmse"] = float(
                        np.sqrt(np.mean((reconstructed - log_truth) ** 2))
                    )
                    fitted = reader.grid[:grid] @ np.asarray(model.weights_)[:, :, 0].T
                    record["fitted_forward_log_field_rmse_all_physical_space"] = float(
                        np.sqrt(
                            np.mean(
                                (fitted - log_truth - physical.directional[:4]) ** 2
                            )
                        )
                    )
                    record["disconnected_component_prior_gate"] = (
                        "spectral-rank coupling/uncertainty is not claimed calibrated; first-visit calibration retained separately"
                    )
                    local = IndexedGammaFieldReference.fit_recording(
                        train, chunk_size=256, neuron_batch_size=4
                    )
                    record["local_heldout_count_prediction"] = local.predict_recording(
                        query, cells=tuple(range(4)), chunk_size=256
                    )
                    record["local_scope"] = (
                        "exact independent local count reference, not a Gaussian spectral approximation"
                    )
                    record["status"] = "executed"
                except Exception as error:
                    record.update(
                        status="failed", error=f"{type(error).__name__}: {error}"
                    )
                rows.append(record)
                save(
                    out,
                    dict(
                        schema="phase3-physical-resolution-v3",
                        jax_enable_x64=bool(jax.config.read("jax_enable_x64")),
                        records=rows,
                        replication="independent seed; ranks/grids/widths are paired within a recording family",
                        domain="Known geometry; fitted spectral basis uses no trajectory or spike truth",
                        score="pooled forward count prediction; common-support recurrence and first-visit strata are separately reported",
                    ),
                )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=2000)
    p.add_argument("--development", action="store_true")
    a = p.parse_args()
    run(a.seed, a.out, a.development)


if __name__ == "__main__":
    main()
