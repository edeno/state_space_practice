"""Observed local heading and known stationary spatial interactions for analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class HeadingDesign:
    """Geometry-local cos/sin heading, separate stationary field, and known speed.

    Heading is the observed local travel vector in radians, not destination or a
    global inbound/outbound label on a branching arena. Unknown movement/tracking
    returns a finite zero row and False validity; known pauses remain observed.
    Speed normalization is fitted only on valid training behavior.
    """

    n_spatial_basis: int
    n_harmonics: int
    speed_mean: float
    speed_scale: float

    @classmethod
    def fit(
        cls,
        spatial_design: tuple[NDArray[Any], ...],
        speed: tuple[NDArray[Any], ...],
        valid: tuple[NDArray[np.bool_], ...],
        *,
        n_harmonics: int = 1,
    ) -> HeadingDesign:
        if (
            n_harmonics not in (0, 1, 2)
            or not spatial_design
            or len(spatial_design) != len(speed)
            or len(speed) != len(valid)
        ):
            raise ValueError(
                "Provide matching training visits and 0/1/2 heading harmonics"
            )
        b = spatial_design[0].shape[1]
        known = []
        for z, v, m in zip(spatial_design, speed, valid, strict=True):
            if (
                z.ndim != 2
                or z.shape[1] != b
                or v.shape != (len(z),)
                or m.shape != v.shape
                or m.dtype != bool
            ):
                raise ValueError("Training behavior must share time and spatial axes")
            if np.any(v[m] < 0) or not np.isfinite(v[m]).all():
                raise ValueError("Known training speed must be nonnegative and finite")
            known.append(v[m])
        values = np.concatenate(known)
        if not len(values):
            raise ValueError("No known training speed")
        scale = float(values.std())
        return cls(b, n_harmonics, float(values.mean()), scale if scale > 0 else 1.0)

    @property
    def n_basis(self) -> int:
        return self.n_spatial_basis * (2 + 2 * self.n_harmonics) + 1

    @property
    def directional_indices(self) -> NDArray[np.int64]:
        return np.arange(
            self.n_spatial_basis,
            self.n_spatial_basis * (1 + 2 * self.n_harmonics),
            dtype=np.int64,
        )

    def transform(
        self,
        spatial: NDArray[Any],
        heading: NDArray[Any],
        stationary: NDArray[np.bool_],
        speed: NDArray[Any],
        *,
        valid: NDArray[np.bool_] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        z, h, v, s = (
            np.asarray(spatial, float),
            np.asarray(heading, float),
            np.asarray(speed, float),
            np.asarray(stationary),
        )
        nt = len(z)
        mask = np.ones(nt, bool) if valid is None else np.asarray(valid)
        if (
            z.shape != (nt, self.n_spatial_basis)
            or any(x.shape != (nt,) for x in (h, v, s, mask))
            or s.dtype != bool
            or mask.dtype != bool
        ):
            raise ValueError(
                "Heading, stationary, speed and validity must match time/basis axes"
            )
        observed = (
            mask
            & np.isfinite(z).all(1)
            & np.isfinite(v)
            & (v >= 0)
            & (s | np.isfinite(h))
        )
        z = np.where(observed[:, None], z, 0)
        h = np.where(observed & ~s, h, 0)
        blocks = [z]
        for harmonic in range(1, self.n_harmonics + 1):
            blocks.extend(
                [
                    np.cos(harmonic * h)[:, None] * z * (~s)[:, None],
                    np.sin(harmonic * h)[:, None] * z * (~s)[:, None],
                ]
            )
        blocks.append(z * s[:, None])
        normalized = np.where(
            observed,
            (np.where(observed, v, self.speed_mean) - self.speed_mean)
            / self.speed_scale,
            0,
        )
        blocks.append(normalized[:, None])
        return np.asarray(np.concatenate(blocks, axis=1), float), observed

    def precision(
        self, spatial_precision: NDArray[Any], *, contrast_multiplier: float = 4.0
    ) -> NDArray[np.float64]:
        p = np.asarray(spatial_precision, float)
        if (
            p.shape != (self.n_spatial_basis, self.n_spatial_basis)
            or contrast_multiplier <= 0
            or not np.isfinite(p).all()
            or not np.allclose(p, p.T)
            or np.linalg.eigvalsh(p).min() <= 0
        ):
            raise ValueError(
                "A proper symmetric spatial prior and positive contrast multiplier required"
            )
        blocks = np.r_[1.0, np.full(1 + 2 * self.n_harmonics, contrast_multiplier)]
        result = np.zeros((self.n_basis, self.n_basis))
        result[:-1, :-1] = np.kron(np.diag(blocks), p)
        result[-1, -1] = contrast_multiplier * float(np.diag(p).mean())
        return result
