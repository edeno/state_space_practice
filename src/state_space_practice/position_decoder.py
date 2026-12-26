"""Position decoding from population spike trains via Laplace-EKF.

Decodes the animal's 2D position from simultaneous spike trains of
neurons with known place fields. The latent state is position (and
optionally velocity), and observations are Poisson spike counts with
rates determined by each neuron's spatial tuning curve.

References
----------
[1] Brown, E.N., Frank, L.M., Tang, D., Quirk, M.C. & Wilson, M.A. (1998).
    A statistical paradigm for neural spike train decoding applied to
    position prediction from ensemble firing patterns of rat hippocampal
    place cells. J Neuroscience 18(18), 7411-7425.
[2] Eden, U.T., Frank, L.M., Barbieri, R., Solo, V. & Brown, E.N. (2004).
    Dynamic Analysis of Neural Encoding by Point Process Adaptive Filtering.
    Neural Computation 16, 971-998.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from state_space_practice.exceptions import NotFittedError, StateSpaceWarning
from state_space_practice.fitted_state import FittedAttribute, is_set
from state_space_practice.kalman import rts_backward_scan_with_predictions
from state_space_practice.point_process_kalman import (
    _point_process_laplace_update,
    _safe_expected_count,
    _warn_line_search_failures,
)
from state_space_practice.utils import (
    _root_figure,
    as_2d_count_matrix,
    psd_solve,
    safe_log,
    symmetrize,
    typed_jit,
    validate_count_array,
    validate_covariance,
    validate_finite_array,
    validate_scalar,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from numpy.typing import NDArray

    from state_space_practice.place_field_model import PlaceFieldModel

logger = logging.getLogger(__name__)

# Absolute diagonal shift (cm^2 for positions) in the decoder's Laplace
# update. The Laplace-EKF core is scale-equivariant by default (only a
# relative 1e-12 * |A_ii| Cholesky shift), but the decoder works in fixed
# physical units and its KDE rate surrogate can produce very large Fisher
# information near the edge of the occupied region. A 1e-9 cm^2 absolute
# floor caps the posterior precision there. On a realistic circular track it
# moves the decoded position by less than 0.05 cm. Positions are always in
# cm, so a fixed-unit floor is appropriate here.
_DECODER_DIAGONAL_BOOST = 1e-9

# Upper bounds for AdaptiveInflationConfig. The per-step multiplier compounds
# across time bins, so an unbounded max_alpha (or a gain large enough to pin
# the multiplier at max_alpha every bin) drives runaway covariance growth --
# the exact divergence adaptive inflation exists to prevent.
_MAX_INFLATION_MAX_ALPHA = 100.0
_MAX_INFLATION_GAIN = 1.0e4

# Fraction of time bins whose inflation factor may be clipped at max_alpha
# before the filter warns (the same fraction as the line-search warning).
# Occasional clipping is the cap doing its job on a surprising bin (a spike
# far from the predicted field); the multiplier at its cap on more than one
# bin in ten means inflation is saturated, and each capped bin multiplies the
# predicted covariance by max_alpha, compounding faster than the spike
# updates shrink it.
_INFLATION_CAP_WARN_FRAC = 0.1


@dataclass
class AdaptiveInflationConfig:
    """Configuration for innovation-based covariance inflation.

    When the Poisson score at the predicted state is larger than the
    local Fisher information predicts, the predicted covariance is
    inflated so the filter does not collapse onto a wrong trajectory.

    Parameters
    ----------
    enabled : bool
        Whether to apply adaptive inflation.
    gain : float
        Scaling factor *c* in alpha = clip(1 + c*(s - 1), 1, max_alpha).
        Larger values inflate more aggressively per unit excess score.
    max_alpha : float
        Maximum multiplicative inflation factor. The filter warns when the
        factor is clipped at ``max_alpha`` in more than 10% of the time bins
        (a saturated multiplier compounds the covariance bin after bin).
    epsilon : float
        Regularisation added to Fisher diagonal for inversion stability.
    min_fisher_trace : float
        Minimum Fisher trace below which inflation is skipped (no
        spikes → no information → nothing to be inconsistent with).
    """

    enabled: bool = True
    gain: float = 0.1
    max_alpha: float = 3.0
    epsilon: float = 1e-6
    min_fisher_trace: float = 1e-8

    def __post_init__(self) -> None:
        if self.gain < 0:
            raise ValueError(f"gain must be >= 0, got {self.gain}")
        if self.gain > _MAX_INFLATION_GAIN:
            raise ValueError(
                f"gain must be <= {_MAX_INFLATION_GAIN}, got {self.gain}. Very "
                f"large gains drive the per-step inflation factor to its "
                f"max_alpha ceiling on every bin, which compounds into runaway "
                f"covariance growth."
            )
        if self.max_alpha < 1.0:
            raise ValueError(f"max_alpha must be >= 1.0, got {self.max_alpha}")
        if self.max_alpha > _MAX_INFLATION_MAX_ALPHA:
            raise ValueError(
                f"max_alpha must be <= {_MAX_INFLATION_MAX_ALPHA}, got "
                f"{self.max_alpha}. A per-step multiplier this large multiplies "
                f"the predicted covariance without bound across time bins; the "
                f"filter will diverge. The default is {3.0}."
            )
        if self.epsilon <= 0:
            raise ValueError(f"epsilon must be > 0, got {self.epsilon}")
        if self.min_fisher_trace < 0:
            raise ValueError(
                f"min_fisher_trace must be >= 0, got {self.min_fisher_trace}"
            )


def build_position_dynamics(
    dt: float,
    q_pos: float = 100.0,
    q_vel: float = 10.0,
    include_velocity: bool = True,
) -> tuple[Array, Array]:
    """Build transition matrix and process noise for position dynamics.

    Parameters
    ----------
    dt : float
        Time bin width in seconds.
    q_pos : float
        Position process noise (cm^2/s). Per-step position variance is
        ``q_pos * dt``. Set this at least as large as the square of the
        animal's typical per-step motion (e.g. ``speed_cm_per_s**2 * dt``)
        so the prior can accommodate the real trajectory rather than
        collapsing onto the rate-map center. Default 100 corresponds to
        per-step std of ``sqrt(100 * dt)`` cm.
    q_vel : float
        Velocity process noise (cm^2/s^3). Only used if include_velocity=True.
    include_velocity : bool, default=True
        If True, state is [x, y, vx, vy] with constant-velocity dynamics.
        If False, state is [x, y] with random walk dynamics.

    Returns
    -------
    A : Array, shape (n_state, n_state)
        Transition matrix.
    Q : Array, shape (n_state, n_state)
        Process noise covariance.
    """
    dt = validate_scalar(dt, "dt", positive=True)
    q_pos = validate_scalar(q_pos, "q_pos", nonnegative=True)
    q_vel = validate_scalar(q_vel, "q_vel", nonnegative=True)

    if include_velocity:
        A = jnp.array(
            [
                [1, 0, dt, 0],
                [0, 1, 0, dt],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ]
        )
        Q = jnp.diag(
            jnp.array(
                [
                    q_pos * dt,
                    q_pos * dt,
                    q_vel * dt,
                    q_vel * dt,
                ]
            )
        )
    else:
        A = jnp.eye(2)
        Q = jnp.eye(2) * q_pos * dt

    return A, Q


class PlaceFieldRateMaps:
    """Pre-computed place field rate maps for position decoding.

    Stores firing rate maps on a regular grid and provides fast
    interpolated evaluation at arbitrary positions. Computes Jacobians
    via finite differences for the Laplace-EKF.

    Parameters
    ----------
    rate_maps : np.ndarray, shape (n_neurons, n_grid_y, n_grid_x)
        Firing rate (Hz) for each neuron on the spatial grid.
    x_edges : np.ndarray, shape (n_grid_x,)
        X coordinates of the grid.
    y_edges : np.ndarray, shape (n_grid_y,)
        Y coordinates of the grid.
    occupancy_mask : np.ndarray or None
        Boolean mask of on-track bins, used to build the track penalty.
    spike_histograms : np.ndarray or None
        Optional raw (n_neurons, n_grid_y, n_grid_x) spike counts per
        bin; required to enable the analytical KDE evaluation path.
    occ_histogram : np.ndarray or None
        Optional raw (n_grid_y, n_grid_x) occupancy per bin in seconds;
        required to enable the analytical KDE evaluation path.
    kde_sigma : float or None
        KDE bandwidth in cm. Required to enable the KDE path.
    baseline_rates : np.ndarray or None
        Optional (n_neurons,) session-wide mean firing rate per neuron
        (Hz), used as the Bayesian shrinkage prior in the KDE path.
    occupancy_tau : float, default=0.0
        **Absolute** shrinkage weight in seconds for the KDE Bayesian
        prior. This is the already-scaled value used directly inside
        ``_kde_log_rate``; it is **not** the dimensionless prior weight
        that :meth:`from_spike_position_data` exposes. Users
        constructing this class directly should set this to an
        absolute number of seconds (or leave it at 0 to disable
        shrinkage); users who go through ``from_spike_position_data``
        should use that method's ``occupancy_tau`` argument instead,
        which is dimensionless and auto-scaled by the median per-bin
        occupancy of the training data.
    """

    def __init__(
        self,
        rate_maps: ArrayLike,
        x_edges: ArrayLike,
        y_edges: ArrayLike,
        occupancy_mask: np.ndarray | None = None,
        spike_histograms: np.ndarray | None = None,
        occ_histogram: np.ndarray | None = None,
        kde_sigma: float | None = None,
        baseline_rates: np.ndarray | None = None,
        occupancy_tau: float = 0.0,
    ):
        self.rate_maps = np.asarray(rate_maps)
        self.x_edges = np.asarray(x_edges)
        self.y_edges = np.asarray(y_edges)
        self.occupancy_mask = occupancy_mask
        # Set by ``from_spike_position_data`` when position data is
        # available; read by decoder entry points when ``q_pos=None``.
        self.suggested_q_pos: float | None = None

        if self.x_edges.ndim != 1 or self.y_edges.ndim != 1:
            raise ValueError(
                f"x_edges and y_edges must be 1D arrays, got shapes "
                f"{self.x_edges.shape} and {self.y_edges.shape}"
            )
        if len(self.x_edges) < 2 or len(self.y_edges) < 2:
            raise ValueError("x_edges and y_edges must have at least 2 points")
        if self.rate_maps.ndim != 3:
            raise ValueError(
                f"rate_maps must be 3D (n_neurons, n_grid_y, n_grid_x), "
                f"got shape {self.rate_maps.shape}"
            )
        if self.rate_maps.shape[0] < 1:
            raise ValueError("rate_maps must contain at least one neuron")
        if not np.all(np.isfinite(self.rate_maps)):
            raise ValueError("rate_maps must contain only finite values")
        if np.any(self.rate_maps < 0.0):
            raise ValueError("rate_maps must be non-negative firing rates")
        if not np.all(np.isfinite(self.x_edges)) or not np.all(
            np.isfinite(self.y_edges)
        ):
            raise ValueError("x_edges and y_edges must contain only finite values")
        n_grid_y, n_grid_x = self.rate_maps.shape[1], self.rate_maps.shape[2]
        if n_grid_y != len(self.y_edges) or n_grid_x != len(self.x_edges):
            raise ValueError(
                f"rate_maps spatial dims ({n_grid_y}, {n_grid_x}) must match "
                f"y_edges ({len(self.y_edges)}) and x_edges ({len(self.x_edges)})"
            )
        if self.occupancy_mask is not None:
            occupancy_mask = np.asarray(self.occupancy_mask)
            if occupancy_mask.shape != (n_grid_y, n_grid_x):
                raise ValueError(
                    f"occupancy_mask shape must match rate_maps spatial dims "
                    f"({n_grid_y}, {n_grid_x}), got {occupancy_mask.shape}"
                )
            if occupancy_mask.dtype != np.bool_:
                raise ValueError("occupancy_mask must be boolean")
            if not occupancy_mask.any():
                raise ValueError("occupancy_mask must mark at least one visited bin")
            self.occupancy_mask = occupancy_mask

        self.n_neurons = self.rate_maps.shape[0]

        # Validate uniform grid spacing (bilinear interpolation assumes this)
        x_diffs = np.diff(self.x_edges)
        y_diffs = np.diff(self.y_edges)
        if np.any(x_diffs <= 0.0) or np.any(y_diffs <= 0.0):
            raise ValueError("x_edges and y_edges must be strictly increasing")
        if not (np.allclose(x_diffs, x_diffs[0]) and np.allclose(y_diffs, y_diffs[0])):
            raise ValueError(
                "x_edges and y_edges must be uniformly spaced for "
                "bilinear interpolation"
            )

        # Grid spacing
        self._dx = float(x_diffs[0])
        self._dy = float(y_diffs[0])

        # JAX arrays for JIT-compatible interpolation. Log rate maps clamp
        # rates below 1e-10 to avoid log(0).
        self._jax_log_rate_maps = jnp.array(np.log(np.maximum(self.rate_maps, 1e-10)))
        self._jax_x_edges = jnp.array(self.x_edges)
        self._jax_y_edges = jnp.array(self.y_edges)

        # KDE sufficient statistics for analytical rate evaluation.
        # When available, rates and gradients are computed from kernel
        # sums over the gridded histograms rather than interpolating
        # the pre-smoothed rate map.  This preserves the full spatial
        # gradient information of the Gaussian kernel.
        occupancy_tau = float(occupancy_tau)
        if (
            spike_histograms is not None
            and occ_histogram is not None
            and kde_sigma is not None
        ):
            # spike_histograms: (n_neurons, n_grid_y, n_grid_x) — raw spike counts per bin
            # occ_histogram: (n_grid_y, n_grid_x) — occupancy time per bin
            # Grid center coordinates as 2D meshgrid
            xx, yy = np.meshgrid(self.x_edges, self.y_edges)  # (ny, nx)
            # Baseline rates for the kernel-weighted Bayesian shrinkage
            # (see _kde_log_rate). If not supplied, default to zero
            # baseline with zero tau, which recovers the unshrunk
            # Nadaraya-Watson estimator.
            if baseline_rates is None:
                baseline_rates = np.zeros(self.n_neurons, dtype=np.float64)
            # Positional arguments of _kde_log_rate after ``position``.
            self._kde_args: tuple[Array, Array, Array, Array, Array, Array] = (
                jnp.stack([xx.ravel(), yy.ravel()], axis=1),  # (ny*nx, 2)
                jnp.array(
                    spike_histograms.reshape(self.n_neurons, -1)
                ),  # (n_neurons, ny*nx)
                jnp.array(occ_histogram.ravel()),  # (ny*nx,)
                jnp.array(kde_sigma**2),
                jnp.asarray(baseline_rates, dtype=jnp.float64),
                jnp.asarray(occupancy_tau, dtype=jnp.float64),
            )
            self._use_analytical = True
        else:
            self._use_analytical = False

    @classmethod
    def from_place_field_model(
        cls,
        model: PlaceFieldModel,
        n_grid: int = 50,
        time_slice: slice | None = None,
    ) -> PlaceFieldRateMaps:
        """Construct rate maps from a fitted PlaceFieldModel.

        Parameters
        ----------
        model : PlaceFieldModel
            Fitted encoding model.
        n_grid : int
            Grid resolution per dimension.
        time_slice : slice or None
            Time window to average over. None = full session.

        Returns
        -------
        PlaceFieldRateMaps
        """
        grid, x_edges, y_edges = model.make_grid(n_grid)
        rate_maps = np.zeros((model.n_neurons, n_grid, n_grid))
        for neuron_idx in range(model.n_neurons):
            rate, _ = model.predict_rate_map(
                grid, time_slice=time_slice, neuron_idx=neuron_idx
            )
            rate_maps[neuron_idx] = rate.reshape(n_grid, n_grid)
        return cls(rate_maps=rate_maps, x_edges=x_edges, y_edges=y_edges)

    @classmethod
    def from_spike_position_data(
        cls,
        position: np.ndarray,
        spike_counts: np.ndarray,
        dt: float,
        n_grid: int = 50,
        sigma: float = 5.0,
        occupancy_tau: float = 0.0,
        occupancy_mask: np.ndarray | None = None,
    ) -> PlaceFieldRateMaps:
        """Estimate rate maps from position and spike data using KDE.

        Uses occupancy-dependent shrinkage: at well-sampled locations
        the local KDE rate dominates; at poorly-sampled locations the
        estimate shrinks toward each neuron's session-wide mean rate.
        This prevents overconfident near-zero rates at low-occupancy
        positions, which would otherwise cause the Laplace-EKF Newton
        step to explode when a spike is observed.

        Parameters
        ----------
        position : np.ndarray, shape (n_time, 2)
            Animal position in cm at each time bin.
        spike_counts : np.ndarray, shape (n_time,) or (n_time, n_neurons)
            Spike counts per time bin (and per neuron).
        dt : float
            Time bin width in seconds.
        n_grid : int
            Number of spatial bins per dimension.
        sigma : float
            Gaussian smoothing kernel width in cm.
        occupancy_tau : float
            Dimensionless Bayesian prior weight for the per-neuron
            baseline rate. Scaled internally by the median nonzero
            per-bin occupancy, so the same value works across session
            lengths and grid resolutions. Default 0.0 disables
            shrinkage entirely, returning raw Nadaraya-Watson rate
            estimates; set ``tau=1`` to give the prior roughly the
            same weight as a typical well-sampled bin, and ``tau>>1``
            to make the prior dominate at low-occupancy locations.
        occupancy_mask : np.ndarray or None, shape (n_grid, n_grid)
            Boolean mask of on-track bins, used by the track penalty
            in the decoder.  If None (default), auto-constructed as
            ``histogram2d(position) > 0`` — any bin the animal
            actually visited.  Supply an explicit mask (e.g.,
            rasterized from a ``track_graph``) for complex arena
            geometry where the visited-bins mask under-covers valid
            but unvisited-in-this-session locations.  The mask uses
            the same ``(n_grid_y, n_grid_x)`` convention as the
            returned rate maps.

        Returns
        -------
        PlaceFieldRateMaps
        """
        from scipy.ndimage import gaussian_filter

        position = np.asarray(position)
        if position.ndim != 2 or position.shape[1] != 2:
            raise ValueError(
                f"position must be a 2D array with shape (n_time, 2), "
                f"got shape {position.shape}"
            )
        if not np.all(np.isfinite(position)):
            raise ValueError("position must contain only finite values")
        spike_counts = np.asarray(spike_counts)
        if spike_counts.ndim == 1:
            spike_counts = spike_counts[:, None]
        if spike_counts.ndim != 2:
            raise ValueError(
                "spike_counts must be 1D (n_time,) or 2D "
                f"(n_time, n_neurons), got shape {spike_counts.shape}"
            )
        validate_count_array(spike_counts, "spike_counts", allow_empty=False)
        validate_scalar(dt, "dt", positive=True)

        if position.shape[0] != spike_counts.shape[0]:
            raise ValueError(
                f"position and spike_counts must have the same number of "
                f"time bins, got {position.shape[0]} and {spike_counts.shape[0]}"
            )

        n_neurons = spike_counts.shape[1]

        # Guard against degenerate position ranges (e.g., stationary animal)
        x_min, x_max = position[:, 0].min(), position[:, 0].max()
        y_min, y_max = position[:, 1].min(), position[:, 1].max()
        if x_max - x_min < 1e-6:
            x_min, x_max = x_min - sigma, x_min + sigma
        if y_max - y_min < 1e-6:
            y_min, y_max = y_min - sigma, y_min + sigma

        # Extend the range by half a bin so that bin centers span the
        # full observed position range.  Without this, the interpolation
        # grid covers only [x_min + dx/2, x_max - dx/2], leaving a
        # half-bin gap on each side where observed positions are off
        # the grid.
        dx = (x_max - x_min) / n_grid
        dy = (y_max - y_min) / n_grid
        x_bin_edges = np.linspace(x_min - dx / 2, x_max + dx / 2, n_grid + 1)
        y_bin_edges = np.linspace(y_min - dy / 2, y_max + dy / 2, n_grid + 1)

        # Compute occupancy
        occ, _, _ = np.histogram2d(
            position[:, 0],
            position[:, 1],
            bins=[x_bin_edges, y_bin_edges],
        )
        occ_time = occ * dt
        # Smooth occupancy (zero-pad at array boundaries to avoid
        # reflecting occupied-region data into the padding bins). The maps
        # are (n_grid_y, n_grid_x) after the transpose, and the bin widths
        # differ per axis on a non-square arena, so the kernel width in bins
        # is per axis: an isotropic ``sigma`` cm kernel, matching the
        # analytical KDE path (_kde_log_rate).
        sigma_bins = (
            sigma / (y_bin_edges[1] - y_bin_edges[0]),
            sigma / (x_bin_edges[1] - x_bin_edges[0]),
        )
        occ_smooth = gaussian_filter(occ_time.T, sigma_bins, mode="constant", cval=0)

        # Session-wide mean firing rate per neuron (baseline for shrinkage)
        total_time = position.shape[0] * dt
        baseline_rates = spike_counts.sum(axis=0) / total_time  # (n_neurons,)

        # Auto-scale the shrinkage strength to the data. ``occupancy_tau``
        # is interpreted as a dimensionless Bayesian prior weight relative
        # to the typical per-bin occupancy rather than an absolute time in
        # seconds. This way the same tau works across session lengths and
        # grid resolutions: tau=0 means no shrinkage, tau=1 means the
        # prior carries roughly as much weight as a typical well-sampled
        # bin, and tau≫1 makes the prior dominate.
        nonzero_occ = occ_smooth[occ_smooth > 0]
        typical_occ = float(np.median(nonzero_occ)) if len(nonzero_occ) > 0 else 1.0
        effective_tau = occupancy_tau * typical_occ

        # Occupancy-dependent shrinkage weight: local estimate is trusted
        # in proportion to local occupancy, reverting to baseline where
        # data is sparse.
        #   rate_shrunk = w * rate_local + (1 - w) * baseline
        #              = (spike_smooth + eff_tau * baseline)
        #              / (occ_smooth + eff_tau)
        #
        # The raw per-bin spike histograms are also kept as KDE sufficient
        # statistics so the analytical rate evaluation can compute exact
        # kernel-sum rates and gradients at arbitrary positions.
        rate_maps = np.zeros((n_neurons, n_grid, n_grid))
        spike_histograms = np.zeros((n_neurons, n_grid, n_grid))
        for n in range(n_neurons):
            spike_map, _, _ = np.histogram2d(
                position[:, 0],
                position[:, 1],
                bins=[x_bin_edges, y_bin_edges],
                weights=spike_counts[:, n],
            )
            spike_histograms[n] = spike_map.T
            spike_smooth = gaussian_filter(
                spike_map.T, sigma_bins, mode="constant", cval=0
            )
            numerator = spike_smooth + effective_tau * baseline_rates[n]
            denominator = occ_smooth + effective_tau
            # With tau=0, bins beyond the Gaussian filter's truncated support
            # have zero smoothed occupancy and a 0/0 raw rate. These are
            # unvisited positions with no data, so fall back to the neuron's
            # session-wide baseline rate (the tau->inf prior) rather than 0.
            # Storing 0 would make the decoder read a confident "neuron is
            # silent here" (log-rate ~ -23 after the downstream floor) at
            # positions that carry no evidence at all.
            rate_maps[n] = np.divide(
                numerator,
                denominator,
                out=np.full_like(numerator, baseline_rates[n], dtype=np.float64),
                where=denominator > 0.0,
            )

        # Bin centers now span [x_min, x_max] (the full data range)
        x_centers = 0.5 * (x_bin_edges[:-1] + x_bin_edges[1:])
        y_centers = 0.5 * (y_bin_edges[:-1] + y_bin_edges[1:])

        # Store occupancy mask: any bin with ≥1 position sample is
        # on-track.  We use the *raw* histogram rather than the
        # smoothed occupancy: smoothing is for rate estimation, not
        # for topology.  On multi-arm tracks, the Gaussian smoothing
        # halo bridges gaps between arms, flagging the diagonal
        # "between arms" region as on-track even though the animal
        # was never there, which nullifies the penalty's restoring
        # force.  Using the raw histogram keeps on-track = visited.
        # Callers who want a geometry-derived mask (e.g. rasterized
        # from a ``track_graph``) can override via the
        # ``occupancy_mask`` argument below or by passing a custom
        # mask to ``PlaceFieldRateMaps`` directly.
        if occupancy_mask is None:
            # ``occ`` has shape (n_x, n_y) from ``np.histogram2d``; the
            # rest of the class uses (n_y, n_x) convention (matches
            # ``rate_maps``), so transpose.
            occupancy_mask = occ.T > 0

        # Estimate q_pos (cm^2/s) from observed position increments.
        # ``var(Δpos)`` equals ``2 * q_pos * dt`` for an independent-step
        # random walk (it's the variance of a difference of independent
        # increments), so ``var(Δpos)/dt ≈ 2 * q_pos_true``.  We keep
        # the upward bias deliberately as a conservative default: an
        # over-estimated process noise lets the prior accommodate real
        # motion, whereas under-estimating it collapses the filter onto
        # the rate-map center.  Callers who want an unbiased estimate
        # should pass an explicit ``q_pos`` to the decoder.
        pos_diffs = np.diff(position, axis=0)
        if len(pos_diffs) > 0:
            suggested_q_pos = float(np.max(np.var(pos_diffs, axis=0)) / dt)
        else:
            suggested_q_pos = 100.0

        instance = cls(
            rate_maps=rate_maps,
            x_edges=x_centers,
            y_edges=y_centers,
            occupancy_mask=occupancy_mask,
            spike_histograms=spike_histograms,
            occ_histogram=occ_time.T,
            kde_sigma=sigma,
            baseline_rates=baseline_rates,
            occupancy_tau=float(effective_tau),
        )
        instance.suggested_q_pos = suggested_q_pos
        return instance

    def log_rate(self, position: ArrayLike) -> Array:
        """Evaluate log firing rate for all neurons at a position.

        Uses the analytical KDE kernel-sum evaluation when sufficient
        statistics are available (from :meth:`from_spike_position_data`),
        and falls back to bilinear interpolation over the pre-computed
        log rate maps when the class was constructed from a ready-made
        ``rate_maps`` array (e.g. from an analytic model). Off the grid, the
        interpolated log-rate continues along the gradient at the nearest edge
        point, up to the neuron's maximum on the grid.

        Parameters
        ----------
        position : ArrayLike, shape (2,) or (4,)
            Position [x, y] or state [x, y, vx, vy].

        Returns
        -------
        log_rate : Array, shape (n_neurons,)
        """
        position = jnp.asarray(position)
        if self._use_analytical:
            return _kde_log_rate(position, *self._kde_args)
        return _bilinear_log_rate(
            position,
            self._jax_log_rate_maps,
            self._jax_x_edges,
            self._jax_y_edges,
            self._dx,
            self._dy,
            self._jax_log_rate_maps.max(axis=(1, 2)),
        )

    def log_rate_jacobian(self, position: ArrayLike) -> Array:
        """Jacobian of log firing rate w.r.t. position via jax.jacfwd.

        Uses the analytical KDE path when sufficient statistics are
        available and bilinear interpolation otherwise, extended off the grid
        as in :meth:`log_rate`.

        Parameters
        ----------
        position : ArrayLike, shape (2,) or (4,)

        Returns
        -------
        jacobian : Array, shape (n_neurons, 2)
            d(log_rate_n) / d(x, y) for each neuron.
        """
        position = jnp.asarray(position)
        if self._use_analytical:
            return _kde_log_rate_jacobian(position, *self._kde_args)
        return _bilinear_log_rate_jacobian(
            position,
            self._jax_log_rate_maps,
            self._jax_x_edges,
            self._jax_y_edges,
            self._dx,
            self._dy,
            self._jax_log_rate_maps.max(axis=(1, 2)),
        )


def _kde_log_rate(
    position: Array,
    encoding_positions: Array,
    encoding_spikes: Array,
    occ_weights: Array,
    sigma2: Array,
    baseline_rates: Array,
    occupancy_tau: Array,
) -> Array:
    """Evaluate log firing rate via KDE kernel sums with Bayesian shrinkage.

    Computes the rate for each neuron by summing Gaussian kernels
    centered at grid positions, weighted by per-bin spike counts and
    occupancy times, then blending toward the neuron's session-wide
    baseline firing rate:

        rate_n(x) = (Σ_g spike_{n,g} K(x−pos_g) + τ·baseline_n)
                  / (Σ_g occ_g K(x−pos_g) + τ)

    This is the natural kernel-weighted generalization of the
    occupancy-shrunk rate-map estimator used by the Gaussian-smoothed
    rate-map path in :func:`PlaceFieldRateMaps.from_spike_position_data`.
    When ``occupancy_tau=0`` it reduces to the raw Nadaraya-Watson
    estimator.

    Parameters
    ----------
    position : Array, shape (2,) or (4,)
    encoding_positions : Array, shape (n_bins, 2)
        Grid centre positions (cm).
    encoding_spikes : Array, shape (n_neurons, n_bins)
        Raw spike counts per grid bin per neuron (dimensionless counts).
    occ_weights : Array, shape (n_bins,)
        Occupancy per grid bin in **seconds per bin**.
    sigma2 : Array, scalar
        Squared KDE bandwidth (sigma^2, cm^2).
    baseline_rates : Array, shape (n_neurons,)
        Session-wide mean firing rate per neuron (Hz). Used as the
        Bayesian prior mean for the shrinkage.
    occupancy_tau : Array, scalar
        Shrinkage timescale (seconds). Larger values pull the estimate
        toward the baseline more aggressively at low-occupancy query
        positions. A value of 0 disables shrinkage and recovers the
        plain Nadaraya-Watson estimator.

    Returns
    -------
    log_rate : Array, shape (n_neurons,)
    """
    xy = position[:2]
    diff = encoding_positions - xy[None, :]  # (n_bins, 2)
    dist_sq = jnp.sum(diff**2, axis=1)  # (n_bins,)

    # Normalize the kernel so weights sum to 1. This makes the
    # kernel-weighted occupancy sum comparable in units (seconds) to
    # ``occupancy_tau``, matching the scale-wise behavior of the
    # Gaussian-smoothed rate-map construction in from_spike_position_data
    # (which uses ``scipy.ndimage.gaussian_filter``, itself a normalized
    # weighted average). Normalizing in log space (softmax) keeps the
    # weights -- and their gradient -- exact far from every bin, where each
    # unnormalized ``exp(-0.5 d^2 / sigma^2)`` underflows to 0.
    kernel = jax.nn.softmax(-0.5 * dist_sq / sigma2)  # (n_bins,)

    occ_kernel = jnp.sum(occ_weights * kernel)  # "seconds" (weighted-avg occ per bin)
    spike_kernels = (
        encoding_spikes @ kernel
    )  # (n_neurons,), weighted-avg counts per bin

    # Bayesian shrinkage toward the per-neuron baseline rate.
    # When the kernel-weighted occupancy is large (>> tau), the
    # estimate approaches the raw kernel regression; when it is
    # small (<< tau), it reverts to the neuron's session baseline.
    numerator = spike_kernels + occupancy_tau * baseline_rates
    denominator = occ_kernel + occupancy_tau + 1e-30
    rates = numerator / denominator
    return safe_log(rates)


def _kde_log_rate_jacobian(
    position: Array,
    encoding_positions: Array,
    encoding_spikes: Array,
    occ_weights: Array,
    sigma2: Array,
    baseline_rates: Array,
    occupancy_tau: Array,
) -> Array:
    """Jacobian of KDE log-rate via jax.jacfwd."""
    pos_xy = position[:2]

    def _log_rate_xy(xy: Array) -> Array:
        return _kde_log_rate(
            xy,
            encoding_positions,
            encoding_spikes,
            occ_weights,
            sigma2,
            baseline_rates,
            occupancy_tau,
        )

    return cast(Array, jax.jacfwd(_log_rate_xy)(pos_xy))


def _bilinear_log_rate(
    position: Array,
    log_rate_maps: Array,
    x_edges: Array,
    y_edges: Array,
    dx: float,
    dy: float,
    peak: Array,
) -> Array:
    """JIT-compatible bilinear interpolation of log-rate maps.

    Off the grid, the log-rate continues from the nearest edge point along the
    gradient there, up to the neuron's maximum on the grid.

    Parameters
    ----------
    position : Array, shape (2,) or (4,)
    log_rate_maps : Array, shape (n_neurons, n_grid_y, n_grid_x)
    x_edges : Array, shape (n_grid_x,)
    y_edges : Array, shape (n_grid_y,)
    dx, dy : float
        Grid spacing.
    peak : Array, shape (n_neurons,)
        Maximum of each map.

    Returns
    -------
    log_rate : Array, shape (n_neurons,)
    """
    x, y = position[0], position[1]

    # Normalized grid coordinates
    xi = (x - x_edges[0]) / dx
    yi = (y - y_edges[0]) / dy

    # Cell containing the position: the nearest border cell when off the grid.
    x0 = jnp.clip(jnp.floor(xi), 0, x_edges.shape[0] - 2).astype(jnp.int32)
    y0 = jnp.clip(jnp.floor(yi), 0, y_edges.shape[0] - 2).astype(jnp.int32)
    x1 = x0 + 1
    y1 = y0 + 1

    # Position within the cell, clipped to it when off the grid.
    fx, fy = xi - x0, yi - y0
    cx, cy = jnp.clip(fx, 0.0, 1.0), jnp.clip(fy, 0.0, 1.0)

    # Vectorized over neurons (axis 0)
    v00 = log_rate_maps[:, y0, x0]
    v01 = log_rate_maps[:, y0, x1]
    v10 = log_rate_maps[:, y1, x0]
    v11 = log_rate_maps[:, y1, x1]
    on_grid = (
        v00 * (1 - cx) * (1 - cy)
        + v01 * cx * (1 - cy)
        + v10 * (1 - cx) * cy
        + v11 * cx * cy
    )

    # A constant log-rate off the grid would have no gradient, and spikes could
    # never move an estimate that crossed an edge back. Without the limit, a
    # steep border cell would reach enormous rates within a few cm.
    slope_x = (v01 - v00) * (1 - cy) + (v11 - v10) * cy
    slope_y = (v10 - v00) * (1 - cx) + (v11 - v01) * cx
    extended = on_grid + slope_x * (fx - cx) + slope_y * (fy - cy)
    off_grid = (fx != cx) | (fy != cy)
    return jnp.where(off_grid, jnp.minimum(extended, peak), extended)


def _bilinear_log_rate_jacobian(
    position: Array,
    log_rate_maps: Array,
    x_edges: Array,
    y_edges: Array,
    dx: float,
    dy: float,
    peak: Array,
) -> Array:
    """JIT-compatible Jacobian of log-rate via jax.jacfwd.

    Uses automatic differentiation through the bilinear interpolation
    for exact gradients.
    """
    pos_xy = position[:2]

    def _log_rate_xy(xy: Array) -> Array:
        return _bilinear_log_rate(xy, log_rate_maps, x_edges, y_edges, dx, dy, peak)

    # jacfwd gives shape (n_neurons, 2) — Jacobian of vector output w.r.t. 2D input
    return cast(Array, jax.jacfwd(_log_rate_xy)(pos_xy))


class DecoderResult:
    """Result of position decoding.

    Attributes
    ----------
    position_mean : Array, shape (n_time, n_state)
        Decoded position (and velocity) at each time step.
        Columns: [x, y, vx, vy] if include_velocity=True, else [x, y].
        Use the ``position_xy`` property for just the (x, y) coordinates.
    position_cov : Array, shape (n_time, n_state, n_state)
        Posterior covariance at each time step.
    marginal_log_likelihood : float
        Laplace approximation to the marginal log-evidence
        sum_t log p(y_t | y_{1:t-1}), where y_t are the spike counts.
        Includes the prior term and Laplace normalization correction.
        This is a sum over time bins, so longer recordings yield larger
        values. Normalize by n_time for cross-session comparison.
    """

    def __init__(
        self,
        position_mean: ArrayLike,
        position_cov: ArrayLike,
        marginal_log_likelihood: float,
    ):
        self.position_mean = jnp.asarray(position_mean)
        self.position_cov = jnp.asarray(position_cov)
        self.marginal_log_likelihood = marginal_log_likelihood

    @property
    def position_xy(self) -> Array:
        """Decoded (x, y) position, shape (n_time, 2)."""
        return self.position_mean[:, :2]

    @property
    def position_cov_xy(self) -> Array:
        """Position (x, y) covariance block, shape (n_time, 2, 2)."""
        return self.position_cov[:, :2, :2]

    def __repr__(self) -> str:
        n_time = self.position_mean.shape[0]
        return (
            f"DecoderResult(n_time={n_time}, "
            f"marginal_ll={self.marginal_log_likelihood:.2f})"
        )


def _build_track_penalty(
    occupancy_mask: np.ndarray,
    dx: float,
    dy: float,
    sigma_track: float = 5.0,
) -> Array:
    """Build a distance-to-track penalty field on the rate map grid.

    Positions off the track receive a quadratic penalty that grows
    with distance from the nearest occupied bin.  This provides a
    restoring gradient pushing the decoded position back toward valid
    track locations.

    Parameters
    ----------
    occupancy_mask : np.ndarray, shape (n_grid_y, n_grid_x)
        Boolean mask of bins the animal actually visited (True = on-track).
        Should be derived from raw or smoothed occupancy, **not** from
        the shrunk rate maps (which have positive rate everywhere).
    dx, dy : float
        Grid spacing in cm.
    sigma_track : float
        Width (cm) of the soft boundary.  Positions within
        ``sigma_track`` of the track edge receive modest penalty;
        positions farther away are penalized more steeply.

    Returns
    -------
    penalty_map : Array, shape (n_grid_y, n_grid_x)
        Quadratic penalty ``0.5 * (dist / sigma_track)^2`` at each
        grid point.  Zero on-track, increasing off-track.
    """
    from scipy.ndimage import distance_transform_edt

    dist_cm = distance_transform_edt(~occupancy_mask, sampling=(dy, dx))

    penalty = 0.5 * (dist_cm / sigma_track) ** 2
    return jnp.array(penalty)


def _validate_track_penalty(track_penalty: Array, shape: tuple[int, int]) -> None:
    """Raise if a user-supplied penalty map cannot be ``0.5 * r**2`` on the grid."""
    if track_penalty.shape != shape:
        raise ValueError(
            f"track_penalty must have shape (n_grid_y, n_grid_x) = {shape}, "
            f"got {track_penalty.shape}."
        )
    if not bool(jnp.all(jnp.isfinite(track_penalty))):
        raise ValueError("track_penalty must be finite.")
    if bool(jnp.any(track_penalty < 0)):
        raise ValueError(
            "track_penalty must be non-negative, got a minimum of "
            f"{float(jnp.min(track_penalty)):.3g}."
        )


@partial(
    typed_jit,
    static_argnames=(
        "n_neurons",
        "n_state",
        "include_velocity",
        "max_newton_iter",
        "use_kde",
        "inflate",
    ),
)
def _run_filter_scan(
    spikes_arr: Array,
    init_carry: tuple[Array, Array, Array],
    A: Array,
    Q: Array,
    jax_log_rate_maps: Array,
    jax_x_edges: Array,
    jax_y_edges: Array,
    track_penalty: Array,
    kde_args: tuple[Array, Array, Array, Array, Array, Array],
    infl_args: tuple[Array, Array, Array, Array],
    *,
    dt: float,
    sigma_track: float,
    grid_dx: float,
    grid_dy: float,
    n_neurons: int,
    n_state: int,
    include_velocity: bool,
    max_newton_iter: int,
    use_kde: bool,
    inflate: bool,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """JIT-compiled core: build closures, run forward filter scan.

    The float hyperparameters (``dt``, ``sigma_track``, ``grid_dx``,
    ``grid_dy``) are ordinary traced scalars, so sweeping them (e.g. a
    ``sigma_track`` or ``dt`` grid search) reuses one compilation; only the
    shapes and the static structural flags trigger a retrace.

    Logs a warning (from inside the jitted scan) when more than 10% of the
    time bins exhaust the Fisher-scoring line search.

    Returns
    -------
    filtered_mean : Array, shape (n_time, n_state)
    filtered_cov : Array, shape (n_time, n_state, n_state)
    marginal_ll : Array
        Scalar marginal log-likelihood.
    predicted_mean : Array, shape (n_time, n_state)
        One-step dynamics predictions ``A m_{t-1|t-1}``.
    predicted_cov : Array, shape (n_time, n_state, n_state)
        One-step dynamics predicted covariances *including* the adaptive
        inflation factor, ``alpha_t (A P_{t-1|t-1} A' + Q)`` -- the prediction
        the RTS smoother must use. The track penalty's shift of the mean is
        not included: it is already reflected in the filtered moments, and
        folding it into the prediction would make the smoother treat it as
        dynamics.
    n_capped_bins : Array
        Number of time bins (int32 scalar) whose inflation factor was
        clipped at ``max_alpha`` (always 0 without inflation or with
        ``max_alpha == 1``).
    """
    _grid_xy, _spike_hists, _occ_hist, _sigma2, _baseline, _tau = kde_args
    _infl_gain, _infl_max, _infl_eps, _infl_min_ft = infl_args
    _infl_d = jnp.array(2.0)
    _vel_pad = jnp.zeros((n_neurons, 2)) if include_velocity else None
    # The penalty is 0.5 * r**2 with r = distance / sigma_track. Interpolate r,
    # which is linear in distance, not its square.
    residual_map = jnp.sqrt(2.0 * track_penalty)[None, :, :]
    residual_peak = residual_map.max(axis=(1, 2))
    log_rate_peak = jax_log_rate_maps.max(axis=(1, 2))

    def log_intensity_func(state: Array) -> Array:
        if use_kde:
            return _kde_log_rate(
                state,
                _grid_xy,
                _spike_hists,
                _occ_hist,
                _sigma2,
                _baseline,
                _tau,
            )
        return _bilinear_log_rate(
            state,
            jax_log_rate_maps,
            jax_x_edges,
            jax_y_edges,
            grid_dx,
            grid_dy,
            log_rate_peak,
        )

    def grad_log_intensity_func(state: Array) -> Array:
        if use_kde:
            jac_pos = _kde_log_rate_jacobian(
                state,
                _grid_xy,
                _spike_hists,
                _occ_hist,
                _sigma2,
                _baseline,
                _tau,
            )
        else:
            jac_pos = _bilinear_log_rate_jacobian(
                state,
                jax_log_rate_maps,
                jax_x_edges,
                jax_y_edges,
                grid_dx,
                grid_dy,
                log_rate_peak,
            )
        if include_velocity:
            assert _vel_pad is not None
            return jnp.concatenate([jac_pos, _vel_pad], axis=1)
        return jac_pos

    _grid_lo = jnp.stack([jax_x_edges[0], jax_y_edges[0]])
    _grid_hi = jnp.stack([jax_x_edges[-1], jax_y_edges[-1]])

    def _interpolated_residual(pos_xy: Array) -> Array:
        return _bilinear_log_rate(
            pos_xy,
            residual_map,
            jax_x_edges,
            jax_y_edges,
            grid_dx,
            grid_dy,
            residual_peak,
        )[0]

    def _track_residual_and_grad(pos_xy: Array) -> tuple[Array, Array]:
        """Distance to the track in units of ``sigma_track``, and its gradient."""
        on_grid = jnp.clip(pos_xy, _grid_lo, _grid_hi)
        residual, grad = jax.value_and_grad(_interpolated_residual)(on_grid)

        # Off the grid, add the displacement from the track to the edge and the
        # displacement beyond the edge as vectors: the distances themselves only
        # add up when the two are parallel.
        overshoot = (pos_xy - on_grid) / sigma_track
        grad_norm = jnp.linalg.norm(grad)
        direction = grad / jnp.where(grad_norm > 0.0, grad_norm, 1.0)
        displacement = overshoot + residual * direction
        distance = jnp.linalg.norm(displacement)
        off_grid_grad = displacement / jnp.where(distance > 0.0, distance, 1.0)

        off_grid = jnp.any(overshoot != 0.0)
        return (
            jnp.where(off_grid, distance, residual),
            jnp.where(off_grid, off_grid_grad / sigma_track, grad),
        )

    def _step(
        carry: tuple[Array, Array, Array, Array, Array], spike_t: Array
    ) -> tuple[
        tuple[Array, Array, Array, Array, Array], tuple[Array, Array, Array, Array]
    ]:
        mean_prev, cov_prev, total_ll, n_failed_bins, n_capped_bins = carry

        # Prediction
        one_step_mean = A @ mean_prev
        one_step_cov = A @ cov_prev @ A.T + Q
        one_step_cov = symmetrize(one_step_cov)
        # The dynamics prediction, kept for the RTS smoother: the track
        # penalty below belongs to the update, like the spikes, so the smoother
        # must not see it.
        dynamics_mean, dynamics_cov = one_step_mean, one_step_cov

        # Pull the predicted mean toward the track: the mode of the prediction
        # times exp(-r(x)**2 / 2), with r linearized at the predicted mean.
        # Only the mean moves. The track is a fixed constraint, not a new
        # measurement in every bin, so counting it as information would shrink
        # the covariance once per bin, without limit as dt decreases.
        residual, residual_grad = _track_residual_and_grad(one_step_mean[:2])
        Sg = one_step_cov[:, :2] @ residual_grad
        gSg = residual_grad @ Sg[:2]
        one_step_mean = one_step_mean - Sg * (residual / (1.0 + gSg))

        if inflate:
            log_lambda = log_intensity_func(one_step_mean)
            cond_int = _safe_expected_count(log_lambda, dt)
            jacobian = grad_log_intensity_func(one_step_mean)
            innovation = spike_t - cond_int
            score = jacobian.T @ innovation
            fisher = jacobian.T @ (cond_int[:, None] * jacobian)
            fisher_trace = jnp.trace(fisher)
            fisher_reg = fisher + _infl_eps * jnp.eye(n_state)
            # fisher_reg is symmetric positive definite: Cholesky, not LU. It
            # already carries the epsilon ridge, so no absolute jitter on top
            # (a 1e-9 shift would be 0.1% of the default epsilon=1e-6).
            s_t = (score @ psd_solve(fisher_reg, score, diagonal_boost=0.0)) / _infl_d
            raw_alpha = 1.0 + _infl_gain * (s_t - 1.0)
            informative = fisher_trace > _infl_min_ft
            alpha_t = jnp.where(informative, jnp.clip(raw_alpha, 1.0, _infl_max), 1.0)
            # A cap of 1 disables inflation, so nothing saturates.
            capped = informative & (raw_alpha > _infl_max) & (_infl_max > 1.0)
            n_capped_bins = n_capped_bins + capped.astype(jnp.int32)
            one_step_cov = one_step_cov * alpha_t
            # Inflation modifies the dynamics (an effective process noise
            # (alpha - 1) A P A' + alpha Q), so the smoother must see it.
            dynamics_cov = dynamics_cov * alpha_t

        post_mean, post_cov, ll, n_failed = _point_process_laplace_update(
            one_step_mean,
            one_step_cov,
            spike_t,
            dt,
            log_intensity_func,
            grad_log_intensity_func=grad_log_intensity_func,
            diagonal_boost=_DECODER_DIAGONAL_BOOST,
            include_laplace_normalization=True,
            max_newton_iter=max_newton_iter,
            return_line_search_failures=True,
        )

        total_ll = total_ll + ll
        n_failed_bins = n_failed_bins + (n_failed > 0).astype(jnp.int32)
        return (post_mean, post_cov, total_ll, n_failed_bins, n_capped_bins), (
            post_mean,
            post_cov,
            dynamics_mean,
            dynamics_cov,
        )

    zero_count = jnp.zeros((), dtype=jnp.int32)
    (
        (_, _, marginal_ll, n_failed_bins, n_capped_bins),
        (
            filtered_mean,
            filtered_cov,
            predicted_mean,
            predicted_cov,
        ),
    ) = jax.lax.scan(_step, (*init_carry, zero_count, zero_count), spikes_arr)
    _warn_line_search_failures(
        n_failed_bins,
        spikes_arr.shape[0],
        max_newton_iter,
        "position_decoder_filter",
    )
    return (
        filtered_mean,
        filtered_cov,
        marginal_ll,
        predicted_mean,
        predicted_cov,
        n_capped_bins,
    )


def position_decoder_filter(
    spikes: ArrayLike,
    rate_maps: PlaceFieldRateMaps,
    dt: float,
    q_pos: float | None = None,
    q_vel: float = 10.0,
    include_velocity: bool = True,
    init_position: ArrayLike | None = None,
    init_cov: ArrayLike | None = None,
    track_penalty: ArrayLike | None = None,
    sigma_track: float = 5.0,
    max_newton_iter: int = 3,
    adaptive_inflation: AdaptiveInflationConfig | None = None,
) -> DecoderResult:
    """Decode position from spikes using Laplace-EKF filter.

    Parameters
    ----------
    spikes : ArrayLike, shape (n_time, n_neurons)
        Spike counts per time bin per neuron.
    rate_maps : PlaceFieldRateMaps
        Pre-estimated place fields for each neuron.
    dt : float
        Time bin width in seconds.
    q_pos : float or None
        Position process noise (cm^2/s). Per-step position variance is
        ``q_pos * dt``. Set this at least as large as the square of the
        animal's typical per-step motion (e.g. ``speed_cm_per_s**2 * dt``)
        so the prior can accommodate the real trajectory rather than
        collapsing onto the rate-map center. If None and ``rate_maps``
        was built from ``from_spike_position_data``, uses the
        ``suggested_q_pos`` estimated from training-time position
        increments (``var(Δpos)/dt``).  Otherwise falls back to 100.0.
    q_vel : float
        Velocity process noise (cm^2/s^3).
    include_velocity : bool
        Whether to include velocity in the state. NOTE: the
        constant-velocity random-walk dynamics can develop a cross-axis
        drift on trajectories where one dimension carries little
        observational information (e.g. a linear track with a single
        symmetric field), because the (position, velocity) covariance
        cross-term accumulates and there is no mean-reversion in
        velocity. For robust decoding on linear or 1D data prefer
        ``include_velocity=False``.
    init_position : ArrayLike or None
        Initial position estimate [x, y] or [x, y, vx, vy].
        If None, uses center of arena.
    init_cov : ArrayLike or None
        Initial covariance. If None, auto-scales from the rate-map
        extent so ±3σ spans the arena per dimension (see ``init_cov``
        construction in ``position_decoder_filter``).
    track_penalty : ArrayLike or None
        Penalty map, shape (n_grid_y, n_grid_x), non-negative: ``0.5 * r**2``
        with ``r`` the distance to the track in units of its width.
        If None, built from ``rate_maps.occupancy_mask``; rate maps without a
        mask get no penalty inside the grid.
    sigma_track : float
        Width (cm) of the off-track penalty: smaller values pull the
        estimate back to the track harder. Beyond the edge of the rate maps it
        applies even without a mask or when ``track_penalty`` is given. It is
        also the prior standard deviation of each coordinate when
        ``init_position`` is given without ``init_cov``, and sets how far the
        estimate may leave the grid before the filter warns.

    Returns
    -------
    DecoderResult

    Raises
    ------
    ValueError
        If ``sigma_track`` is not positive and finite, or ``track_penalty`` is
        negative, not finite or not of shape (n_grid_y, n_grid_x).

    Notes
    -----
    The track penalty moves the predicted mean toward the visited bins and
    leaves the covariance unchanged: it is a constraint, not a measurement
    repeated in every bin. Beyond the edge of the grid, gridded log-rates (rate
    maps without KDE data) continue linearly up to the neuron's maximum on the
    grid, so spikes can pull the estimate back inside.
    """
    track_penalty = None if track_penalty is None else jnp.asarray(track_penalty)
    result, _, _ = _position_decoder_filter_with_predictions(
        spikes,
        rate_maps,
        dt,
        q_pos=q_pos,
        q_vel=q_vel,
        include_velocity=include_velocity,
        init_position=init_position,
        init_cov=init_cov,
        track_penalty=track_penalty,
        sigma_track=sigma_track,
        max_newton_iter=max_newton_iter,
        adaptive_inflation=adaptive_inflation,
    )
    return result


def _position_decoder_filter_with_predictions(
    spikes: ArrayLike,
    rate_maps: PlaceFieldRateMaps,
    dt: float,
    q_pos: float | None = None,
    q_vel: float = 10.0,
    include_velocity: bool = True,
    init_position: ArrayLike | None = None,
    init_cov: ArrayLike | None = None,
    track_penalty: Array | None = None,
    sigma_track: float = 5.0,
    max_newton_iter: int = 3,
    adaptive_inflation: AdaptiveInflationConfig | None = None,
) -> tuple[DecoderResult, Array, Array]:
    """:func:`position_decoder_filter` plus the filter's one-step predictions.

    Returns ``(result, predicted_mean, predicted_cov)``, where the predictions
    are the filter's one-step dynamics predictions including the adaptive
    inflation (see :func:`_run_filter_scan`). :func:`position_decoder_smoother`
    needs them for a smoother consistent with the filter.
    """
    spikes_arr = as_2d_count_matrix(spikes, "spikes")

    if spikes_arr.shape[1] != rate_maps.n_neurons:
        raise ValueError(
            f"spikes has {spikes_arr.shape[1]} columns but rate_maps "
            f"has {rate_maps.n_neurons} neurons"
        )

    if q_pos is None:
        q_pos = (
            rate_maps.suggested_q_pos
            if rate_maps.suggested_q_pos is not None
            else 100.0
        )
    q_pos = validate_scalar(q_pos, "q_pos", nonnegative=True)
    q_vel = validate_scalar(q_vel, "q_vel", nonnegative=True)
    sigma_track = validate_scalar(sigma_track, "sigma_track", positive=True)

    A, Q = build_position_dynamics(dt, q_pos, q_vel, include_velocity)
    n_state = A.shape[0]

    # Track whether the caller supplied an informative ``init_position``.
    # When they did, a tight default ``init_cov`` is appropriate (the
    # first Laplace update should not jump far from the provided seed).
    # When they didn't, scale ``init_cov`` from the arena extent so the
    # prior is uninformative within the arena.
    _init_position_supplied = init_position is not None
    if init_position is None:
        cx = float(rate_maps.x_edges.mean())
        cy = float(rate_maps.y_edges.mean())
        if include_velocity:
            init_position = jnp.array([cx, cy, 0.0, 0.0])
        else:
            init_position = jnp.array([cx, cy])
    else:
        init_position = jnp.asarray(init_position)
        if init_position.ndim != 1:
            raise ValueError(
                f"init_position must be a 1D vector, got shape {init_position.shape}"
            )
        validate_finite_array("init_position", init_position)
        if include_velocity:
            if init_position.shape[0] == 2:
                init_position = jnp.concatenate(
                    [
                        init_position,
                        jnp.zeros(2, dtype=init_position.dtype),
                    ]
                )
            elif init_position.shape[0] != 4:
                raise ValueError(
                    "init_position must have shape (2,) or (4,) when "
                    f"include_velocity=True, got shape {init_position.shape}"
                )
        elif init_position.shape[0] != 2:
            raise ValueError(
                "init_position must have shape (2,) when "
                f"include_velocity=False, got shape {init_position.shape}"
            )

    if init_cov is None:
        if _init_position_supplied:
            # Tight prior: one SD is sigma_track.  Users who provide
            # init_position usually know the starting location well.
            pos_var = sigma_track**2
            if include_velocity:
                vel_var = 100.0  # ±3σ = 30 cm/s
                init_cov = jnp.diag(jnp.array([pos_var, pos_var, vel_var, vel_var]))
            else:
                init_cov = jnp.diag(jnp.array([pos_var, pos_var]))
        else:
            # Loose prior: ±3σ covers the arena (uninformative default
            # when init_position falls back to the arena center).
            x_extent = float(rate_maps.x_edges[-1] - rate_maps.x_edges[0])
            y_extent = float(rate_maps.y_edges[-1] - rate_maps.y_edges[0])
            pos_var_x = (x_extent / 6.0) ** 2
            pos_var_y = (y_extent / 6.0) ** 2
            if include_velocity:
                vel_var = 100.0
                init_cov = jnp.diag(jnp.array([pos_var_x, pos_var_y, vel_var, vel_var]))
            else:
                init_cov = jnp.diag(jnp.array([pos_var_x, pos_var_y]))

    # Capture JAX arrays from rate_maps for JIT-compatible closures
    jax_log_rate_maps = rate_maps._jax_log_rate_maps
    jax_x_edges = rate_maps._jax_x_edges
    jax_y_edges = rate_maps._jax_y_edges
    grid_dx = rate_maps._dx
    grid_dy = rate_maps._dy
    n_neurons = rate_maps.n_neurons

    # Build distance-to-track penalty map
    if track_penalty is None:
        if rate_maps.occupancy_mask is not None:
            track_penalty = _build_track_penalty(
                rate_maps.occupancy_mask,
                rate_maps._dx,
                rate_maps._dy,
                sigma_track=sigma_track,
            )
        else:
            track_penalty = jnp.zeros((len(rate_maps.y_edges), len(rate_maps.x_edges)))
    else:
        _validate_track_penalty(
            track_penalty, (len(rate_maps.y_edges), len(rate_maps.x_edges))
        )
    track_penalty = jnp.asarray(track_penalty)

    # Use analytical KDE evaluation when sufficient statistics are
    # available; fall back to bilinear grid interpolation otherwise.
    use_kde = rate_maps._use_analytical
    if use_kde:
        kde_args = rate_maps._kde_args
    else:
        # Pass zero-shaped sentinels; static `use_kde=False` skips this
        # branch in the impl. Keeping the arg position stable lets JIT
        # cache one impl per (use_kde, shapes) combination.
        kde_args = (
            jnp.zeros((1, 2)),
            jnp.zeros((rate_maps.n_neurons, 1)),
            jnp.zeros((1,)),
            jnp.zeros(()),
            jnp.zeros((rate_maps.n_neurons,)),
            jnp.zeros(()),
        )

    inflate = adaptive_inflation is not None and adaptive_inflation.enabled
    if inflate:
        assert adaptive_inflation is not None  # narrow for mypy
        infl_args = (
            jnp.array(adaptive_inflation.gain),
            jnp.array(adaptive_inflation.max_alpha),
            jnp.array(adaptive_inflation.epsilon),
            jnp.array(adaptive_inflation.min_fisher_trace),
        )
    else:
        infl_args = (jnp.zeros(()), jnp.zeros(()), jnp.zeros(()), jnp.zeros(()))

    # The EKF propagation, track-penalty shift, and Laplace update all
    # assume a symmetric PD init_cov; a non-PSD one silently produces
    # all-NaN output (and the divergence guard below is NaN-blind).
    init_cov = jnp.asarray(init_cov)
    if init_cov.shape != (n_state, n_state):
        raise ValueError(
            f"init_cov shape must match decoder state dimension "
            f"({n_state}, {n_state}), got shape {init_cov.shape}"
        )
    validate_covariance(init_cov, "init_cov")

    init_carry = (init_position, init_cov, jnp.array(0.0))
    (
        filtered_mean,
        filtered_cov,
        marginal_ll,
        predicted_mean,
        predicted_cov,
        n_capped_bins,
    ) = _run_filter_scan(
        spikes_arr,
        init_carry,
        A,
        Q,
        jax_log_rate_maps,
        jax_x_edges,
        jax_y_edges,
        track_penalty,
        kde_args,
        infl_args,
        dt=dt,
        sigma_track=sigma_track,
        grid_dx=grid_dx,
        grid_dy=grid_dy,
        n_neurons=n_neurons,
        n_state=n_state,
        include_velocity=include_velocity,
        max_newton_iter=max_newton_iter,
        use_kde=use_kde,
        inflate=inflate,
    )

    n_bins = int(spikes_arr.shape[0])
    capped_frac = int(n_capped_bins) / max(n_bins, 1)
    if capped_frac > _INFLATION_CAP_WARN_FRAC:
        warnings.warn(
            f"position_decoder: the adaptive inflation factor was clipped at "
            f"max_alpha at {int(n_capped_bins)}/{n_bins} time bins "
            f"({100.0 * capped_frac:.0f}%). A multiplier pinned at its cap "
            f"compounds the predicted covariance bin after bin; lower "
            f"adaptive_inflation.gain or check q_pos and the rate maps.",
            StateSpaceWarning,
            # Two frames below the public filter/smoother entry point.
            stacklevel=3,
        )

    # Divergence sanity check: flag runaway escapes from the rate-map
    # extent.  Minor boundary overshoot during normal tracking (within
    # a few ``sigma_track`` of the edge) is expected near the arena
    # boundary and does not warrant a warning; we only flag escapes
    # that are either large in magnitude (>3·sigma_track) or persist
    # for a substantial fraction of the trajectory (>20%).
    _x_min = float(rate_maps.x_edges[0])
    _x_max = float(rate_maps.x_edges[-1])
    _y_min = float(rate_maps.y_edges[0])
    _y_max = float(rate_maps.y_edges[-1])
    # Ignore overshoots smaller than ``sigma_track`` — these are
    # expected on trajectories that pass near the rate-map boundary
    # and do not indicate divergence.
    tol = float(sigma_track)
    xy_means = np.asarray(filtered_mean[:, :2])
    out_mask = (
        (xy_means[:, 0] < _x_min - tol)
        | (xy_means[:, 0] > _x_max + tol)
        | (xy_means[:, 1] < _y_min - tol)
        | (xy_means[:, 1] > _y_max + tol)
    )
    n_out = int(out_mask.sum())
    frac_out = n_out / max(xy_means.shape[0], 1)
    max_escape_x = float(
        np.max(np.maximum(xy_means[:, 0] - _x_max, _x_min - xy_means[:, 0]))
    )
    max_escape_y = float(
        np.max(np.maximum(xy_means[:, 1] - _y_max, _y_min - xy_means[:, 1]))
    )
    max_escape = max(max_escape_x, max_escape_y)
    severe = max_escape > 3.0 * sigma_track
    persistent = frac_out > 0.20
    if severe or persistent:
        first_out = int(np.argmax(out_mask))
        warnings.warn(
            f"position_decoder: filtered mean left the rate-map extent "
            f"at {n_out}/{xy_means.shape[0]} time bins "
            f"(first escape at t={first_out}, max overshoot "
            f"{max_escape:.1f} cm).  This usually indicates a divergent "
            f"filter — check q_pos, adaptive_inflation, and init_cov.",
            StateSpaceWarning,
            # Two frames below the public filter/smoother entry point.
            stacklevel=3,
        )

    result = DecoderResult(
        position_mean=filtered_mean,
        position_cov=filtered_cov,
        marginal_log_likelihood=float(marginal_ll),
    )
    return result, predicted_mean, predicted_cov


def position_decoder_smoother(
    spikes: ArrayLike,
    rate_maps: PlaceFieldRateMaps,
    dt: float,
    q_pos: float | None = None,
    q_vel: float = 10.0,
    include_velocity: bool = True,
    init_position: ArrayLike | None = None,
    init_cov: ArrayLike | None = None,
    track_penalty: ArrayLike | None = None,
    sigma_track: float = 5.0,
    max_newton_iter: int = 3,
    adaptive_inflation: AdaptiveInflationConfig | None = None,
) -> DecoderResult:
    """Decode position from spikes using Laplace-EKF + RTS smoother.

    Runs the forward filter, then applies the Rauch-Tung-Striebel
    backward smoother to produce non-causal position estimates that
    use the entire spike train. Smoothed estimates have lower variance
    than filtered estimates. The backward pass uses the filter's stored
    one-step dynamics predictions, including the adaptive-inflation factor,
    so the smoother gain sees the inflated prior covariance the filter used.
    (The track penalty moves the filtered mean and is not part of the
    prediction.)

    Parameters are the same as :func:`position_decoder_filter`.

    Returns
    -------
    DecoderResult
        Smoothed position estimates with the same marginal_log_likelihood
        as the forward filter (the smoother does not change it).
    """
    track_penalty = None if track_penalty is None else jnp.asarray(track_penalty)
    if q_pos is None:
        q_pos = (
            rate_maps.suggested_q_pos
            if rate_maps.suggested_q_pos is not None
            else 100.0
        )

    filter_result, predicted_mean, predicted_cov = (
        _position_decoder_filter_with_predictions(
            spikes,
            rate_maps,
            dt,
            q_pos,
            q_vel,
            include_velocity,
            init_position,
            init_cov,
            track_penalty=track_penalty,
            sigma_track=sigma_track,
            max_newton_iter=max_newton_iter,
            adaptive_inflation=adaptive_inflation,
        )
    )

    # Adaptive inflation modifies each forward prediction, so the backward
    # pass must use the stored (inflated) predictions rather than recompute
    # A P A^T + Q. Without inflation the two coincide.
    A, _ = build_position_dynamics(dt, q_pos, q_vel, include_velocity)
    smoother_mean, smoother_cov, _ = rts_backward_scan_with_predictions(
        filter_result.position_mean,
        filter_result.position_cov,
        predicted_mean,
        predicted_cov,
        A,
    )

    return DecoderResult(
        position_mean=smoother_mean,
        position_cov=smoother_cov,
        marginal_log_likelihood=filter_result.marginal_log_likelihood,
    )


class PositionDecoder:
    """Position decoder from population spike trains.

    Two-step workflow:
    1. ``fit(position, spikes)``: estimate place field rate maps from
       training data (position + spikes during behavior).
    2. ``decode(spikes)``: decode position from spike trains alone,
       using the fitted rate maps.

    Parameters
    ----------
    dt : float
        Time bin width in seconds.
    q_pos : float, default=100.0
        Position process noise (cm^2/s). Per-step position variance is
        ``q_pos * dt``. Should be at least as large as
        ``speed_cm_per_s**2 * dt`` so the prior can accommodate the
        animal's real motion rather than collapsing the posterior. The
        default 100 gives a per-step std of ``sqrt(100 * dt)`` cm,
        which covers hippocampal-scale behavior up to ~50 cm/s.
    q_vel : float, default=10.0
        Velocity process noise (cm^2/s^3). Only used when
        ``include_velocity=True``.
    include_velocity : bool, default=True
        Include velocity in the state. NOTE: the constant-velocity
        random-walk dynamics can develop a cross-axis drift on
        trajectories where one dimension carries little observational
        information (e.g. strictly 1D linear tracks with a single
        field), because the (position, velocity) covariance cross-term
        accumulates and there is no mean-reversion in velocity. For
        robust decoding on linear or 1D data, or any case where you
        suspect one axis of the place fields is undersampled, prefer
        ``include_velocity=False``.
    n_grid : int, default=50
        Grid resolution for rate map estimation.
    smoothing_sigma : float, default=5.0
        Gaussian smoothing kernel width (cm) for rate map estimation.
    occupancy_tau : float, default=0.0
        Dimensionless Bayesian shrinkage weight for the per-neuron
        baseline rate in the KDE rate-map estimator; see
        :meth:`PlaceFieldRateMaps.from_spike_position_data`.

    Examples
    --------
    >>> decoder = PositionDecoder(dt=0.004)
    >>> decoder.fit(train_position, train_spikes)
    >>> result = decoder.decode(test_spikes)
    >>> decoded_xy = result.position_mean[:, :2]
    """

    # Set by fit / fit_from_model; reading it before then raises NotFittedError.
    rate_maps: FittedAttribute[PlaceFieldRateMaps] = FittedAttribute()

    def __init__(
        self,
        dt: float,
        q_pos: float = 100.0,
        q_vel: float = 10.0,
        include_velocity: bool = True,
        n_grid: int = 50,
        smoothing_sigma: float = 5.0,
        occupancy_tau: float = 0.0,
        max_newton_iter: int = 3,
        adaptive_inflation: AdaptiveInflationConfig | None = None,
    ):
        self.dt = validate_scalar(dt, "dt", positive=True)
        self.q_pos = validate_scalar(q_pos, "q_pos", nonnegative=True)
        self.q_vel = validate_scalar(q_vel, "q_vel", nonnegative=True)
        n_grid_arr = np.asarray(n_grid)
        if n_grid_arr.shape != () or not np.issubdtype(n_grid_arr.dtype, np.integer):
            raise ValueError(f"n_grid must be an integer scalar, got {n_grid}.")
        if n_grid <= 0:
            raise ValueError(f"n_grid must be positive, got {n_grid}")
        smoothing_sigma = validate_scalar(
            smoothing_sigma, "smoothing_sigma", positive=True
        )
        occupancy_tau = validate_scalar(
            occupancy_tau, "occupancy_tau", nonnegative=True
        )
        max_newton_iter_arr = np.asarray(max_newton_iter)
        if max_newton_iter_arr.shape != () or not np.issubdtype(
            max_newton_iter_arr.dtype, np.integer
        ):
            raise ValueError(
                f"max_newton_iter must be an integer scalar, got {max_newton_iter}."
            )
        if max_newton_iter < 0:
            raise ValueError(
                f"max_newton_iter must be non-negative, got {max_newton_iter}"
            )
        self.include_velocity = include_velocity
        self.n_grid = int(n_grid)
        self.smoothing_sigma = smoothing_sigma
        self.occupancy_tau = occupancy_tau
        self.max_newton_iter = int(max_newton_iter)
        self.adaptive_inflation = adaptive_inflation

    def __repr__(self) -> str:
        fitted = is_set(self, "rate_maps")
        n_neurons = self.rate_maps.n_neurons if fitted else "?"
        return f"PositionDecoder(dt={self.dt}, n_neurons={n_neurons}, fitted={fitted})"

    def fit(
        self,
        position: np.ndarray,
        spikes: np.ndarray,
    ) -> None:
        """Estimate place field rate maps from training data via KDE.

        Parameters
        ----------
        position : np.ndarray, shape (n_time, 2)
            Animal position in cm at each time bin.
        spikes : np.ndarray, shape (n_time,) or (n_time, n_neurons)
            Spike counts per time bin (and per neuron).
        """
        self.rate_maps = PlaceFieldRateMaps.from_spike_position_data(
            position=position,
            spike_counts=spikes,
            dt=self.dt,
            n_grid=self.n_grid,
            sigma=self.smoothing_sigma,
            occupancy_tau=self.occupancy_tau,
        )
        logger.info(
            "Fitted rate maps for %d neurons on %dx%d grid",
            self.rate_maps.n_neurons,
            self.n_grid,
            self.n_grid,
        )

    def fit_from_model(
        self,
        model: PlaceFieldModel,
        n_grid: int | None = None,
        time_slice: slice | None = None,
    ) -> None:
        """Use rate maps from a fitted PlaceFieldModel.

        Parameters
        ----------
        model : PlaceFieldModel
            Fitted encoding model.
        n_grid : int or None
            Grid resolution. If None, uses self.n_grid.
        time_slice : slice or None
            Time bin indices to average over. None = full session.
        """
        self.rate_maps = PlaceFieldRateMaps.from_place_field_model(
            model,
            n_grid=n_grid or self.n_grid,
            time_slice=time_slice,
        )
        logger.info(
            "Loaded rate maps for %d neurons on %dx%d grid from PlaceFieldModel",
            self.rate_maps.n_neurons,
            self.rate_maps.rate_maps.shape[1],
            self.rate_maps.rate_maps.shape[2],
        )

    def decode(
        self,
        spikes: ArrayLike,
        method: str = "smoother",
        init_position: ArrayLike | None = None,
        init_cov: ArrayLike | None = None,
    ) -> DecoderResult:
        """Decode position from spike trains.

        Parameters
        ----------
        spikes : ArrayLike, shape (n_time, n_neurons)
        method : str, "filter" or "smoother"
            "filter" for causal (online) decoding.
            "smoother" for non-causal (offline) decoding.
        init_position : ArrayLike or None
            Initial position estimate.
        init_cov : ArrayLike or None
            Initial covariance. If None, uses large diagonal.

        Returns
        -------
        DecoderResult
        """
        if not is_set(self, "rate_maps"):
            raise NotFittedError(
                "PositionDecoder.decode() called before fitting. "
                "Call decoder.fit(position, spikes) or "
                "decoder.fit_from_model(model) first."
            )

        spikes_arr = as_2d_count_matrix(spikes, "spikes")

        if spikes_arr.shape[1] != self.rate_maps.n_neurons:
            raise ValueError(
                f"spikes has {spikes_arr.shape[1]} neurons but rate maps "
                f"were estimated from {self.rate_maps.n_neurons} neurons. "
                f"Ensure test spikes use the same neuron ordering as "
                f"training data"
            )

        if method == "smoother":
            decode_func = position_decoder_smoother
        elif method == "filter":
            decode_func = position_decoder_filter
        else:
            raise ValueError(f"method must be 'filter' or 'smoother', got '{method}'")

        return decode_func(
            spikes=spikes_arr,
            rate_maps=self.rate_maps,
            dt=self.dt,
            q_pos=self.q_pos,
            q_vel=self.q_vel,
            include_velocity=self.include_velocity,
            init_position=init_position,
            init_cov=init_cov,
            max_newton_iter=self.max_newton_iter,
            adaptive_inflation=self.adaptive_inflation,
        )

    def plot_decoding(
        self,
        result: DecoderResult,
        true_position: np.ndarray | None = None,
        ax: Axes | NDArray[np.object_] | None = None,
    ) -> Figure:
        """Plot decoded vs true position trajectory.

        When called without ``ax``, creates a two-panel figure:
        left panel shows the 2D trajectory, right panel shows
        position error and uncertainty over time.

        Parameters
        ----------
        result : DecoderResult
        true_position : np.ndarray or None, shape (n_time, 2)
        ax : array of Axes or None
            If provided, must be an array of 2 Axes for both panels,
            or a single Axes for trajectory-only mode.

        Returns
        -------
        fig : Figure
        """
        import matplotlib.pyplot as plt

        decoded = np.array(result.position_xy)

        if ax is None:
            n_panels = 2 if true_position is not None else 1
            fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5))
            axes = np.atleast_1d(axes)
        else:
            axes = np.atleast_1d(np.asarray(ax, dtype=object))
            fig = _root_figure(axes[0])

        # Left: 2D trajectory
        if true_position is not None:
            axes[0].plot(
                true_position[:, 0],
                true_position[:, 1],
                "k-",
                alpha=0.3,
                label="True",
            )
        axes[0].plot(
            decoded[:, 0],
            decoded[:, 1],
            "r-",
            alpha=0.7,
            label="Decoded",
        )
        axes[0].set_xlabel("x (cm)")
        axes[0].set_ylabel("y (cm)")
        axes[0].set_title("Decoded Trajectory")
        axes[0].legend()
        axes[0].set_aspect("equal")

        # Right: error over time (if true position available)
        if true_position is not None and len(axes) > 1:
            error = np.linalg.norm(decoded - true_position, axis=1)
            t = np.arange(len(error)) * self.dt
            axes[1].plot(t, error, "k-", alpha=0.7)
            axes[1].set_xlabel("Time (s)")
            axes[1].set_ylabel("Position error (cm)")
            axes[1].set_title(f"Median error: {np.median(error):.1f} cm")
            pos_var = np.array(result.position_cov[:, :2, :2])
            # 1-sigma position uncertainty radius
            sigma_radius = np.sqrt(pos_var[:, 0, 0] + pos_var[:, 1, 1])
            axes[1].fill_between(
                t,
                0,
                sigma_radius,
                alpha=0.2,
                color="blue",
                label=r"1$\sigma$ radius",
            )
            axes[1].legend()

        fig.tight_layout()
        return fig
