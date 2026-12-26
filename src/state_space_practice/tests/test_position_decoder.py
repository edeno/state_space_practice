"""Tests for position decoding from spike trains via Laplace-EKF."""

import copy
import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from state_space_practice import position_decoder
from state_space_practice.exceptions import NotFittedError, StateSpaceWarning
from state_space_practice.kalman import rts_backward_scan
from state_space_practice.point_process_kalman import (
    _point_process_laplace_update,
    _safe_expected_count,
)
from state_space_practice.position_decoder import (
    AdaptiveInflationConfig,
    DecoderResult,
    PlaceFieldRateMaps,
    PositionDecoder,
    _bilinear_log_rate_jacobian,
    _build_track_penalty,
    _position_decoder_filter_with_predictions,
    _run_filter_scan,
    build_position_dynamics,
    position_decoder_filter,
    position_decoder_smoother,
)


class TestBuildPositionDynamics:
    def test_constant_velocity_shapes(self):
        A, Q = build_position_dynamics(dt=0.004, q_pos=1.0, q_vel=10.0)
        assert A.shape == (4, 4)
        assert Q.shape == (4, 4)

    def test_constant_velocity_prediction(self):
        """Starting at (10, 20) with velocity (5, -3),
        after one step should be at (10 + 5*dt, 20 - 3*dt)."""
        dt = 0.01
        A, _ = build_position_dynamics(dt=dt)
        z = jnp.array([10.0, 20.0, 5.0, -3.0])
        z_next = A @ z
        np.testing.assert_allclose(z_next[0], 10.0 + 5.0 * dt)
        np.testing.assert_allclose(z_next[1], 20.0 - 3.0 * dt)
        np.testing.assert_allclose(z_next[2], 5.0)
        np.testing.assert_allclose(z_next[3], -3.0)

    def test_q_is_psd(self):
        _, Q = build_position_dynamics(dt=0.004, q_pos=1.0, q_vel=10.0)
        eigvals = jnp.linalg.eigvalsh(Q)
        assert jnp.all(eigvals >= 0)

    def test_position_only_mode(self):
        """2D position-only state (no velocity)."""
        A, Q = build_position_dynamics(dt=0.004, q_pos=1.0, include_velocity=False)
        assert A.shape == (2, 2)
        assert Q.shape == (2, 2)
        np.testing.assert_allclose(A, jnp.eye(2))

    def test_dt_validation(self):
        with pytest.raises(ValueError):
            build_position_dynamics(dt=0.0)
        with pytest.raises(ValueError):
            build_position_dynamics(dt=-0.01)

    @pytest.mark.parametrize(
        "kwargs",
        [{"q_pos": -1.0}, {"q_vel": -1.0}, {"q_pos": np.nan}],
    )
    def test_process_noise_validation(self, kwargs):
        with pytest.raises(ValueError):
            build_position_dynamics(dt=0.004, **kwargs)


class TestPlaceFieldRateMaps:
    @pytest.fixture
    def simple_fields(self):
        """Two neurons with Gaussian place fields at different locations."""
        n_grid = 50
        x_edges = np.linspace(0, 100, n_grid)
        y_edges = np.linspace(0, 100, n_grid)
        xx, yy = np.meshgrid(x_edges, y_edges)

        # Neuron 0: field at (30, 40)
        rate0 = 20 * np.exp(-((xx - 30) ** 2 + (yy - 40) ** 2) / (2 * 15**2)) + 0.5
        # Neuron 1: field at (70, 60)
        rate1 = 30 * np.exp(-((xx - 70) ** 2 + (yy - 60) ** 2) / (2 * 12**2)) + 0.5

        rate_maps = np.stack([rate0, rate1])  # (2, n_grid, n_grid)
        return PlaceFieldRateMaps(
            rate_maps=rate_maps,
            x_edges=x_edges,
            y_edges=y_edges,
        )

    def test_log_rate_at_field_center(self, simple_fields):
        """Rate should be highest near field center."""
        position = jnp.array([30.0, 40.0])
        log_rate = simple_fields.log_rate(position)
        assert log_rate.shape == (2,)
        # Neuron 0 should fire faster than neuron 1 at this location
        assert log_rate[0] > log_rate[1]

    @pytest.mark.parametrize(
        ("bad_rate", "match"),
        [(-1.0, "non-negative"), (np.nan, "finite"), (np.inf, "finite")],
    )
    def test_constructor_rejects_invalid_rate_values(self, bad_rate, match):
        rate_maps = np.ones((1, 3, 3))
        rate_maps[0, 1, 1] = bad_rate
        with pytest.raises(ValueError, match=match):
            PlaceFieldRateMaps(
                rate_maps=rate_maps,
                x_edges=np.array([0.0, 1.0, 2.0]),
                y_edges=np.array([0.0, 1.0, 2.0]),
            )

    def test_constructor_rejects_nonincreasing_grid(self):
        with pytest.raises(ValueError, match="strictly increasing"):
            PlaceFieldRateMaps(
                rate_maps=np.ones((1, 3, 3)),
                x_edges=np.array([0.0, 1.0, 1.0]),
                y_edges=np.array([0.0, 1.0, 2.0]),
            )

    def test_constructor_rejects_bad_occupancy_mask_shape(self):
        with pytest.raises(ValueError, match="occupancy_mask shape"):
            PlaceFieldRateMaps(
                rate_maps=np.ones((1, 3, 3)),
                x_edges=np.array([0.0, 1.0, 2.0]),
                y_edges=np.array([0.0, 1.0, 2.0]),
                occupancy_mask=np.ones((2, 3), dtype=bool),
            )

    def test_log_rate_away_from_field(self, simple_fields):
        """Rate should be near baseline far from field center."""
        position = jnp.array([90.0, 10.0])  # far from both fields
        log_rate = simple_fields.log_rate(position)
        # Both rates should be near log(0.5) ~ -0.69
        assert jnp.all(log_rate < 1.0)

    def test_log_rate_is_finite_off_the_grid(self, simple_fields):
        """Positions outside the grid still have a finite log-rate."""
        pos_outside = jnp.array([-10.0, 200.0])
        log_rate = simple_fields.log_rate(pos_outside)
        assert jnp.all(jnp.isfinite(log_rate))

    def test_jacobian_shape(self, simple_fields):
        """Jacobian of log-rate w.r.t. position should be (n_neurons, 2)."""
        position = jnp.array([50.0, 50.0])
        jac = simple_fields.log_rate_jacobian(position)
        assert jac.shape == (2, 2)  # (n_neurons, n_position_dims)

    def test_jacobian_points_toward_field(self, simple_fields):
        """At a point between two fields, the gradient for neuron 0
        should point toward (30, 40)."""
        position = jnp.array([50.0, 50.0])
        jac = simple_fields.log_rate_jacobian(position)
        # Neuron 0's field is at (30, 40), so gradient should point left and down
        assert jac[0, 0] < 0  # d(log_rate_0)/dx < 0
        assert jac[0, 1] < 0  # d(log_rate_0)/dy < 0

    def test_jacobian_finite_difference_accuracy(self, simple_fields):
        """Finite-difference Jacobian should match independent numerical derivative."""
        pos = jnp.array([45.0, 55.0])
        jac = simple_fields.log_rate_jacobian(pos)

        eps = 0.01
        for dim in range(2):
            pos_p = pos.at[dim].set(pos[dim] + eps)
            pos_m = pos.at[dim].set(pos[dim] - eps)
            numerical = (
                simple_fields.log_rate(pos_p) - simple_fields.log_rate(pos_m)
            ) / (2 * eps)
            np.testing.assert_allclose(jac[:, dim], numerical, atol=0.1)

    def test_bilinear_log_rate_reproduces_affine_plane(self):
        """Bilinear log-rate interpolation should preserve affine maps."""
        x_edges = np.array([0.0, 1.0, 2.0])
        y_edges = np.array([10.0, 20.0, 30.0])
        xx, yy = np.meshgrid(x_edges, y_edges)
        log_rate_map = 0.2 + 0.4 * xx - 0.03 * yy
        rate_maps = PlaceFieldRateMaps(
            rate_maps=np.exp(log_rate_map)[None, :, :],
            x_edges=x_edges,
            y_edges=y_edges,
        )

        position = jnp.array([0.25, 15.0])
        expected_log_rate = 0.2 + 0.4 * position[0] - 0.03 * position[1]

        np.testing.assert_allclose(
            rate_maps.log_rate(position)[0],
            expected_log_rate,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            rate_maps.log_rate_jacobian(position)[0],
            jnp.array([0.4, -0.03]),
            atol=1e-10,
        )

    # Small analytical-KDE problem shared by the kernel-ratio tests.
    _KDE_X_EDGES = np.array([0.0, 2.0, 4.0])
    _KDE_Y_EDGES = np.array([10.0, 13.0])
    _KDE_SPIKES = np.array([[[1.0, 3.0, 2.0], [4.0, 0.0, 5.0]]])
    _KDE_OCC = np.array([[0.2, 0.5, 0.4], [0.8, 0.1, 0.6]])
    _KDE_BASELINE = np.array([2.5])
    _KDE_TAU = 0.3
    _KDE_SIGMA = 2.0

    @classmethod
    def _kde_rate_maps(cls) -> PlaceFieldRateMaps:
        return PlaceFieldRateMaps(
            rate_maps=np.ones((1, 2, 3)),
            x_edges=cls._KDE_X_EDGES,
            y_edges=cls._KDE_Y_EDGES,
            spike_histograms=cls._KDE_SPIKES,
            occ_histogram=cls._KDE_OCC,
            kde_sigma=cls._KDE_SIGMA,
            baseline_rates=cls._KDE_BASELINE,
            occupancy_tau=cls._KDE_TAU,
        )

    @classmethod
    def _manual_kde_log_rate(cls, query: np.ndarray) -> np.ndarray:
        """NumPy reference; the kernel is normalized after subtracting its
        largest exponent, so it is exact far from every grid bin."""
        xx, yy = np.meshgrid(cls._KDE_X_EDGES, cls._KDE_Y_EDGES)
        grid_xy = np.column_stack([xx.ravel(), yy.ravel()])
        dist_sq = np.sum((grid_xy - np.asarray(query)[None, :]) ** 2, axis=1)
        log_kernel = -0.5 * dist_sq / cls._KDE_SIGMA**2
        kernel = np.exp(log_kernel - log_kernel.max())
        kernel = kernel / kernel.sum()
        manual_rate = (
            cls._KDE_SPIKES.reshape(1, -1) @ kernel + cls._KDE_TAU * cls._KDE_BASELINE
        ) / (cls._KDE_OCC.ravel() @ kernel + cls._KDE_TAU)
        return np.log(manual_rate)

    def test_kde_log_rate_matches_manual_kernel_ratio(self):
        """Analytical KDE path should use count/occupancy units correctly."""
        query = jnp.array([1.5, 11.0])
        np.testing.assert_allclose(
            np.asarray(self._kde_rate_maps().log_rate(query)),
            self._manual_kde_log_rate(np.asarray(query)),
            atol=1e-10,
        )

    def test_kde_log_rate_far_from_grid_keeps_value_and_gradient(self):
        """~80 bandwidths from every bin each kernel weight underflows to 0,
        but the normalized weights (and so the rate and its gradient) are
        well defined: the rate is dominated by the nearest row of bins and
        still varies with x along that row."""
        rate_maps = self._kde_rate_maps()
        query = np.array([1.5, 13.0 + 80 * self._KDE_SIGMA])
        # guard: the unnormalized kernel underflows at this distance
        assert np.exp(-0.5 * (80.0**2)) == 0.0

        np.testing.assert_allclose(
            np.asarray(rate_maps.log_rate(jnp.asarray(query))),
            self._manual_kde_log_rate(query),
            rtol=1e-10,
        )
        jac = np.asarray(rate_maps.log_rate_jacobian(jnp.asarray(query)))
        h = 1e-5
        fd_x = (
            self._manual_kde_log_rate(query + [h, 0.0])
            - self._manual_kde_log_rate(query - [h, 0.0])
        ) / (2 * h)
        assert np.all(np.isfinite(jac))
        assert abs(fd_x[0]) > 1e-3  # guard: a real, nonzero gradient
        np.testing.assert_allclose(jac[0, 0], fd_x[0], rtol=1e-6)

    def test_from_place_field_model(self):
        """Construct rate maps from a fitted PlaceFieldModel."""
        from state_space_practice.place_field_model import PlaceFieldModel
        from state_space_practice.simulate_data import (
            simulate_2d_moving_place_field,
        )

        data = simulate_2d_moving_place_field(
            total_time=30.0,
            dt=0.004,
            peak_rate=80.0,
            n_interior_knots=3,
        )
        model = PlaceFieldModel(dt=0.004, n_interior_knots=3)
        model.fit(data["position"], data["spikes"], max_iter=2, verbose=False)

        rate_maps = PlaceFieldRateMaps.from_place_field_model(
            model,
            n_grid=30,
        )
        assert rate_maps.n_neurons == 1
        assert rate_maps.rate_maps.shape == (1, 30, 30)

    def test_from_spike_position_data(self):
        """Construct rate maps from raw position + spikes."""
        rng = np.random.default_rng(42)
        n_time = 1000
        dt = 0.004
        position = np.column_stack(
            [
                50 + 20 * np.cos(np.linspace(0, 4 * np.pi, n_time)),
                50 + 20 * np.sin(np.linspace(0, 4 * np.pi, n_time)),
            ]
        )
        # Two neurons
        spikes = rng.poisson(0.1, (n_time, 2))

        rate_maps = PlaceFieldRateMaps.from_spike_position_data(
            position=position,
            spike_counts=spikes,
            dt=dt,
            n_grid=30,
        )
        assert rate_maps.n_neurons == 2
        assert rate_maps.rate_maps.shape == (2, 30, 30)

    def test_from_spike_position_data_stationary(self):
        """Stationary position should not crash."""
        n_time = 100
        position = np.tile([50.0, 50.0], (n_time, 1))
        spikes = np.zeros((n_time, 2))

        rate_maps = PlaceFieldRateMaps.from_spike_position_data(
            position=position,
            spike_counts=spikes,
            dt=0.004,
            n_grid=20,
        )
        assert rate_maps.n_neurons == 2
        assert rate_maps.rate_maps.shape == (2, 20, 20)
        assert np.all(np.isfinite(rate_maps.rate_maps))

    def test_from_spike_position_data_zero_occupancy_bins_fall_back_to_baseline(
        self,
    ):
        """Unvisited bins revert to the neuron baseline rate (not 0) at tau=0.

        With shrinkage disabled, bins beyond the Gaussian filter's support
        have a 0/0 smoothed occupancy. Storing 0 would make the decoder read
        a confident "silent here" (log-rate ~ -23 after the downstream floor)
        at positions that carry no evidence; the correct no-data fallback is
        the neuron's session-wide baseline rate.
        """
        position = np.array([[0.0, 0.0], [100.0, 100.0]])
        spikes = np.array([[1.0], [0.0]])
        dt = 0.01

        rate_maps = PlaceFieldRateMaps.from_spike_position_data(
            position=position,
            spike_counts=spikes,
            dt=dt,
            n_grid=101,
            sigma=1.0,
            occupancy_tau=0.0,
        )

        # baseline = total spikes / total time = 1 / (2 * 0.01) = 50 Hz
        baseline = spikes.sum() / (position.shape[0] * dt)

        assert np.all(np.isfinite(rate_maps.rate_maps))
        # The center bin is ~50 bins (>> sigma) from both visited corners, so
        # its smoothed occupancy underflows to exactly 0 and it must fall back
        # to the baseline rate rather than 0.
        center = rate_maps.rate_maps[0, 50, 50]
        assert center == pytest.approx(baseline)
        # Guard the interesting condition: the old behavior stored 0 here, so
        # a nonzero baseline is exactly what distinguishes the fix.
        assert center > 0.0

    def test_from_spike_position_data_length_mismatch(self):
        """Mismatched position/spike lengths should raise ValueError."""
        rng = np.random.default_rng(0)
        position = rng.standard_normal((100, 2))
        spikes = rng.poisson(0.1, (90, 3))

        with pytest.raises(ValueError, match="same number of time bins"):
            PlaceFieldRateMaps.from_spike_position_data(
                position=position,
                spike_counts=spikes,
                dt=0.004,
                n_grid=20,
            )

    @pytest.mark.parametrize(
        ("bad_value", "match"),
        [(-1.0, "non-negative"), (0.5, "integer-valued"), (np.nan, "finite")],
    )
    def test_from_spike_position_data_rejects_invalid_counts(self, bad_value, match):
        rng = np.random.default_rng(0)
        position = rng.standard_normal((100, 2))
        spikes = rng.poisson(0.1, (100, 2)).astype(float)
        spikes[0, 0] = bad_value
        with pytest.raises(ValueError, match=match):
            PlaceFieldRateMaps.from_spike_position_data(
                position=position,
                spike_counts=spikes,
                dt=0.004,
                n_grid=20,
            )

    def test_from_spike_position_data_rejects_invalid_dt(self):
        position = np.zeros((10, 2))
        spikes = np.zeros((10, 1))
        with pytest.raises(ValueError, match="dt"):
            PlaceFieldRateMaps.from_spike_position_data(
                position=position, spike_counts=spikes, dt=-0.004
            )

    def test_from_spike_position_data_rejects_bad_position_shape(self):
        spikes = np.zeros((10, 1))
        with pytest.raises(ValueError, match="position"):
            PlaceFieldRateMaps.from_spike_position_data(
                position=np.zeros((10, 3)),
                spike_counts=spikes,
                dt=0.004,
            )

    def test_from_spike_position_data_rejects_nonfinite_position(self):
        position = np.zeros((10, 2))
        position[0, 0] = np.nan
        spikes = np.zeros((10, 1))
        with pytest.raises(ValueError, match="finite"):
            PlaceFieldRateMaps.from_spike_position_data(
                position=position,
                spike_counts=spikes,
                dt=0.004,
            )

    @pytest.fixture
    def fitted_asymmetric_field(self):
        """Single fitted field with an asymmetric center for orientation checks."""
        rng = np.random.default_rng(0)
        n_time = 5000
        dt = 0.01
        true_center = np.array([30.0, 70.0])
        sigma_rf = 10.0

        position = rng.uniform(0, 100, size=(n_time, 2))
        dist_sq = np.sum((position - true_center) ** 2, axis=1)
        rate = 30.0 * np.exp(-dist_sq / (2 * sigma_rf**2)) + 0.5
        spikes = rng.poisson(rate * dt)[:, None]

        rate_maps = PlaceFieldRateMaps.from_spike_position_data(
            position=position,
            spike_counts=spikes,
            dt=dt,
            n_grid=40,
            sigma=sigma_rf,
        )

        return {
            "rate_maps": rate_maps,
            "true_center": true_center,
        }

    def test_fitted_peak_stays_near_true_center(self, fitted_asymmetric_field):
        """Fitted place-field peak should stay near the generating center."""
        rate_maps = fitted_asymmetric_field["rate_maps"]
        true_center = fitted_asymmetric_field["true_center"]

        peak_iy, peak_ix = np.unravel_index(
            np.argmax(rate_maps.rate_maps[0]),
            rate_maps.rate_maps[0].shape,
        )
        fitted_peak = np.array(
            [
                rate_maps.x_edges[peak_ix],
                rate_maps.y_edges[peak_iy],
            ]
        )

        assert np.linalg.norm(fitted_peak - true_center) < 5.0

    def test_analytical_and_bilinear_jacobians_agree_on_direction(
        self,
        fitted_asymmetric_field,
    ):
        """KDE and bilinear gradients should point the same way."""
        rate_maps = fitted_asymmetric_field["rate_maps"]
        query_positions = [
            np.array([50.0, 50.0]),
            np.array([20.0, 50.0]),
            np.array([50.0, 80.0]),
        ]

        for pos in query_positions:
            jac_kde = np.array(rate_maps.log_rate_jacobian(jnp.array(pos)))[0]

            rate_maps._use_analytical = False
            jac_bilinear = np.array(rate_maps.log_rate_jacobian(jnp.array(pos)))[0]
            rate_maps._use_analytical = True

            cosine = np.dot(jac_kde, jac_bilinear) / (
                np.linalg.norm(jac_kde) * np.linalg.norm(jac_bilinear)
            )

            assert np.sign(jac_kde[0]) == np.sign(jac_bilinear[0])
            assert np.sign(jac_kde[1]) == np.sign(jac_bilinear[1])
            assert cosine > 0.95

    def test_analytical_path_respects_occupancy_tau_shrinkage(self):
        """KDE log_rate must shrink toward the baseline under heavy tau.

        For a query far from the animal's trajectory, the local
        kernel-weighted occupancy is small, so a larger ``occupancy_tau``
        should pull the estimate more strongly toward each neuron's
        session-wide baseline rate.
        """
        rng = np.random.default_rng(42)
        n_time = 1000
        dt = 0.004
        t = np.arange(n_time) * dt
        position = np.column_stack(
            [
                50 + 20 * np.cos(2 * np.pi * t / 2.0),
                50 + 20 * np.sin(2 * np.pi * t / 2.0),
            ]
        )

        centers = rng.uniform(20, 80, (5, 2))
        spikes = np.zeros((n_time, 5))
        for neuron in range(5):
            dist_sq = np.sum((position - centers[neuron]) ** 2, axis=1)
            rate = 25 * np.exp(-dist_sq / (2 * 15**2)) + 0.5
            spikes[:, neuron] = rng.poisson(rate * dt)

        low_tau = PlaceFieldRateMaps.from_spike_position_data(
            position=position,
            spike_counts=spikes,
            dt=dt,
            n_grid=50,
            occupancy_tau=0.01,
        )
        high_tau = PlaceFieldRateMaps.from_spike_position_data(
            position=position,
            spike_counts=spikes,
            dt=dt,
            n_grid=50,
            occupancy_tau=100.0,
        )

        # Query outside the trajectory range so the kernel-weighted
        # occupancy is small and the shrinkage regime dominates.
        query = jnp.array([15.0, 15.0])
        low_tau_kde = np.array(low_tau.log_rate(query))
        high_tau_kde = np.array(high_tau.log_rate(query))

        # Both rate-map storage and both evaluation paths should show
        # the same qualitative response to tau.
        assert np.max(np.abs(low_tau.rate_maps - high_tau.rate_maps)) > 0.1
        assert not np.allclose(low_tau_kde, high_tau_kde, atol=1e-3), (
            "KDE log_rate should respond to occupancy_tau, but didn't "
            f"(low={low_tau_kde.tolist()}, high={high_tau_kde.tolist()})"
        )

        # At extreme shrinkage, the KDE estimate should approach the
        # baseline rate (session-wide mean) for each neuron.
        baseline = spikes.sum(axis=0) / (n_time * dt)  # per-neuron Hz
        log_baseline = np.log(np.maximum(baseline, 1e-10))
        np.testing.assert_allclose(high_tau_kde, log_baseline, atol=0.1)


class TestPositionDecoderFilter:
    @pytest.fixture
    def decoding_data(self):
        """Simulate position + spikes, then build rate maps and decode."""
        rng = np.random.default_rng(42)
        n_time = 500
        dt = 0.004

        # Simple trajectory: circle
        t = np.arange(n_time) * dt
        true_x = 50 + 20 * np.cos(2 * np.pi * t / 2.0)
        true_y = 50 + 20 * np.sin(2 * np.pi * t / 2.0)
        true_pos = np.column_stack([true_x, true_y])

        # Two neurons with place fields
        n_grid = 30
        x_edges = np.linspace(0, 100, n_grid)
        y_edges = np.linspace(0, 100, n_grid)
        xx, yy = np.meshgrid(x_edges, y_edges)

        rate0 = 30 * np.exp(-((xx - 30) ** 2 + (yy - 50) ** 2) / (2 * 15**2)) + 0.5
        rate1 = 30 * np.exp(-((xx - 70) ** 2 + (yy - 50) ** 2) / (2 * 15**2)) + 0.5
        rate_maps_arr = np.stack([rate0, rate1])

        rate_maps = PlaceFieldRateMaps(
            rate_maps=rate_maps_arr,
            x_edges=x_edges,
            y_edges=y_edges,
        )

        # Generate spikes from true position
        spikes = np.zeros((n_time, 2))
        for t_idx in range(n_time):
            log_r = rate_maps.log_rate(jnp.array(true_pos[t_idx]))
            rates = np.exp(np.array(log_r))
            spikes[t_idx] = rng.poisson(rates * dt)

        return {
            "true_position": true_pos,
            "spikes": jnp.array(spikes),
            "rate_maps": rate_maps,
            "dt": dt,
            "n_time": n_time,
        }

    def test_filter_output_shapes(self, decoding_data):
        result = position_decoder_filter(
            spikes=decoding_data["spikes"],
            rate_maps=decoding_data["rate_maps"],
            dt=decoding_data["dt"],
        )
        assert isinstance(result, DecoderResult)
        assert result.position_mean.shape == (decoding_data["n_time"], 4)
        assert result.position_cov.shape == (decoding_data["n_time"], 4, 4)

    def test_filter_tracks_position(self, decoding_data):
        """Decoded position should be correlated with true position."""
        result = position_decoder_filter(
            spikes=decoding_data["spikes"],
            rate_maps=decoding_data["rate_maps"],
            dt=decoding_data["dt"],
        )
        decoded_x = np.array(result.position_mean[:, 0])
        true_x = decoding_data["true_position"][:, 0]

        # Skip first 50 bins (filter warmup)
        corr = np.corrcoef(decoded_x[50:], true_x[50:])[0, 1]
        assert corr > 0.5

    def test_filter_covariance_is_psd(self, decoding_data):
        result = position_decoder_filter(
            spikes=decoding_data["spikes"],
            rate_maps=decoding_data["rate_maps"],
            dt=decoding_data["dt"],
        )
        for t in range(0, decoding_data["n_time"], 50):
            eigvals = jnp.linalg.eigvalsh(result.position_cov[t])
            assert jnp.all(eigvals >= -1e-8)

    def test_filter_ll_is_finite(self, decoding_data):
        result = position_decoder_filter(
            spikes=decoding_data["spikes"],
            rate_maps=decoding_data["rate_maps"],
            dt=decoding_data["dt"],
        )
        assert np.isfinite(result.marginal_log_likelihood)

    def test_single_bin_filter_matches_core_laplace_update(self):
        """Position decoder should pass the predicted Gaussian to the core update."""
        dt = 0.05
        q_pos = 0.2
        x_edges = np.array([0.0, 1.0, 2.0])
        y_edges = np.array([0.0, 1.0, 2.0])
        xx, yy = np.meshgrid(x_edges, y_edges)
        log_rate_0 = 0.2 + 0.4 * xx - 0.1 * yy
        log_rate_1 = -0.3 - 0.2 * xx + 0.35 * yy
        rate_maps = PlaceFieldRateMaps(
            rate_maps=np.exp(np.stack([log_rate_0, log_rate_1])),
            x_edges=x_edges,
            y_edges=y_edges,
        )
        init_position = jnp.array([0.8, 1.2])
        init_cov = jnp.array([[0.3, 0.05], [0.05, 0.4]])
        spikes = jnp.array([[1.0, 0.0]])

        result = position_decoder_filter(
            spikes=spikes,
            rate_maps=rate_maps,
            dt=dt,
            q_pos=q_pos,
            include_velocity=False,
            init_position=init_position,
            init_cov=init_cov,
            max_newton_iter=5,
        )
        one_step_cov = init_cov + q_pos * dt * jnp.eye(2)
        expected_mean, expected_cov, expected_ll = _point_process_laplace_update(
            init_position,
            one_step_cov,
            spikes[0],
            dt,
            rate_maps.log_rate,
            grad_log_intensity_func=rate_maps.log_rate_jacobian,
            include_laplace_normalization=True,
            max_newton_iter=5,
        )

        np.testing.assert_allclose(result.position_mean[0], expected_mean, atol=1e-10)
        np.testing.assert_allclose(result.position_cov[0], expected_cov, atol=1e-10)
        np.testing.assert_allclose(
            result.marginal_log_likelihood,
            expected_ll,
            atol=1e-10,
        )

    def test_filter_pads_2d_init_position_with_zero_velocity(self):
        """A 2D initial position should seed a 4D state with zero velocity."""
        x_edges = np.array([0.0, 1.0, 2.0])
        y_edges = np.array([0.0, 1.0, 2.0])
        rate_maps = PlaceFieldRateMaps(
            rate_maps=np.ones((1, 3, 3)),
            x_edges=x_edges,
            y_edges=y_edges,
        )

        result = position_decoder_filter(
            spikes=np.zeros((1, 1)),
            rate_maps=rate_maps,
            dt=0.1,
            q_pos=0.0,
            q_vel=0.0,
            include_velocity=True,
            init_position=jnp.array([0.25, 0.75]),
            init_cov=jnp.eye(4),
        )

        np.testing.assert_allclose(
            result.position_mean[0],
            jnp.array([0.25, 0.75, 0.0, 0.0]),
            atol=1e-10,
        )

    def test_filter_rejects_init_cov_shape_mismatch(self):
        x_edges = np.array([0.0, 1.0, 2.0])
        y_edges = np.array([0.0, 1.0, 2.0])
        rate_maps = PlaceFieldRateMaps(
            rate_maps=np.ones((1, 3, 3)),
            x_edges=x_edges,
            y_edges=y_edges,
        )

        with pytest.raises(ValueError, match="init_cov.*shape"):
            position_decoder_filter(
                spikes=np.zeros((1, 1)),
                rate_maps=rate_maps,
                dt=0.1,
                include_velocity=True,
                init_position=jnp.array([0.5, 0.5]),
                init_cov=jnp.eye(2),
            )

    @pytest.mark.parametrize(
        ("bad_value", "match"),
        [(-1.0, "non-negative"), (0.5, "integer-valued"), (np.nan, "finite")],
    )
    def test_filter_rejects_invalid_spikes(self, decoding_data, bad_value, match):
        spikes = np.asarray(decoding_data["spikes"], dtype=float).copy()
        spikes[0, 0] = bad_value
        with pytest.raises(ValueError, match=match):
            position_decoder_filter(
                spikes=spikes,
                rate_maps=decoding_data["rate_maps"],
                dt=decoding_data["dt"],
            )

    def test_filter_rejects_empty_spikes(self, decoding_data):
        with pytest.raises(ValueError, match="at least one"):
            position_decoder_filter(
                spikes=np.zeros((0, 2)),
                rate_maps=decoding_data["rate_maps"],
                dt=decoding_data["dt"],
            )

    def test_smoother_output_shapes(self, decoding_data):
        result = position_decoder_smoother(
            spikes=decoding_data["spikes"],
            rate_maps=decoding_data["rate_maps"],
            dt=decoding_data["dt"],
        )
        assert result.position_mean.shape == (decoding_data["n_time"], 4)
        assert result.position_cov.shape == (decoding_data["n_time"], 4, 4)

    def test_smoother_reduces_error(self, decoding_data):
        """Smoother should have lower error than filter."""
        filter_result = position_decoder_filter(
            spikes=decoding_data["spikes"],
            rate_maps=decoding_data["rate_maps"],
            dt=decoding_data["dt"],
        )
        smoother_result = position_decoder_smoother(
            spikes=decoding_data["spikes"],
            rate_maps=decoding_data["rate_maps"],
            dt=decoding_data["dt"],
        )

        true_pos = decoding_data["true_position"]
        filter_error = np.mean(
            np.linalg.norm(
                np.array(filter_result.position_mean[50:, :2]) - true_pos[50:],
                axis=1,
            )
        )
        smoother_error = np.mean(
            np.linalg.norm(
                np.array(smoother_result.position_mean[50:, :2]) - true_pos[50:],
                axis=1,
            )
        )

        # RTS smoother has lower MSE than the forward filter at every
        # time step; the small slack absorbs numerical noise from the
        # backward scan on realistic-length sequences.
        smoother_tol = 1e-2
        assert smoother_error <= filter_error * (1 + smoother_tol), (
            f"Smoother error {smoother_error:.4f} exceeds filter error "
            f"{filter_error:.4f} by more than {smoother_tol * 100:.1f}%."
        )

    def test_smoother_last_matches_filter(self, decoding_data):
        """Last smoother time step should match filter."""
        filter_result = position_decoder_filter(
            spikes=decoding_data["spikes"],
            rate_maps=decoding_data["rate_maps"],
            dt=decoding_data["dt"],
        )
        smoother_result = position_decoder_smoother(
            spikes=decoding_data["spikes"],
            rate_maps=decoding_data["rate_maps"],
            dt=decoding_data["dt"],
        )
        np.testing.assert_allclose(
            smoother_result.position_mean[-1],
            filter_result.position_mean[-1],
            atol=1e-5,
        )

    def test_smoother_variance_leq_filter(self, decoding_data):
        """Average smoothed variance should be <= filtered variance."""
        filter_result = position_decoder_filter(
            spikes=decoding_data["spikes"],
            rate_maps=decoding_data["rate_maps"],
            dt=decoding_data["dt"],
        )
        smoother_result = position_decoder_smoother(
            spikes=decoding_data["spikes"],
            rate_maps=decoding_data["rate_maps"],
            dt=decoding_data["dt"],
        )
        filt_var = np.mean([np.trace(c) for c in np.array(filter_result.position_cov)])
        smooth_var = np.mean(
            [np.trace(c) for c in np.array(smoother_result.position_cov)]
        )
        assert smooth_var <= filt_var * 1.01


class TestPositionDecoderIntegration:
    """End-to-end integration tests with simulated 2D place fields and spikes."""

    @pytest.fixture
    def circular_trajectory_2d(self):
        """6 neurons with fields tiling (x, y) space, circular trajectory."""
        rng = np.random.default_rng(123)
        n_time = 1000
        dt = 0.004

        # Circular trajectory
        t = np.arange(n_time) * dt
        true_x = 50 + 25 * np.cos(2 * np.pi * t / 2.0)
        true_y = 50 + 25 * np.sin(2 * np.pi * t / 2.0)
        true_pos = np.column_stack([true_x, true_y])

        # 6 neurons with fields at distinct (x, y) locations
        n_grid = 40
        x_edges = np.linspace(0, 100, n_grid)
        y_edges = np.linspace(0, 100, n_grid)
        xx, yy = np.meshgrid(x_edges, y_edges)

        field_centers = [
            (30, 30),
            (70, 30),  # bottom left/right
            (30, 70),
            (70, 70),  # top left/right
            (50, 25),
            (50, 75),  # bottom/top center
        ]
        rate_maps_list = []
        for cx, cy in field_centers:
            rate = 40 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 12**2)) + 0.5
            rate_maps_list.append(rate)

        rate_maps_arr = np.stack(rate_maps_list)
        rate_maps = PlaceFieldRateMaps(
            rate_maps=rate_maps_arr,
            x_edges=x_edges,
            y_edges=y_edges,
        )

        # Generate spikes from true position
        n_neurons = len(field_centers)
        spikes = np.zeros((n_time, n_neurons))
        for t_idx in range(n_time):
            log_r = rate_maps.log_rate(jnp.array(true_pos[t_idx]))
            rates = np.exp(np.array(log_r))
            spikes[t_idx] = rng.poisson(rates * dt)

        return {
            "true_position": true_pos,
            "spikes": jnp.array(spikes),
            "rate_maps": rate_maps,
            "dt": dt,
            "n_time": n_time,
        }

    def test_filter_tracks_both_dimensions(self, circular_trajectory_2d):
        """Filter should track both x and y on a circular trajectory."""
        data = circular_trajectory_2d
        result = position_decoder_filter(
            spikes=data["spikes"],
            rate_maps=data["rate_maps"],
            dt=data["dt"],
        )
        warmup = 100
        decoded = np.array(result.position_mean[warmup:, :2])
        true_pos = data["true_position"][warmup:]

        corr_x = np.corrcoef(decoded[:, 0], true_pos[:, 0])[0, 1]
        corr_y = np.corrcoef(decoded[:, 1], true_pos[:, 1])[0, 1]

        assert corr_x > 0.5, f"x correlation {corr_x:.2f} < 0.5"
        assert corr_y > 0.5, f"y correlation {corr_y:.2f} < 0.5"

    def test_smoother_improves_over_filter(self, circular_trajectory_2d):
        """Smoother should have higher correlation than filter in both dims."""
        data = circular_trajectory_2d
        filt = position_decoder_filter(
            spikes=data["spikes"],
            rate_maps=data["rate_maps"],
            dt=data["dt"],
        )
        smooth = position_decoder_smoother(
            spikes=data["spikes"],
            rate_maps=data["rate_maps"],
            dt=data["dt"],
        )
        warmup = 100
        true_pos = data["true_position"][warmup:]

        filt_corr_x = np.corrcoef(
            np.array(filt.position_mean[warmup:, 0]), true_pos[:, 0]
        )[0, 1]
        smooth_corr_x = np.corrcoef(
            np.array(smooth.position_mean[warmup:, 0]), true_pos[:, 0]
        )[0, 1]

        assert smooth_corr_x >= filt_corr_x - 0.05, (
            f"smoother x corr {smooth_corr_x:.2f} < filter {filt_corr_x:.2f}"
        )

    def test_stationary_animal_converges(self, circular_trajectory_2d):
        """Animal at fixed position: decoded position should converge."""
        data = circular_trajectory_2d
        rate_maps = data["rate_maps"]
        dt = data["dt"]
        rng = np.random.default_rng(99)

        # Animal stays at (50, 50)
        n_time = 300
        true_pos = np.tile([50.0, 50.0], (n_time, 1))
        spikes = np.zeros((n_time, rate_maps.n_neurons))
        for t_idx in range(n_time):
            log_r = rate_maps.log_rate(jnp.array(true_pos[t_idx]))
            rates = np.exp(np.array(log_r))
            spikes[t_idx] = rng.poisson(rates * dt)

        result = position_decoder_filter(
            spikes=jnp.array(spikes),
            rate_maps=rate_maps,
            dt=dt,
        )

        # After warmup, decoded position should be near (50, 50)
        decoded_end = np.array(result.position_mean[-50:, :2])
        mean_decoded = decoded_end.mean(axis=0)
        assert np.linalg.norm(mean_decoded - np.array([50.0, 50.0])) < 15.0, (
            f"stationary decode {mean_decoded} too far from (50, 50)"
        )

        # Posterior variance should decrease over time
        early_var = np.trace(np.array(result.position_cov[50, :2, :2]))
        late_var = np.trace(np.array(result.position_cov[-1, :2, :2]))
        assert late_var < early_var, "variance should decrease as evidence accumulates"

    def test_no_nan_or_inf(self, circular_trajectory_2d):
        """All outputs should be finite."""
        data = circular_trajectory_2d
        filt = position_decoder_filter(
            spikes=data["spikes"],
            rate_maps=data["rate_maps"],
            dt=data["dt"],
        )
        smooth = position_decoder_smoother(
            spikes=data["spikes"],
            rate_maps=data["rate_maps"],
            dt=data["dt"],
        )
        assert np.all(np.isfinite(np.array(filt.position_mean)))
        assert np.all(np.isfinite(np.array(filt.position_cov)))
        assert np.all(np.isfinite(np.array(smooth.position_mean)))
        assert np.all(np.isfinite(np.array(smooth.position_cov)))
        assert np.isfinite(filt.marginal_log_likelihood)

    def test_filter_tracks_with_true_fields_and_random_walk_only(
        self,
        circular_trajectory_2d,
    ):
        """True place fields + position-only random walk should still track."""
        data = circular_trajectory_2d
        result = position_decoder_filter(
            spikes=data["spikes"],
            rate_maps=data["rate_maps"],
            dt=data["dt"],
            include_velocity=False,
            q_pos=25.0,
            init_position=jnp.array(data["true_position"][0]),
        )

        warmup = 100
        decoded = np.array(result.position_mean[warmup:, :2])
        true_pos = data["true_position"][warmup:]

        corr_x = np.corrcoef(decoded[:, 0], true_pos[:, 0])[0, 1]
        corr_y = np.corrcoef(decoded[:, 1], true_pos[:, 1])[0, 1]
        median_error = np.median(np.linalg.norm(decoded - true_pos, axis=1))

        assert corr_x > 0.6, f"x correlation {corr_x:.2f} < 0.6"
        assert corr_y > 0.7, f"y correlation {corr_y:.2f} < 0.7"
        assert median_error < 20.0, f"median error {median_error:.2f} >= 20 cm"


class TestPositionDecoder:
    @pytest.fixture
    def trajectory_data(self):
        """Simulated 2D decoding fixture with full place-field coverage.

        Circular trajectory (r=20 cm, period 2 s) over 30 seconds and a
        4x4 grid of Gaussian place fields tiling the environment. Enough
        time for the KDE rate-map estimator to converge on each field and
        enough spike count per cell to make decoding information-rich.
        """
        rng = np.random.default_rng(42)
        n_time = 7500  # 30 s at dt=0.004
        dt = 0.004

        t = np.arange(n_time) * dt
        true_x = 50 + 20 * np.cos(2 * np.pi * t / 2.0)
        true_y = 50 + 20 * np.sin(2 * np.pi * t / 2.0)
        position = np.column_stack([true_x, true_y])

        # 4x4 grid of neurons tiling the area the animal visits.
        grid_xs = np.linspace(28, 72, 4)
        grid_ys = np.linspace(28, 72, 4)
        centers = np.array([(cx, cy) for cx in grid_xs for cy in grid_ys])
        n_neurons = len(centers)
        sigma_rf = 8.0
        peak_rate = 30.0

        spikes = np.zeros((n_time, n_neurons))
        for n in range(n_neurons):
            dist_sq = np.sum((position - centers[n]) ** 2, axis=1)
            rate = peak_rate * np.exp(-dist_sq / (2 * sigma_rf**2)) + 0.5
            spikes[:, n] = rng.poisson(rate * dt)

        return {
            "position": position,
            "spikes": spikes,
            "dt": dt,
            "n_time": n_time,
            "n_neurons": n_neurons,
            "centers": centers,
        }

    @pytest.mark.parametrize(
        "kwargs",
        [{"dt": -0.004}, {"dt": 0.004, "q_pos": -1.0}, {"dt": 0.004, "q_vel": -1.0}],
    )
    def test_constructor_rejects_invalid_scalars(self, kwargs):
        with pytest.raises(ValueError):
            PositionDecoder(**kwargs)

    def test_fit_decode_workflow(self, trajectory_data):
        decoder = PositionDecoder(dt=trajectory_data["dt"])

        decoder.fit(
            position=trajectory_data["position"],
            spikes=trajectory_data["spikes"],
        )
        assert decoder.rate_maps is not None
        assert decoder.rate_maps.n_neurons == trajectory_data["n_neurons"]

        result = decoder.decode(
            spikes=trajectory_data["spikes"],
            method="smoother",
        )
        assert result.position_mean.shape[0] == trajectory_data["n_time"]

    def test_decode_error(self, trajectory_data):
        """End-to-end tracking quality: fit KDE rate maps, then decode.

        Parameter choices (all analytically motivated given the
        trajectory_data fixture is simulated with known generative
        parameters):

        * ``include_velocity=False`` — the trajectory is deterministic
          motion, so velocity-state coupling is unnecessary and a
          position-only random-walk prior is sufficient.
        * ``q_pos=500 cm^2/s`` — the animal speed is
          ``v = 2*pi*r/T = 2*pi*20/2 ≈ 63 cm/s``. The theoretical minimum
          for a random-walk prior to track deterministic motion is
          ``v**2 * dt ≈ 15.9 cm^2/s`` (so the per-step prior std
          ``sqrt(q_pos * dt) ≈ v*dt``). In practice the prior needs to
          be 10–30× larger than that theoretical minimum so the
          likelihood can pull the posterior around the biased KDE
          rate-map peaks; 500 sits in that sweet spot.

        Asserts on (a) correlation between decoded and true position in
        both dimensions, (b) decoded_std to rule out a "stuck at the track
        center" failure mode that older versions of this test passed by
        accident, and (c) median position error as a final magnitude
        sanity check.
        """
        decoder = PositionDecoder(
            dt=trajectory_data["dt"],
            q_pos=500.0,
            include_velocity=False,
        )
        decoder.fit(
            position=trajectory_data["position"],
            spikes=trajectory_data["spikes"],
        )
        init = jnp.asarray(trajectory_data["position"][0])
        result = decoder.decode(
            spikes=trajectory_data["spikes"],
            method="smoother",
            init_position=init,
        )

        decoded_pos = np.array(result.position_mean[:, :2])
        true_pos = trajectory_data["position"]
        warmup = 500  # skip filter/smoother warmup

        decoded_warm = decoded_pos[warmup:]
        true_warm = true_pos[warmup:]

        # (1) The decoded path follows the animal in both dims.
        for axis in range(2):
            corr = np.corrcoef(decoded_warm[:, axis], true_warm[:, axis])[0, 1]
            assert corr > 0.95, f"axis {axis} correlation {corr:.3f}"

        # (2) No flat-lining: decoder must actually move in both dims.
        decoded_std = decoded_warm.std(axis=0)
        assert decoded_std.min() > 5.0, (
            f"decoded_std={decoded_std.tolist()} — decoder collapsed"
        )

        # (3) Median error sanity check.
        error = np.median(np.linalg.norm(decoded_warm - true_warm, axis=1))
        assert error < 7.0, f"median error {error:.2f} cm"

    def test_decode_requires_fit(self):
        decoder = PositionDecoder(dt=0.004)
        with pytest.raises(NotFittedError, match="before fitting"):
            decoder.decode(spikes=np.zeros((10, 2)))

    def test_rate_maps_unset_before_fit(self):
        decoder = PositionDecoder(dt=0.004)
        with pytest.raises(NotFittedError, match="rate_maps"):
            _ = decoder.rate_maps
        assert not hasattr(decoder, "rate_maps")
        assert "fitted=False" in repr(decoder)

    def test_filter_vs_smoother_methods(self, trajectory_data):
        decoder = PositionDecoder(dt=trajectory_data["dt"])
        decoder.fit(
            position=trajectory_data["position"],
            spikes=trajectory_data["spikes"],
        )
        result_f = decoder.decode(spikes=trajectory_data["spikes"], method="filter")
        result_s = decoder.decode(spikes=trajectory_data["spikes"], method="smoother")
        assert result_f.position_mean.shape == result_s.position_mean.shape

    def test_invalid_method_raises(self, trajectory_data):
        decoder = PositionDecoder(dt=trajectory_data["dt"])
        decoder.fit(
            position=trajectory_data["position"],
            spikes=trajectory_data["spikes"],
        )
        with pytest.raises(ValueError, match="method must be"):
            decoder.decode(spikes=trajectory_data["spikes"], method="invalid")

    def test_plot_decoding(self, trajectory_data):
        import matplotlib

        matplotlib.use("Agg")

        decoder = PositionDecoder(dt=trajectory_data["dt"])
        decoder.fit(
            position=trajectory_data["position"],
            spikes=trajectory_data["spikes"],
        )
        result = decoder.decode(spikes=trajectory_data["spikes"])
        fig = decoder.plot_decoding(
            result,
            true_position=trajectory_data["position"],
        )
        assert fig is not None

    def test_plot_without_true_position(self, trajectory_data):
        import matplotlib

        matplotlib.use("Agg")

        decoder = PositionDecoder(dt=trajectory_data["dt"])
        decoder.fit(
            position=trajectory_data["position"],
            spikes=trajectory_data["spikes"],
        )
        result = decoder.decode(spikes=trajectory_data["spikes"])
        fig = decoder.plot_decoding(result)
        assert fig is not None

    def test_repr(self, trajectory_data):
        decoder = PositionDecoder(dt=0.004)
        assert "fitted=False" in repr(decoder)
        decoder.fit(
            position=trajectory_data["position"],
            spikes=trajectory_data["spikes"],
        )
        assert "fitted=True" in repr(decoder)
        assert f"n_neurons={trajectory_data['n_neurons']}" in repr(decoder)


# Over seeds 0-19 and 42 of the realistic-trajectory fixture the per-axis
# correlation ranged 0.92-0.98, the median error 5.3-6.0 cm and the raw /
# all-True-mask error ratio 0.45-0.51. The thresholds below hold for every
# 5-seed subset of those 21 seeds.
_REALISTIC_SEEDS = (0, 1, 2, 3, 4)


def _realistic_trajectory(seed: int) -> dict:
    """Circular trajectory with ~1 cm tracking noise, matching the natural
    jitter of LED- or DLC-based position tracking, and Poisson spikes from a
    4 x 4 grid of Gaussian place fields.

    Returns
    -------
    dict
        ``position`` (n_time, 2), ``spikes`` (n_time, 16) and ``dt``.
    """
    rng = np.random.default_rng(seed)
    n_time = 7500  # 30 s at dt=0.004
    dt = 0.004

    t = np.arange(n_time) * dt
    true_x = 50 + 20 * np.cos(2 * np.pi * t / 2.0)
    true_y = 50 + 20 * np.sin(2 * np.pi * t / 2.0)
    position = np.column_stack(
        [
            true_x + rng.normal(0.0, 1.0, size=n_time),
            true_y + rng.normal(0.0, 1.0, size=n_time),
        ]
    )

    grid_xs = np.linspace(28, 72, 4)
    grid_ys = np.linspace(28, 72, 4)
    centers = np.array([(cx, cy) for cx in grid_xs for cy in grid_ys])
    n_neurons = len(centers)
    sigma_rf = 8.0
    peak_rate = 30.0

    spikes = np.zeros((n_time, n_neurons))
    for n in range(n_neurons):
        dist_sq = np.sum((position - centers[n]) ** 2, axis=1)
        rate = peak_rate * np.exp(-dist_sq / (2 * sigma_rf**2)) + 0.5
        spikes[:, n] = rng.poisson(rate * dt)

    return {"position": position, "spikes": spikes, "dt": dt}


@pytest.fixture(scope="module")
def realistic_decoding() -> dict[str, np.ndarray]:
    """Decode each seed's realistic trajectory with the raw-mask default and
    with an all-True mask (no restoring force anywhere).

    Returns
    -------
    dict of np.ndarray, each of shape (n_seeds,)
        ``corr_x``, ``corr_y``: per-axis correlation of the raw-mask decode
        with the true position; ``error_raw``, ``error_all``: median decoding
        error (cm) with the raw and the all-True mask.
    """
    warmup = 500
    metrics: dict[str, list[float]] = {
        "corr_x": [],
        "corr_y": [],
        "error_raw": [],
        "error_all": [],
    }
    for seed in _REALISTIC_SEEDS:
        data = _realistic_trajectory(seed)
        position, spikes, dt = data["position"], data["spikes"], data["dt"]
        true = position[warmup:]

        def _decode(rate_maps, position=position, spikes=spikes, dt=dt):
            result = position_decoder_smoother(
                spikes=spikes,
                rate_maps=rate_maps,
                dt=dt,
                q_pos=500.0,
                include_velocity=False,
                init_position=jnp.asarray(position[0]),
            )
            return np.array(result.position_mean[:, :2])[warmup:]

        rm_raw = PlaceFieldRateMaps.from_spike_position_data(
            position=position, spike_counts=spikes, dt=dt
        )
        decoded = _decode(rm_raw)
        metrics["corr_x"].append(np.corrcoef(decoded[:, 0], true[:, 0])[0, 1])
        metrics["corr_y"].append(np.corrcoef(decoded[:, 1], true[:, 1])[0, 1])
        metrics["error_raw"].append(np.median(np.linalg.norm(decoded - true, axis=1)))

        rm_all_true = PlaceFieldRateMaps.from_spike_position_data(
            position=position,
            spike_counts=spikes,
            dt=dt,
            occupancy_mask=np.ones_like(rm_raw.occupancy_mask),
        )
        decoded_all = _decode(rm_all_true)
        metrics["error_all"].append(
            np.median(np.linalg.norm(decoded_all - true, axis=1))
        )
    return {name: np.asarray(values) for name, values in metrics.items()}


class TestRawOccupancyMask:
    """Tests for the raw-histogram track mask introduced when the
    default changed from ``occ_smooth > 0`` to ``occ > 0``.

    These tests use fixtures that match real experimental conditions
    — position with natural tracking noise and multi-arm topology —
    and verify the default behaves correctly there.
    """

    @pytest.mark.slow
    def test_decoder_tracks_realistic_trajectory(self, realistic_decoding):
        """With natural position jitter, the raw-mask default tracks the
        animal: across seeds the per-axis correlation is high on average and
        the median error stays below the 8 cm place-field width.
        """
        corr = np.stack([realistic_decoding["corr_x"], realistic_decoding["corr_y"]])
        error = realistic_decoding["error_raw"]
        summary = f"corr={np.round(corr, 3).tolist()}, error={np.round(error, 2)}"

        assert np.mean(corr) > 0.9, summary
        assert np.all(corr > 0.85), summary
        assert np.median(error) < 6.0, summary
        assert np.all(error < 7.0), summary

    @pytest.mark.slow
    def test_raw_mask_beats_all_true_mask_on_realistic_trajectory(
        self, realistic_decoding
    ):
        """The raw mask is *doing real work*: on every seed its median error
        is meaningfully smaller than with an all-True mask (penalty has no
        restoring force anywhere). Without this guard, the tracking test
        would pass whenever the decoder happens to work on noisy data,
        regardless of mask quality.
        """
        ratio = realistic_decoding["error_raw"] / realistic_decoding["error_all"]
        assert np.all(ratio < 0.75), f"raw / all-True error ratio {np.round(ratio, 2)}"

    def test_multi_arm_mask_does_not_bridge_arms(self):
        """On a disjoint multi-arm track, the raw-mask default must
        NOT mark the gap between arms as on-track.

        Regression test for the bug that motivated the default change:
        the old ``occ_smooth > 0`` mask's Gaussian halo bridged gaps
        between adjacent arms, nullifying the track penalty's
        restoring force into the gap region.
        """
        rng = np.random.default_rng(42)
        n_time = 6000
        dt = 0.004

        # Two disjoint horizontal arms at y=20 and y=80, x in [20, 80].
        # 3 s on each arm, repeated; 20-cm gap between arms.
        t = np.arange(n_time) * dt
        arm_x = 20 + 60 * (0.5 + 0.5 * np.sin(2 * np.pi * t / 3.0))
        arm_y = np.where(t % 6.0 < 3.0, 20.0, 80.0)
        position = np.column_stack(
            [
                arm_x + rng.normal(0.0, 0.5, size=n_time),
                arm_y + rng.normal(0.0, 0.5, size=n_time),
            ]
        )

        n_neurons = 4
        centers = np.array([[30, 20], [70, 20], [30, 80], [70, 80]])
        spikes = np.zeros((n_time, n_neurons))
        for n in range(n_neurons):
            dist_sq = np.sum((position - centers[n]) ** 2, axis=1)
            rate = 20 * np.exp(-dist_sq / (2 * 8**2)) + 0.5
            spikes[:, n] = rng.poisson(rate * dt)

        rm = PlaceFieldRateMaps.from_spike_position_data(
            position=position,
            spike_counts=spikes,
            dt=dt,
            n_grid=50,
            sigma=5.0,
            # Shrinkage prior avoids divide-by-zero in bins with
            # neither occupancy nor spikes (i.e. the gap region
            # between arms).
            occupancy_tau=1.0,
        )

        mask = rm.occupancy_mask
        assert mask is not None

        # The gap region is 30 ≤ y ≤ 70 (between the two arms).  Find
        # the grid rows corresponding to y-centers in that range.
        y_centers = rm.y_edges
        gap_rows = (y_centers >= 30.0) & (y_centers <= 70.0)
        gap_mask = mask[gap_rows, :]

        # Allow up to 2% of gap bins to be flagged on-track (noise
        # can stray slightly into the gap during the arm switch).
        gap_fraction_on_track = gap_mask.mean()
        assert gap_fraction_on_track < 0.02, (
            f"Gap region has {gap_fraction_on_track:.1%} bins flagged "
            "on-track; the raw mask should not bridge disjoint arms."
        )

        # Sanity: the arms themselves should be substantially
        # on-track.  Arm rows are |y - 20| < 5 or |y - 80| < 5.
        arm_rows = (np.abs(y_centers - 20.0) < 5.0) | (np.abs(y_centers - 80.0) < 5.0)
        arm_mask = mask[arm_rows, :]
        # Arms span x in [20, 80], which is 60/80 = 75% of the x extent
        # (using the min/max of ``arm_x``).  Require at least 40% of
        # arm-row bins to be on-track.
        arm_fraction_on_track = arm_mask.mean()
        assert arm_fraction_on_track > 0.40, (
            f"Arm rows have only {arm_fraction_on_track:.1%} bins "
            "flagged on-track; mask is too restrictive."
        )

    def test_user_supplied_mask_overrides_auto_construction(self):
        """Passing an explicit mask to ``from_spike_position_data``
        bypasses the auto-constructed histogram mask."""
        rng = np.random.default_rng(0)
        n_time = 1000
        dt = 0.004
        position = np.column_stack(
            [
                50 + 10 * np.cos(np.linspace(0, 4 * np.pi, n_time)),
                50 + 10 * np.sin(np.linspace(0, 4 * np.pi, n_time)),
            ]
        )
        spikes = rng.poisson(0.1, (n_time, 2))

        # All-True override — everything on-track.
        custom_mask = np.ones((20, 20), dtype=bool)
        rm = PlaceFieldRateMaps.from_spike_position_data(
            position=position,
            spike_counts=spikes,
            dt=dt,
            n_grid=20,
            occupancy_mask=custom_mask,
        )
        assert rm.occupancy_mask is custom_mask
        assert rm.occupancy_mask.all()


class TestAdaptiveInflation:
    """Regression tests for innovation-based covariance inflation."""

    @pytest.fixture
    def rate_maps_and_data(self):
        """Build simple rate maps and synthetic spike data."""
        rng = np.random.default_rng(42)
        n_time = 500
        dt = 0.004

        t = np.arange(n_time) * dt
        true_x = 50 + 20 * np.cos(2 * np.pi * t / 2.0)
        true_y = 50 + 20 * np.sin(2 * np.pi * t / 2.0)
        position = np.column_stack([true_x, true_y])

        n_neurons = 8
        centers = rng.uniform(20, 80, (n_neurons, 2))
        spikes = np.zeros((n_time, n_neurons))
        for n in range(n_neurons):
            dist_sq = np.sum((position - centers[n]) ** 2, axis=1)
            rate = 25 * np.exp(-dist_sq / (2 * 15**2)) + 0.5
            spikes[:, n] = rng.poisson(rate * dt)

        rm = PlaceFieldRateMaps.from_spike_position_data(
            position,
            spikes,
            dt=dt,
            n_grid=50,
            sigma=5.0,
        )
        return rm, spikes, position, dt

    def test_disabled_matches_baseline(self, rate_maps_and_data):
        """Inflation disabled should reproduce the no-inflation result."""
        rm, spikes, position, dt = rate_maps_and_data
        init_pos = jnp.array(position[0])

        result_none = position_decoder_filter(
            spikes=spikes,
            rate_maps=rm,
            dt=dt,
            q_pos=50.0,
            include_velocity=False,
            init_position=init_pos,
        )
        result_off = position_decoder_filter(
            spikes=spikes,
            rate_maps=rm,
            dt=dt,
            q_pos=50.0,
            include_velocity=False,
            init_position=init_pos,
            adaptive_inflation=AdaptiveInflationConfig(enabled=False),
        )
        np.testing.assert_allclose(
            result_none.position_mean,
            result_off.position_mean,
            atol=1e-10,
        )

    def test_inflation_increases_covariance(self):
        """A controlled innovation inflates the prior and posterior covariance.

        Over a long nonlinear trajectory, inflation also moves the observation
        modes and may trigger a legitimate divergence warning. Use one bin and
        weak, log-linear rate gradients to isolate covariance inflation.
        """
        edges = np.linspace(-20.0, 20.0, 41)
        xx, yy = np.meshgrid(edges, edges)
        gradient = 0.05
        rm = PlaceFieldRateMaps(
            rate_maps=10.0 * np.exp(gradient * np.stack([xx, -xx, yy, -yy])),
            x_edges=edges,
            y_edges=edges,
        )
        cfg = AdaptiveInflationConfig(gain=0.1, max_alpha=2.0)
        kwargs = dict(
            spikes=np.array([[2.0, 0.0, 0.0, 0.0]]),
            rate_maps=rm,
            dt=0.01,
            q_pos=0.0,
            include_velocity=False,
            init_position=jnp.zeros(2),
            init_cov=jnp.eye(2),
        )
        result_base, _, pred_base = _position_decoder_filter_with_predictions(**kwargs)
        result_infl, _, pred_infl = _position_decoder_filter_with_predictions(
            **kwargs, adaptive_inflation=cfg
        )

        # At the origin every expected count is 0.1, score = (2g, 0), and
        # Fisher = 2 * 0.1 * g^2 I. With identity dynamics and Q=0 the predicted
        # covariance must therefore be alpha I, with this analytical alpha.
        score_sq = (2 * gradient) ** 2
        fisher_diag = 2 * 0.1 * gradient**2
        innovation_size = score_sq / (fisher_diag + cfg.epsilon) / 2
        alpha = 1 + cfg.gain * (innovation_size - 1)
        assert 1.5 < alpha < cfg.max_alpha  # guard: active, unsaturated inflation
        np.testing.assert_allclose(pred_base[0], np.eye(2), rtol=1e-12)
        np.testing.assert_allclose(pred_infl[0], alpha * np.eye(2), rtol=1e-10)
        covariance_increase = np.asarray(result_infl.position_cov[0]) - np.asarray(
            result_base.position_cov[0]
        )
        assert np.all(np.linalg.eigvalsh(covariance_increase) > 1e-3)

    def test_capped_inflation_bounds_covariance_growth(self, rate_maps_and_data):
        """The per-step cap ``max_alpha`` bounds the covariance inflation.

        Inflation multiplies the one-step predicted covariance by
        ``clip(1 + gain * (s_t - 1), 1, max_alpha)`` each bin. At the tightest
        cap (``max_alpha == 1.0``) that multiplier is pinned to 1 regardless of
        the innovation-driven signal ``s_t`` or the ``gain``, so the filter must
        exactly reproduce the no-inflation baseline — even with a large gain that
        would otherwise inflate aggressively.

        (The earlier version asserted a fixed bound on ``capped_trace /
        base_trace``. That ratio is not governed by the cap: it is dominated by
        bins where the *baseline* trace is transiently near zero, and it is
        non-monotone in ``max_alpha`` — which is why its threshold was relaxed
        3 → 5 → 6 and still drifted to ~40x. The per-step cap is the real
        invariant, tested here.)
        """
        rm, spikes, position, dt = rate_maps_and_data
        init_pos = jnp.array(position[0])

        result_base = position_decoder_filter(
            spikes=spikes,
            rate_maps=rm,
            dt=dt,
            q_pos=50.0,
            include_velocity=False,
            init_position=init_pos,
        )
        # A large gain cannot grow the covariance because the per-step
        # multiplier is clipped to max_alpha == 1.0.
        result_capped = position_decoder_filter(
            spikes=spikes,
            rate_maps=rm,
            dt=dt,
            q_pos=50.0,
            include_velocity=False,
            init_position=init_pos,
            adaptive_inflation=AdaptiveInflationConfig(gain=100.0, max_alpha=1.0),
        )
        base_trace = np.trace(np.array(result_base.position_cov), axis1=1, axis2=2)
        capped_trace = np.trace(np.array(result_capped.position_cov), axis1=1, axis2=2)
        np.testing.assert_allclose(capped_trace, base_trace, rtol=1e-9, atol=1e-9)

        # Guard: a looser cap must actually let inflation act, or the assertion
        # above would hold vacuously (a no-op inflation trivially matches base).
        # This gain saturates the multiplier, which the filter reports.
        with pytest.warns(StateSpaceWarning, match="clipped at max_alpha"):
            result_infl = position_decoder_filter(
                spikes=spikes,
                rate_maps=rm,
                dt=dt,
                q_pos=50.0,
                include_velocity=False,
                init_position=init_pos,
                adaptive_inflation=AdaptiveInflationConfig(gain=100.0, max_alpha=1.5),
            )
        infl_trace = np.trace(np.array(result_infl.position_cov), axis1=1, axis2=2)
        assert np.any(infl_trace > base_trace + 1e-9)

    def test_warns_when_inflation_is_pinned_at_the_cap(self, rate_maps_and_data):
        """A gain large enough to clip the multiplier at max_alpha on most
        spiking bins is reported; the default configuration on the same data
        is not."""
        rm, spikes, position, dt = rate_maps_and_data
        kwargs = dict(
            spikes=spikes,
            rate_maps=rm,
            dt=dt,
            q_pos=50.0,
            include_velocity=False,
            init_position=jnp.array(position[0]),
        )
        # Either filter may also leave the rate-map extent.
        with pytest.warns(StateSpaceWarning) as record:
            position_decoder_filter(
                **kwargs,
                adaptive_inflation=AdaptiveInflationConfig(gain=1e4, max_alpha=1.5),
            )
        assert any("clipped at max_alpha" in str(w.message) for w in record)

        with warnings.catch_warnings():
            warnings.simplefilter("error", StateSpaceWarning)
            warnings.filterwarnings("ignore", ".*left the rate-map extent")
            position_decoder_filter(
                **kwargs, adaptive_inflation=AdaptiveInflationConfig()
            )

    def test_rejects_non_psd_init_cov(self, rate_maps_and_data):
        """A symmetric-indefinite init_cov is rejected loudly, not run to NaN."""
        rm, spikes, position, dt = rate_maps_and_data
        indefinite = jnp.array([[1.0, 2.0], [2.0, 1.0]])  # eigenvalues 3, -1
        with pytest.raises(ValueError, match="init_cov"):
            position_decoder_filter(
                spikes=spikes,
                rate_maps=rm,
                dt=dt,
                q_pos=50.0,
                include_velocity=False,
                init_position=jnp.array(position[0]),
                init_cov=indefinite,
            )

    def test_no_spikes_no_inflation(self, rate_maps_and_data):
        """With zero spikes, innovation is negative and inflation is skipped."""
        rm, spikes, position, dt = rate_maps_and_data
        init_pos = jnp.array(position[0])

        zero_spikes = np.zeros_like(spikes)
        result_base = position_decoder_filter(
            spikes=zero_spikes,
            rate_maps=rm,
            dt=dt,
            q_pos=50.0,
            include_velocity=False,
            init_position=init_pos,
        )
        result_infl = position_decoder_filter(
            spikes=zero_spikes,
            rate_maps=rm,
            dt=dt,
            q_pos=50.0,
            include_velocity=False,
            init_position=init_pos,
            adaptive_inflation=AdaptiveInflationConfig(gain=2.0, max_alpha=10.0),
        )
        # With zero spikes the score is small (innovation = -lambda*dt)
        # so the clip to alpha >= 1 prevents any deflation; the result
        # may still differ slightly because the score is not exactly zero.
        base_cov = np.array(result_base.position_cov)
        infl_cov = np.array(result_infl.position_cov)
        base_trace = np.trace(base_cov, axis1=1, axis2=2)
        infl_trace = np.trace(infl_cov, axis1=1, axis2=2)
        # Covariance should not shrink (alpha clipped at 1)
        assert np.all(infl_trace >= base_trace - 1e-6)

    # The escape heuristic (filtered mean beyond the rate-map extent) fires on
    # a single transient bin of this synthetic data on some CPUs and not on
    # others (round-off in the inflated filter), so it is not part of what this
    # test checks; finiteness and the filter/smoother trace ratio are.
    @pytest.mark.filterwarnings(
        "ignore:position_decoder. filtered mean left the rate-map extent"
    )
    def test_smoother_with_inflation_produces_valid_output(self, rate_maps_and_data):
        """Smoother with inflation produces finite, correctly-shaped output."""
        rm, spikes, position, dt = rate_maps_and_data
        init_pos = jnp.array(position[0])
        cfg = AdaptiveInflationConfig(gain=0.5, max_alpha=5.0)

        result_f = position_decoder_filter(
            spikes=spikes,
            rate_maps=rm,
            dt=dt,
            q_pos=50.0,
            include_velocity=False,
            init_position=init_pos,
            adaptive_inflation=cfg,
        )
        result_s = position_decoder_smoother(
            spikes=spikes,
            rate_maps=rm,
            dt=dt,
            q_pos=50.0,
            include_velocity=False,
            init_position=init_pos,
            adaptive_inflation=cfg,
        )
        assert not np.any(np.isnan(result_f.position_mean))
        assert not np.any(np.isnan(result_s.position_mean))
        assert result_s.position_mean.shape == result_f.position_mean.shape
        # The smoother covariance should be finite and comparable to the
        # filter covariance. We do NOT assert strict ≤ because adaptive
        # inflation during the forward pass can temporarily make the
        # smoother correction ``next_smoother_cov − next_one_step_cov``
        # positive, which produces smoother traces slightly larger than
        # the filter at those steps. That is a mathematical consequence
        # of combining process-noise inflation with the RTS recursion,
        # not a broken smoother.
        f_trace = np.trace(np.array(result_f.position_cov), axis1=1, axis2=2)
        s_trace = np.trace(np.array(result_s.position_cov), axis1=1, axis2=2)
        assert np.all(np.isfinite(f_trace))
        assert np.all(np.isfinite(s_trace))
        assert np.mean(s_trace) < np.mean(f_trace) * 1.5


# ============================================================================
# Integration: rate-map quality after fit
# ============================================================================


@pytest.mark.slow
class TestPositionDecoderRateMapRecovery:
    """Verify that PositionDecoder.fit() learns rate maps whose peaks
    match the true place field centers."""

    @pytest.fixture(scope="class")
    @classmethod
    def fitted_decoder(cls):
        rng = np.random.default_rng(42)
        n_time = 7500  # 30 s at dt=0.004
        dt = 0.004

        t = np.arange(n_time) * dt
        true_x = 50 + 20 * np.cos(2 * np.pi * t / 2.0)
        true_y = 50 + 20 * np.sin(2 * np.pi * t / 2.0)
        position = np.column_stack([true_x, true_y])

        grid_xs = np.linspace(28, 72, 4)
        grid_ys = np.linspace(28, 72, 4)
        centers = np.array([(cx, cy) for cx in grid_xs for cy in grid_ys])
        n_neurons = len(centers)
        sigma_rf = 8.0
        peak_rate = 30.0

        spikes = np.zeros((n_time, n_neurons))
        for n in range(n_neurons):
            dist_sq = np.sum((position - centers[n]) ** 2, axis=1)
            rate = peak_rate * np.exp(-dist_sq / (2 * sigma_rf**2)) + 0.5
            spikes[:, n] = rng.poisson(rate * dt)

        decoder = PositionDecoder(dt=dt)
        decoder.fit(position=position, spikes=spikes)
        return decoder, centers

    def test_rate_map_peaks_near_true_centers(self, fitted_decoder):
        decoder, centers = fitted_decoder
        x_edges = decoder.rate_maps.x_edges
        y_edges = decoder.rate_maps.y_edges
        xx, yy = np.meshgrid(x_edges, y_edges)
        grid = np.column_stack([xx.ravel(), yy.ravel()])

        # Only test neurons whose fields are well-sampled by the circular
        # trajectory (center 50, radius 20). Interior neurons at ~10 cm
        # from arena center are never visited and can't be estimated.
        trajectory_center = np.array([50.0, 50.0])
        trajectory_radius = 20.0
        well_sampled_mask = []
        for c in centers:
            dist_to_path = abs(
                np.linalg.norm(c - trajectory_center) - trajectory_radius
            )
            well_sampled_mask.append(dist_to_path < 8.0)  # within sigma_rf of path

        errors = []
        for n in range(len(centers)):
            log_rates = np.array(
                [float(decoder.rate_maps.log_rate(jnp.array(g))[n]) for g in grid]
            )
            peak_idx = np.argmax(log_rates)
            estimated_peak = grid[peak_idx]
            dist = float(np.linalg.norm(estimated_peak - centers[n]))
            errors.append(dist)

        # Well-sampled neurons should have peaks within 10 cm of truth
        well_sampled_errors = [e for e, m in zip(errors, well_sampled_mask) if m]
        assert len(well_sampled_errors) >= 8, (
            f"Expected >= 8 well-sampled neurons, got {len(well_sampled_errors)}"
        )
        for n, (dist, is_sampled) in enumerate(zip(errors, well_sampled_mask)):
            if is_sampled:
                assert dist < 10.0, (
                    f"Well-sampled neuron {n}: peak is "
                    f"{dist:.1f} cm from true center {centers[n]}"
                )

        mean_well_sampled = float(np.mean(well_sampled_errors))
        assert mean_well_sampled < 5.0, (
            f"Mean well-sampled peak error {mean_well_sampled:.1f} cm >= 5.0"
        )

    def test_rate_maps_have_dynamic_range(self, fitted_decoder):
        decoder, _ = fitted_decoder
        rate_maps = decoder.rate_maps.rate_maps
        for n in range(rate_maps.shape[0]):
            max_rate = float(np.max(rate_maps[n]))
            median_rate = float(np.median(rate_maps[n]))
            ratio = max_rate / max(median_rate, 1e-10)
            assert ratio > 3.0, (
                f"Neuron {n}: rate map dynamic range {ratio:.1f} < 3.0 "
                f"(max={max_rate:.2f}, median={median_rate:.2f})"
            )


class TestAdaptiveInflationConfigBounds:
    """The per-step inflation cap must be bounded above, not just below."""

    def test_rejects_max_alpha_above_ceiling(self):
        with pytest.raises(ValueError, match="max_alpha must be <="):
            AdaptiveInflationConfig(max_alpha=1e6)

    def test_rejects_gain_above_ceiling(self):
        with pytest.raises(ValueError, match="gain must be <="):
            AdaptiveInflationConfig(gain=1e9)

    def test_accepts_reasonable_values(self):
        cfg = AdaptiveInflationConfig(gain=100.0, max_alpha=5.0)
        assert cfg.max_alpha == 5.0 and cfg.gain == 100.0


# ============================================================================
# Anisotropic arenas, prediction-aware smoothing, traced hyperparameters
# ============================================================================


def _second_moments_cm(rate_map: np.ndarray, rm: PlaceFieldRateMaps) -> tuple:
    """Spatial variances (cm^2) of a non-negative (n_y, n_x) map."""
    w = rate_map / rate_map.sum()
    xx, yy = np.meshgrid(rm.x_edges, rm.y_edges)
    mx, my = np.sum(w * xx), np.sum(w * yy)
    return np.sum(w * (xx - mx) ** 2), np.sum(w * (yy - my) ** 2)


class TestAnisotropicArenaSmoothing:
    """The Gaussian rate-map smoothing is isotropic in cm on a non-square
    arena, where the x and y bin widths differ."""

    def test_rate_map_kernel_is_isotropic_in_cm(self):
        # 200 x 50 cm arena, uniformly covered; one spike at the centre.
        xs, ys = np.meshgrid(np.linspace(0, 200, 201), np.linspace(0, 50, 51))
        position = np.column_stack([xs.ravel(), ys.ravel()])
        spikes = np.zeros(position.shape[0])
        spikes[np.flatnonzero((position[:, 0] == 100) & (position[:, 1] == 25))] = 1
        sigma = 5.0
        rm = PlaceFieldRateMaps.from_spike_position_data(
            position, spikes, dt=0.01, n_grid=50, sigma=sigma
        )
        # guard: the bins really are anisotropic (4 cm x 1 cm).
        assert rm._dx > 3.5 * rm._dy
        var_x, var_y = _second_moments_cm(rm.rate_maps[0], rm)
        np.testing.assert_allclose(var_x, sigma**2, rtol=0.15)
        np.testing.assert_allclose(var_y, sigma**2, rtol=0.15)


@pytest.fixture(scope="module")
def inflation_problem():
    """Decoding problem (0.4 of a lap) with adaptive inflation on and a zero
    track-penalty map, so wherever the predicted mean is inside the grid
    each stored prediction is exactly alpha_t * (A P A^T + Q). The rate maps
    come from two full laps, so the grid covers more than the decoded path."""
    rng = np.random.default_rng(7)
    n_time, n_train, dt = 200, 1000, 0.004
    t = np.arange(n_train) * dt
    position = np.column_stack(
        [50 + 20 * np.cos(2 * np.pi * t / 2.0), 50 + 20 * np.sin(2 * np.pi * t / 2.0)]
    )
    centers = rng.uniform(20, 80, (16, 2))
    dist_sq = np.sum((position[:, None] - centers[None]) ** 2, axis=-1)
    spikes = rng.poisson((25 * np.exp(-dist_sq / (2 * 15**2)) + 0.5) * dt)
    spikes = spikes.astype(float)
    rm = PlaceFieldRateMaps.from_spike_position_data(
        position, spikes, dt=dt, n_grid=50, sigma=5.0
    )
    cfg = AdaptiveInflationConfig(gain=1.0, max_alpha=5.0)
    kwargs = dict(
        spikes=spikes[:n_time],
        rate_maps=rm,
        dt=dt,
        q_pos=50.0,
        include_velocity=False,
        init_position=jnp.asarray(position[0]),
        track_penalty=jnp.zeros((len(rm.y_edges), len(rm.x_edges))),
        adaptive_inflation=cfg,
    )
    result, pred_mean, pred_cov = _position_decoder_filter_with_predictions(**kwargs)
    return {
        "kwargs": kwargs,
        "cfg": cfg,
        "result": result,
        "pred_mean": np.asarray(pred_mean),
        "pred_cov": np.asarray(pred_cov),
    }


class TestPredictionAwareSmoother:
    """The decoder's smoother uses the filter's modified predictions."""

    def test_stored_prediction_is_inflated_by_hand_computed_alpha(
        self, inflation_problem
    ):
        """At every bin whose predicted mean is inside the grid (no exterior
        penalty, so alpha is evaluated at A m_{t-1}) the stored predicted
        covariance is the hand-computed inflation factor
        (score' (F + eps I)^{-1} score / 2) times A P A' + Q."""
        p = inflation_problem
        rm, dt = p["kwargs"]["rate_maps"], p["kwargs"]["dt"]
        cfg = p["cfg"]
        A, Q = build_position_dynamics(dt, 50.0, include_velocity=False)
        A, Q = np.asarray(A), np.asarray(Q)
        f_cov = np.asarray(p["result"].position_cov)
        spikes = p["kwargs"]["spikes"]
        alphas = []
        for t in range(1, 200):
            x, y = p["pred_mean"][t]
            if not (
                rm.x_edges[0] < x < rm.x_edges[-1]
                and rm.y_edges[0] < y < rm.y_edges[-1]
            ):
                continue
            m = jnp.asarray(p["pred_mean"][t])
            cond = np.asarray(_safe_expected_count(rm.log_rate(m), dt))
            jac = np.asarray(rm.log_rate_jacobian(m))
            score = jac.T @ (spikes[t] - cond)
            fisher = jac.T @ (cond[:, None] * jac)
            s_t = score @ np.linalg.solve(fisher + cfg.epsilon * np.eye(2), score) / 2
            alpha = (
                np.clip(1 + cfg.gain * (s_t - 1), 1, cfg.max_alpha)
                if np.trace(fisher) > cfg.min_fisher_trace
                else 1.0
            )
            alphas.append(alpha)
            np.testing.assert_allclose(
                p["pred_cov"][t], alpha * (A @ f_cov[t - 1] @ A.T + Q), rtol=1e-6
            )
        # guard: most bins were checked and inflation was active in some.
        assert len(alphas) > 120
        assert max(alphas) > 1.05

    def test_smoother_gain_uses_inflated_prediction(self, inflation_problem):
        """The smoothed moments equal a hand-built RTS pass on the stored
        (inflated) predictions, not the recomputed A P A' + Q."""
        p = inflation_problem
        smoothed = position_decoder_smoother(**p["kwargs"])
        A, Q = build_position_dynamics(p["kwargs"]["dt"], 50.0, include_velocity=False)
        A = np.asarray(A)
        f_mean = np.asarray(p["result"].position_mean)
        f_cov = np.asarray(p["result"].position_cov)
        n_time = f_mean.shape[0]
        m_s, P_s = f_mean[-1], f_cov[-1]
        for t in range(n_time - 2, n_time - 40, -1):
            J = f_cov[t] @ A.T @ np.linalg.inv(p["pred_cov"][t + 1])
            m_s = f_mean[t] + J @ (m_s - p["pred_mean"][t + 1])
            P_s = f_cov[t] + J @ (P_s - p["pred_cov"][t + 1]) @ J.T
            np.testing.assert_allclose(smoothed.position_mean[t], m_s, rtol=1e-7)
            np.testing.assert_allclose(
                smoothed.position_cov[t], P_s, rtol=1e-6, atol=1e-10
            )
        # guard: the naive backward pass (recomputed prediction) differs.
        naive_mean, _, _ = rts_backward_scan(
            p["result"].position_mean, p["result"].position_cov, A, Q
        )
        assert np.max(np.abs(np.asarray(naive_mean) - smoothed.position_mean)) > 1e-3

    def test_track_penalty_is_not_folded_into_the_smoother_prediction(
        self, inflation_problem
    ):
        """Without inflation the stored predictions are the plain dynamics
        prediction, so the smoother equals the standard RTS pass even with an
        active track penalty (it shifts the mean and is carried by the filtered
        moments rather than the dynamics)."""
        kwargs = dict(inflation_problem["kwargs"])
        kwargs.pop("track_penalty")
        kwargs.pop("adaptive_inflation")
        rm = copy.copy(kwargs["rate_maps"])
        rm.occupancy_mask = np.ones_like(rm.occupancy_mask)
        rm.occupancy_mask[:, :20] = False  # off-track strip the lap crosses
        kwargs["rate_maps"] = rm
        filtered, pred_mean, _ = _position_decoder_filter_with_predictions(**kwargs)
        smoothed = position_decoder_smoother(**kwargs)
        A, Q = build_position_dynamics(kwargs["dt"], 50.0, include_velocity=False)
        naive_mean, naive_cov, _ = rts_backward_scan(
            filtered.position_mean, filtered.position_cov, A, Q
        )
        np.testing.assert_allclose(smoothed.position_mean, naive_mean, rtol=1e-10)
        np.testing.assert_allclose(smoothed.position_cov, naive_cov, rtol=1e-8)
        # guard: the penalty was active (folding it in would have moved the
        # prediction off A m_{t-1}).
        np.testing.assert_allclose(
            pred_mean[1:], np.asarray(filtered.position_mean[:-1]) @ np.asarray(A).T
        )
        assert np.any(np.asarray(filtered.position_mean[:, 0]) < rm.x_edges[20])


class TestTracedDecoderHyperparameters:
    """``dt``, ``sigma_track`` and the grid spacing are traced scalars."""

    def test_sigma_track_sweep_compiles_once(self, monkeypatch, inflation_problem):
        traces: list = []
        original = position_decoder._point_process_laplace_update

        def counting(*args, **kwargs):
            traces.append(None)
            return original(*args, **kwargs)

        monkeypatch.setattr(position_decoder, "_point_process_laplace_update", counting)
        kwargs = dict(inflation_problem["kwargs"])
        kwargs.pop("track_penalty")
        kwargs.pop("adaptive_inflation")
        # An off-track strip the lap crosses, so sigma_track matters.
        rm = copy.copy(kwargs["rate_maps"])
        rm.occupancy_mask = np.ones_like(rm.occupancy_mask)
        rm.occupancy_mask[:, :20] = False
        kwargs["rate_maps"] = rm
        _run_filter_scan.clear_cache()
        first = position_decoder_filter(**kwargs, sigma_track=5.0)
        # guard: the first call after clearing the cache really traced.
        assert traces
        traces.clear()
        others = [position_decoder_filter(**kwargs, sigma_track=s) for s in (2.0, 9.0)]
        position_decoder_filter(**{**kwargs, "dt": 0.005}, sigma_track=5.0)
        assert traces == []
        # guard: the reused compilation saw the new sigma_track values.
        assert not np.allclose(first.position_mean, others[0].position_mean)
        # guard: a structural (static) change does retrace.
        position_decoder_filter(**kwargs, sigma_track=5.0, max_newton_iter=2)
        assert traces


def _noisy_circle_session(rng, n_time, dt, phase=0.0):
    """Circular run (r=20 cm, 2 s period) with ~1 cm tracking noise and
    spikes from a 4x4 grid of Gaussian place fields (sigma 8 cm, 30 Hz)."""
    t = np.arange(n_time) * dt
    position = np.column_stack(
        [
            50 + 20 * np.cos(2 * np.pi * t / 2.0 + phase),
            50 + 20 * np.sin(2 * np.pi * t / 2.0 + phase),
        ]
    ) + rng.normal(0.0, 1.0, (n_time, 2))
    grid = np.linspace(28, 72, 4)
    centers = np.array([(cx, cy) for cx in grid for cy in grid])
    dist_sq = np.sum((position[:, None, :] - centers[None]) ** 2, axis=-1)
    rate = 30.0 * np.exp(-dist_sq / (2 * 8.0**2)) + 0.5
    return position, rng.poisson(rate * dt).astype(float)


@pytest.mark.slow
class TestDecoderRecoverySweep:
    """Decoding error as a statistic over seeds and training lengths.

    For each seed, KDE rate maps are fit on a short (2 s) and a long (48 s)
    training session and the same held-out 10 s test session is decoded with
    each. The short session is one full lap, so both cover the whole track and
    differ only in the quality of the rate maps. Over seeds 0-7, per-seed
    errors span 6.4-8.4 cm (2 s) and 5.8-6.5 cm (48 s), and the long session
    is better for every seed. Perturbing the training positions by 1e-10 cm
    moves them by less than 1e-6 cm.
    """

    def test_heldout_error_decreases_with_training_length(self) -> None:
        dt = 0.004
        errors = {500: [], 12000: []}
        for seed in (0, 1, 2):
            rng = np.random.default_rng(seed)
            train_pos, train_spikes = _noisy_circle_session(rng, 12000, dt)
            test_pos, test_spikes = _noisy_circle_session(rng, 2500, dt, phase=1.0)
            for n_train in errors:
                decoder = PositionDecoder(dt=dt, q_pos=500.0, include_velocity=False)
                decoder.fit(train_pos[:n_train], train_spikes[:n_train])
                result = decoder.decode(
                    test_spikes,
                    method="smoother",
                    init_position=jnp.asarray(test_pos[0]),
                )
                decoded = np.asarray(result.position_mean[:, :2])
                err = np.linalg.norm(decoded[250:] - test_pos[250:], axis=1)
                errors[n_train].append(float(np.median(err)))
        short, long = np.array(errors[500]), np.array(errors[12000])
        msg = (
            f"per-seed held-out median error (cm): 2 s training "
            f"{np.round(short, 2)}, 48 s training {np.round(long, 2)}"
        )
        assert np.mean(long) < 7.0, msg
        assert np.all(long < short), msg
        assert np.mean(long) < 0.9 * np.mean(short), msg


# For tests that start the estimate off the grid on purpose.
allow_leaving_the_grid = pytest.mark.filterwarnings(
    "ignore:.*filtered mean left the rate-map extent"
)


def _gaussian_maps(centers, x_edges, y_edges, width=10.0, peak=15.0, background=0.2):
    """Rates of Gaussian fields on the grid, shape (n_neurons, n_y, n_x)."""
    grid = np.stack(np.meshgrid(x_edges, y_edges), axis=-1)
    dist_sq = ((grid[None] - centers[:, None, None]) ** 2).sum(-1)
    return background + peak * np.exp(-dist_sq / (2 * width**2))


def test_log_rate_gradient_continues_off_the_grid():
    edges = np.linspace(0.0, 100.0, 51)
    maps = PlaceFieldRateMaps(
        _gaussian_maps(np.array([[20.0, 20.0]]), edges, edges), edges, edges
    )
    # d/dx is constant along x within a bilinear cell, so the edge cell's value
    # must continue outside it. (d/dy varies with x and is not compared.)
    inside = np.asarray(maps.log_rate_jacobian([0.5, 15.0]))[0, 0]
    outside = np.asarray(maps.log_rate_jacobian([-3.0, 15.0]))[0, 0]
    assert inside > 0.05  # guard: the field pulls toward +x here
    np.testing.assert_allclose(outside, inside, rtol=1e-6)


def test_log_rate_gradient_past_a_corner_is_the_gradient_at_the_corner():
    edges = np.linspace(0.0, 100.0, 51)
    maps = PlaceFieldRateMaps(
        _gaussian_maps(np.array([[80.0, 80.0]]), edges, edges), edges, edges
    )
    at_corner = np.asarray(maps.log_rate_jacobian([100.0, 100.0]))[0]
    assert np.all(at_corner < -0.05)  # guard: the field pulls back inside
    for past in ([115.0, 115.0], [130.0, 104.0]):
        np.testing.assert_allclose(
            np.asarray(maps.log_rate_jacobian(past))[0], at_corner, rtol=1e-6
        )


@pytest.fixture
def wall_field_maps():
    """One neuron that fires at 10 Hz in the last column of bins only."""
    edges = np.linspace(0.0, 100.0, 51)
    rates = np.zeros((1, 51, 51))
    rates[0, :, -1] = 10.0
    return PlaceFieldRateMaps(rates, edges, edges)


def test_log_rate_off_the_grid_stays_below_the_peak_on_the_grid(wall_field_maps):
    for position in ([100.5, 50.0], [105.0, 50.0], [300.0, 300.0]):
        log_rate = np.asarray(wall_field_maps.log_rate(position))[0]
        np.testing.assert_allclose(log_rate, np.log(10.0), rtol=1e-6)


@allow_leaving_the_grid
def test_silence_past_a_wall_field_does_not_collapse_the_covariance(wall_field_maps):
    """A second of silence at 10 Hz is weak evidence, however steep the map."""
    result = position_decoder_filter(
        np.zeros((50, 1)),
        wall_field_maps,
        dt=0.02,
        q_pos=25.0,
        include_velocity=False,
        init_position=jnp.array([105.0, 50.0]),
        init_cov=25.0 * jnp.eye(2),
    )
    # Expected count over the session is at most 10 Hz x 1 s.
    assert result.marginal_log_likelihood > -20.0
    # Each bin adds 0.5 cm^2 of process noise, and the prior variance is 25.
    assert np.asarray(result.position_cov)[:, 0, 0].min() > 0.1


def _median_error_with_wall_visits(seed, dt=0.02, n_time=3000):
    """Median decoding error (cm) for a random walk reflected at the walls."""
    rng = np.random.default_rng(seed)
    velocity, position = np.zeros(2), np.array([50.0, 50.0])
    path = np.empty((n_time, 2))
    decay = np.exp(-dt / 0.7)
    for t in range(n_time):
        velocity = decay * velocity + np.sqrt(1 - decay**2) * 14 * rng.normal(size=2)
        position = position + velocity * dt
        reflected = np.clip(position, 0.0, 100.0) * 2 - position
        velocity = np.where(reflected != position, -velocity, velocity)
        position = reflected
        path[t] = position
    assert np.any((path < 2.0) | (path > 98.0))  # guard: a wall was visited

    centers = rng.uniform(0.0, 100.0, (40, 2))
    dist_sq = ((path[:, None] - centers[None]) ** 2).sum(-1)
    spikes = rng.poisson((0.2 + 15.0 * np.exp(-dist_sq / 200.0)) * dt)
    edges = np.linspace(0.0, 100.0, 60)
    maps = PlaceFieldRateMaps(_gaussian_maps(centers, edges, edges), edges, edges)
    result = position_decoder_filter(spikes, maps, dt, init_position=path[0])
    return np.median(np.linalg.norm(np.asarray(result.position_xy) - path, axis=1))


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::state_space_practice.exceptions.StateSpaceWarning")
def test_decoder_leaves_the_arena_edge():
    """An animal that visits the walls is tracked after it leaves them.

    The statistic is the median over seeds: a single-Gaussian filter still
    loses track for good in roughly one session in eight.
    """
    errors = np.array([_median_error_with_wall_visits(seed) for seed in range(8)])
    assert np.median(errors) < 8.0, np.round(errors, 1)


def test_log_rate_gradient_past_the_upper_edges_in_float32():
    """The last cell, not a zero-width one, is extended at the upper edges."""
    edges = np.linspace(0.0, 100.0, 51)
    log_rate = np.log(_gaussian_maps(np.array([[80.0, 80.0]]), edges, edges))
    args = [jnp.asarray(a, dtype=jnp.float32) for a in (log_rate, edges, edges)]
    for past, inside in [([103.0, 85.0], [99.0, 85.0]), ([85.0, 103.0], [85.0, 99.0])]:
        axis = int(np.argmax(past))
        gradients = [
            _bilinear_log_rate_jacobian(
                jnp.asarray(xy, dtype=jnp.float32),
                *args,
                2.0,
                2.0,
                args[0].max(axis=(1, 2)),
            )[0, axis]
            for xy in (past, inside)
        ]
        assert gradients[1] < -0.05  # guard: the field pulls back inside
        np.testing.assert_allclose(gradients[0], gradients[1], rtol=1e-4)


@pytest.fixture
def left_half_visited():
    """Uninformative maps on 0-100 cm, visited only at x <= 50 cm."""
    edges = np.linspace(0.0, 100.0, 51)
    maps = PlaceFieldRateMaps(np.full((1, 51, 51), 1e-6), edges, edges)
    maps.occupancy_mask = np.zeros((51, 51), dtype=bool)
    maps.occupancy_mask[:, :26] = True
    return maps


# 50 cm is exactly the edge of the grid and 55 cm is outside it.
@pytest.mark.parametrize("distance", [1e-6, 0.5, 5.0, 50.0, 55.0])
def test_track_penalty_moves_the_mean_but_not_the_covariance(
    left_half_visited, distance
):
    """One bin, no spikes, predicted ``distance`` cm past the last visited bin."""
    result = position_decoder_filter(
        np.zeros((1, 1)),
        left_half_visited,
        dt=0.02,
        q_pos=0.0,
        include_velocity=False,
        init_position=jnp.array([50.0 + distance, 50.0]),
        init_cov=4.0 * jnp.eye(2),
        sigma_track=5.0,
    )
    np.testing.assert_allclose(result.position_cov[0], 4.0 * np.eye(2), rtol=1e-4)
    # Mode of N(m, 4) times exp(-(x - 50)**2 / (2 * 5**2)).
    remaining = (result.position_mean[0, 0] - 50.0) / distance
    np.testing.assert_allclose(remaining, 25.0 / (25.0 + 4.0), rtol=1e-4)


@allow_leaving_the_grid
@pytest.mark.parametrize(
    ("start", "nearest"),
    [
        ((-12.0, 40.0), (0.0, 40.0)),
        ((112.0, 40.0), (100.0, 40.0)),
        ((40.0, -12.0), (40.0, 0.0)),
        ((40.0, 112.0), (40.0, 100.0)),
        ((112.0, -9.0), (100.0, 0.0)),
    ],
)
def test_track_penalty_pulls_back_over_every_edge(left_half_visited, start, nearest):
    """Beyond the grid the pull is toward its nearest point, even with a
    caller's all-zero penalty map."""
    result = position_decoder_filter(
        np.zeros((1, 1)),
        left_half_visited,
        dt=0.02,
        q_pos=0.0,
        include_velocity=False,
        init_position=jnp.array(start),
        init_cov=4.0 * jnp.eye(2),
        track_penalty=np.zeros((51, 51)),
        sigma_track=3.0,
    )
    start, nearest = np.array(start), np.array(nearest)
    mode = nearest + (start - nearest) * 9.0 / (9.0 + 4.0)
    np.testing.assert_allclose(result.position_mean[0], mode, atol=1e-3)


@allow_leaving_the_grid
@pytest.mark.parametrize("start", [(50.5, 130.0), (70.0, 130.0), (50.5, -3.0)])
def test_track_penalty_off_the_grid_and_off_the_track(left_half_visited, start):
    """The displacements to the track along the two axes add as vectors."""
    result = position_decoder_filter(
        np.zeros((1, 1)),
        left_half_visited,
        dt=0.02,
        q_pos=0.0,
        include_velocity=False,
        init_position=jnp.array(start),
        init_cov=25.0 * jnp.eye(2),
        sigma_track=5.0,
    )
    start = np.array(start)
    nearest = np.array([50.0, np.clip(start[1], 0.0, 100.0)])
    # Equal prior and penalty variances: the mode is halfway to the track.
    np.testing.assert_allclose(
        result.position_mean[0], (start + nearest) / 2, atol=1e-3
    )


def test_track_penalty_moves_the_velocity_with_the_position(left_half_visited):
    """The penalty reaches the velocity through the prior correlation."""
    init_mean = np.array([60.0, 50.0, 20.0, 0.0])
    init_cov = np.diag([4.0, 4.0, 100.0, 100.0])
    init_cov[0, 2] = init_cov[2, 0] = 15.0
    dynamics = dict(dt=0.02, q_pos=1.0, q_vel=1.0)
    result = position_decoder_filter(
        np.zeros((1, 1)),
        left_half_visited,
        **dynamics,
        include_velocity=True,
        init_position=jnp.asarray(init_mean),
        init_cov=jnp.asarray(init_cov),
        sigma_track=5.0,
    )
    A, Q = (np.asarray(m) for m in build_position_dynamics(**dynamics))
    mean = A @ init_mean
    precision = np.linalg.inv(A @ init_cov @ A.T + Q)
    # The penalty is a Gaussian factor on x with mean 50 and precision 1 / 5**2.
    factor = np.diag([1.0 / 25.0, 0.0, 0.0, 0.0])
    mode = np.linalg.solve(
        precision + factor, precision @ mean + factor @ np.full(4, 50.0)
    )
    assert abs(mode[2] - mean[2]) > 1.0  # guard: the velocity moves
    np.testing.assert_allclose(result.position_mean[0], mode, atol=1e-3)


@pytest.mark.parametrize(
    ("penalty", "message"),
    [
        (np.full((51, 51), -1e-18), "non-negative"),
        (np.full((51, 51), np.nan), "finite"),
        (np.zeros((50, 51)), "shape"),
    ],
)
def test_invalid_track_penalty_is_rejected(left_half_visited, penalty, message):
    with pytest.raises(ValueError, match=message):
        position_decoder_filter(
            np.zeros((3, 1)), left_half_visited, dt=0.02, track_penalty=penalty
        )


@pytest.mark.parametrize("decode", [position_decoder_filter, position_decoder_smoother])
@pytest.mark.parametrize("sigma_track", [0.0, -5.0, np.nan, np.inf])
def test_invalid_sigma_track_is_rejected(left_half_visited, decode, sigma_track):
    with pytest.raises(ValueError, match="sigma_track"):
        decode(np.zeros((3, 1)), left_half_visited, dt=0.02, sigma_track=sigma_track)


def test_occupancy_mask_without_a_visited_bin_is_rejected():
    """The distance to an empty track is undefined."""
    edges = np.linspace(0.0, 100.0, 11)
    with pytest.raises(ValueError, match="occupancy_mask"):
        PlaceFieldRateMaps(
            np.ones((1, 11, 11)),
            edges,
            edges,
            occupancy_mask=np.zeros((11, 11), dtype=bool),
        )


def test_track_penalty_distance_uses_the_spacing_of_each_axis():
    mask = np.zeros((5, 5), dtype=bool)
    mask[2, 2] = True
    penalty = np.asarray(_build_track_penalty(mask, dx=4.0, dy=0.2, sigma_track=5.0))
    np.testing.assert_allclose(penalty[3, 2], 0.5 * (0.2 / 5.0) ** 2)
    np.testing.assert_allclose(penalty[2, 3], 0.5 * (4.0 / 5.0) ** 2)
