"""Shared held-out comparison steps: start selection, fold scores, contrasts."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import poisson

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_comparison import ComparisonVisits
from state_space_practice.multi_map_gain_grid import GainGridReference
from state_space_practice.multi_map_held_out import (
    best_static_fit,
    even_odd_panels,
    paired_contrast,
    panel_score,
)
from state_space_practice.tests.test_multi_map_field_uncertainty import (
    _runtime_reference,
    tiny_data,
)


def test_even_odd_panels_are_disjoint_complementary_folds():
    folds = even_odd_panels(5)
    assert folds == (((0, 2, 4), (1, 3)), ((1, 3), (0, 2, 4)))


def test_panel_score_sums_both_folds():
    reference, query = _runtime_reference(2, 0.3)
    masks = tuple(np.ones(m.shape, bool) for m in query.masks)
    score = panel_score(reference, query, masks)
    folds = [
        reference.predict_frozen_fields(query, a, b, target_masks=masks)
        for a, b in even_odd_panels(2)
    ]
    assert_allclose(score.log_likelihood, sum(f.log_likelihood for f in folds))
    assert score.entries == sum(f.observed_target_entries for f in folds) == 14
    assert score.converged
    assert_allclose(score.nats_per_entry, score.log_likelihood / 14)


def test_best_static_fit_keeps_best_objective_and_records_failed_starts(monkeypatch):
    data = tiny_data()
    train = ComparisonVisits(
        tuple(np.tile(z, (10, 1)) for z in data.design),
        tuple(np.tile(y, (10, 1)) for y in data.counts),
        tuple(np.tile(m, (10, 1)) for m in data.masks),
        data.dt,
        data.clocks,
    )
    fit = MultiMapPlaceFieldModel.fit

    def fail_seed_one(self, *args, **kwargs):
        if self.seed == 1:
            raise FloatingPointError("diverged")
        return fit(self, *args, **kwargs)

    monkeypatch.setattr(MultiMapPlaceFieldModel, "fit", fail_seed_one)
    model, attempts = best_static_fit(
        train, 1, np.eye(1), starts=(0, 1, 2), init_windows=(5, 20)
    )
    assert model is not None
    assert [(a["window"], a["start"]) for a in attempts] == [
        (w, s) for w in (5, 20) for s in (0, 1, 2)
    ]
    assert attempts[1]["error"] == "FloatingPointError: diverged"
    objectives = [a["objective"] for a in attempts if "objective" in a]
    x, y, mask = train.dense_fit_inputs()
    w = np.asarray(model.weights_)
    assert_allclose(
        float(model.score(x, y, obs_mask=mask)) - 0.5 * float(np.sum(w**2)),
        max(objectives),
    )

    monkeypatch.setattr(
        MultiMapPlaceFieldModel,
        "fit",
        lambda self, *a, **k: (_ for _ in ()).throw(ValueError("no data")),
    )
    model, attempts = best_static_fit(train, 1, np.eye(1), starts=(0,))
    assert model is None and "ValueError" in attempts[0]["error"]


def test_paired_contrast_reports_mean_t_interval_and_sign_fraction():
    result = paired_contrast(np.array([1.0, 2.0, 3.0, -1.0]))
    assert result["mean"] == pytest.approx(1.25)
    # t(0.975, 3) * sd / sqrt(4) with sd = 1.7078
    assert result["ci95_half_width"] == pytest.approx(3.182446 * 1.707825 / 2, rel=1e-5)
    assert result["fraction_positive"] == 0.75
    assert np.isnan(paired_contrast(np.array([0.5]))["ci95_half_width"])


def test_panel_score_uses_only_supported_targets():
    reference, query = _runtime_reference(1, 0.0)
    full = tuple(np.ones(m.shape, bool) for m in query.masks)
    partial = tuple(
        np.r_[[[True, True]], np.zeros((len(m) - 1, 2), bool)] for m in query.masks
    )
    assert panel_score(reference, query, partial).entries == 4
    assert panel_score(reference, query, full).entries == 14


def test_panel_score_sums_population_rate_folds():
    data = tiny_data()
    model = MultiMapPlaceFieldModel.from_parameters(
        np.full((2, 1, 1), np.log(2.0)), np.ones((1, 1)), np.ones(1), data.dt
    )
    reference = GainGridReference.fit(data, model, precision=np.eye(1))
    masks = tuple(np.ones(m.shape, bool) for m in data.masks)
    score = panel_score(reference, data, masks)
    folds = [
        reference.predict(data, a, b, target_masks=masks) for a, b in even_odd_panels(2)
    ]
    assert_allclose(score.log_likelihood, sum(f.log_likelihood for f in folds))
    assert score.entries == 14
    assert score.converged == reference.converged
    # Integrating the rate path differs from fixed-rate scoring.
    fixed = sum(
        np.sum(poisson.logpmf(y[:, b], data.dt * 2.0))
        for y in data.counts
        for b in (0, 1)
    )
    assert abs(score.log_likelihood - fixed) > 1e-6
