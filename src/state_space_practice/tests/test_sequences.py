"""Neutral mask/sequence contracts: interior states, trailing padding and scaling."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from state_space_practice.sequences import (
    canonicalize_sequences,
    n_observed_bins,
    pad_sequences,
    sequence_lengths,
    transition_weights,
)
from state_space_practice.utils import validate_observation_mask


def test_shared_mask_helpers():
    mask = jax.jit(lambda x: validate_observation_mask(x, n_time=3, n_obs=2))(
        jnp.array([True, False, True])
    )
    assert_array_equal(mask, [[True, True], [False, False], [True, True]])
    with pytest.raises(ValueError, match="boolean"):
        validate_observation_mask([1, 0, 1], n_time=3, n_obs=2)
    y, m = pad_sequences(
        [np.ones((4, 2)), np.ones((2, 2))],
        [np.array([True, False, True, False]), np.ones(2, bool)],
    )
    assert_array_equal(sequence_lengths(m), [3, 2])
    assert_array_equal(transition_weights(m), [[1, 1, 0], [1, 0, 0]])
    assert_array_equal(y[1, 2:], 0)
    with pytest.raises(ValueError, match="no observed"):
        canonicalize_sequences(y, jnp.zeros(m.shape, bool), n_obs=2)


def test_observed_bins_exclude_missing_entries_and_padding():
    assert n_observed_bins(np.array([True, False, True]), 3) == 2
    mask = np.array(
        [
            [[True, False], [False, False], [True, True]],
            [[True, True], [False, False], [False, False]],
        ]
    )
    assert n_observed_bins(mask, 6) == 3
    assert_array_equal(sequence_lengths(mask), [3, 1])


def test_observed_bins_disambiguate_whole_bin_and_per_entry_axes():
    mask = np.array([[True, False, True], [True, True, False]])
    assert n_observed_bins(mask, 6, batched=True) == 4
    assert n_observed_bins(np.repeat(mask[:, :, None], 2, axis=2), 6) == 4
    # The identical 2-D values can instead be two bins and three neurons.
    assert n_observed_bins(mask, 2, batched=False) == 2
    assert n_observed_bins(None, 6, batched=True) == 6
    with pytest.raises(ValueError, match="axes"):
        n_observed_bins(np.array([True]), 1, batched=True)
    with pytest.raises(ValueError, match="axes"):
        n_observed_bins(np.ones((1, 1, 1, 1), bool), 1)
