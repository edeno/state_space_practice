"""Full simulator replay and geometry controls, before any inference comparison."""

import numpy as np
from numpy.testing import assert_array_equal

from state_space_practice.simulate.physical_chronic import PhysicalChronicRecording


def test_time_cell_visit_rank_prefix_and_restart_parity():
    kwargs = dict(n_neurons=7, n_grid=100, n_basis=16, lengths=(121, 83), seed=2290)
    reader = PhysicalChronicRecording(**kwargs)
    whole = reader.read_counts(0, 0, 121, slice(None))
    time = np.concatenate(
        [
            reader.read_counts(0, a, min(a + 23, 121), slice(None)).counts
            for a in range(0, 121, 23)
        ]
    )
    cells = np.concatenate(
        [
            reader.read_counts(0, 0, 121, slice(a, min(a + 2, 7))).counts
            for a in range(0, 7, 2)
        ],
        axis=1,
    )
    assert_array_equal(whole.counts, time)
    assert_array_equal(whole.counts, cells)
    restart = PhysicalChronicRecording(**kwargs)
    assert_array_equal(whole, restart.read_counts(0, 0, 121, slice(None)))
    longer = PhysicalChronicRecording(
        **(kwargs | dict(n_neurons=10, n_basis=31, lengths=(121, 83, 55)))
    )
    assert_array_equal(whole, longer.read_counts(0, 0, 121, slice(0, 7)))
    assert_array_equal(
        reader.read_counts(1, 0, 83, slice(None)),
        longer.read_counts(1, 0, 83, slice(0, 7)),
    )


def test_wall_and_disconnected_geometry_are_physical():
    reader = PhysicalChronicRecording(n_grid=100, n_basis=16, lengths=(200,))
    a = int(
        np.flatnonzero(reader.node_edge == 0)[
            len(np.flatnonzero(reader.node_edge == 0)) // 2
        ]
    )
    b = int(
        np.flatnonzero(reader.node_edge == 2)[
            len(np.flatnonzero(reader.node_edge == 2)) // 2
        ]
    )
    c = int(np.flatnonzero(reader.node_edge == 12)[0])
    assert np.linalg.norm(reader.grid_position[a] - reader.grid_position[b]) < 15
    assert reader._distances(np.array([a]), np.array([b]))[0, 0] > 40
    assert np.isinf(reader._distances(np.array([a]), np.array([c]))[0, 0])
    assert not np.isin(
        reader.read_indices(0, 0, 200) % reader.n_grid,
        np.flatnonzero(reader.node_edge == 12),
    ).any()


def test_export_has_identical_natural_tracking_gaps(tmp_path):
    from state_space_practice.recordings import NpyRecording

    reader = PhysicalChronicRecording(
        n_neurons=3, n_basis=16, n_grid=100, lengths=(240,), dropout=False
    )
    reader.export(tmp_path / "recording", chunk_size=37, neuron_batch_size=2)
    disk = NpyRecording(tmp_path / "recording" / "recording.json")
    assert_array_equal(
        reader.read_counts(0, 0, 240, slice(None)),
        disk.read_counts(0, 0, 240, slice(None)),
    )


def test_all_mechanisms_preserve_chunks_and_physical_drift_stays_connected():
    for mechanism in (
        "stationary",
        "return",
        "drift",
        "local",
        "mixed",
        "registration_null",
    ):
        reader = PhysicalChronicRecording(
            n_neurons=13,
            n_basis=16,
            n_grid=100,
            lengths=(130,) * 6,
            mechanism=mechanism,
            day_gap=5,
            noisy=True,
        )
        whole = reader.read_counts(5, 0, 130, slice(None))
        counts = np.concatenate(
            [
                reader.read_counts(5, t, min(t + 17, 130), slice(None)).counts
                for t in range(0, 130, 17)
            ]
        )
        cells = np.concatenate(
            [
                reader.read_counts(5, 0, 130, slice(n, min(n + 3, 13))).counts
                for n in range(0, 13, 3)
            ],
            axis=1,
        )
        assert_array_equal(whole.counts, counts)
        assert_array_equal(whole.counts, cells)
        assert np.isfinite(
            reader._distances(reader.centers[:, 0], reader.centers[:, 0]).diagonal()
        ).all()


def test_realized_drift_centers_move_geodesically_without_component_teleports():
    reader = PhysicalChronicRecording(
        n_neurons=1000,
        n_grid=1000,
        n_basis=16,
        lengths=(20, 20),
        mechanism="drift",
        day_gap=5,
        drift_cm_per_day=1,
    )
    units = np.arange(reader.n_neurons)
    start = reader._realized_centers(0, 0, units)
    end = reader._realized_centers(1, 0, units)
    assert_array_equal(reader.node_edge[start], reader.node_edge[end])
    motion = reader._distances(start, end).diagonal()
    assert np.isfinite(motion).all() and motion.max() < 6.5
