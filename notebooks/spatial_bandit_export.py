"""Export spatial-bandit run epochs to binned arrays for multi-map comparisons.

Reads cached session pickles produced by the ``continuum-swr-replay`` loaders
(position, track graph, sorted hippocampal spike times, ripple times, trials)
and writes one NPZ per epoch with, per 200 ms bin: head position, linearized
track position and segment, travel heading and speed from head velocity,
spike counts per hippocampal unit, ripple overlap and trial number. Run it in
an environment that can unpickle those sessions (pandas, networkx):

    python notebooks/spatial_bandit_export.py SESSIONS_DIR OUT_DIR [--bin 0.2]
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np


def export(path: Path, out: Path, bin_width: float) -> None:
    with path.open("rb") as handle:
        session = pickle.load(handle)
    position = session["position_info"]
    time = position.index.to_numpy(float)
    edges = np.arange(time[0], time[-1], bin_width)
    index = np.clip(np.searchsorted(time, edges + bin_width / 2), 0, len(time) - 1)
    which = np.digitize(time, edges) - 1
    valid = (which >= 0) & (which < len(edges))

    def bin_mean(values: np.ndarray) -> np.ndarray:
        total = np.bincount(which[valid], values[valid], minlength=len(edges))
        count = np.bincount(which[valid], minlength=len(edges))
        return total / np.maximum(count, 1)

    vx = bin_mean(position["head_velocity_x"].to_numpy(float))
    vy = bin_mean(position["head_velocity_y"].to_numpy(float))
    speed = bin_mean(position["head_speed"].to_numpy(float))
    hpc = session["spike_times"]["HPC"]
    counts = np.stack(
        [np.histogram(s, np.r_[edges, edges[-1] + bin_width])[0] for s in hpc], axis=1
    )
    ripples = session["ripple_times"].to_numpy(float)
    start, stop = edges, edges + bin_width
    ripple = np.zeros(len(edges), bool)
    for begin, end in ripples:
        ripple |= (start < end) & (stop > begin)
    trials = session["trials"]
    trial = np.searchsorted(trials["start_time"].to_numpy(float), start, "right")
    graph = session["track_graph"]
    nodes = np.array([graph.nodes[n]["pos"] for n in sorted(graph.nodes)], float)
    edge_order = np.array(session["linear_edge_order"], int)
    distance = np.array([graph.edges[tuple(e)]["distance"] for e in edge_order], float)
    np.savez_compressed(
        out / f"{path.stem}.npz",
        bin_start=start,
        bin_width=bin_width,
        head_x=position["head_position_x"].to_numpy(float)[index],
        head_y=position["head_position_y"].to_numpy(float)[index],
        linear_position=position["linear_position"].to_numpy(float)[index],
        track_segment_id=position["track_segment_id"].to_numpy(int)[index],
        heading=np.arctan2(vy, vx),
        speed=speed,
        counts=counts.astype(np.int32),
        ripple=ripple,
        trial=trial,
        trial_start=trials["start_time"].to_numpy(float),
        node_position=nodes,
        edge_order=edge_order,
        edge_distance=distance,
        edge_spacing=float(session["linear_edge_spacing"]),
    )
    print(path.stem, counts.shape, int(ripple.sum()), len(trials), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sessions", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--bin", type=float, default=0.2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for path in sorted(args.sessions.glob("*_sortedHPC.pkl")):
        export(path, args.out, args.bin)


if __name__ == "__main__":
    main()
