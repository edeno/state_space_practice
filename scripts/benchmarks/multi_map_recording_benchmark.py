# ruff: noqa: E402
"""Full streamed fixed-K fit/held-out score; generation, compile and resources separate.

Run one case per process with CUDA_VISIBLE_DEVICES and preallocation explicitly
configured. A 24 GB allocator budget on an A100 is not physical 24 GB throughput.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import resource
import subprocess
import threading
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from state_space_practice import MultiMapPlaceFieldModel  # noqa: E402
from state_space_practice.multi_map_place_field import (
    per_map_log_likelihoods,  # noqa: E402
)
from state_space_practice.recordings import NpyRecording, VisitSubset  # noqa: E402
from state_space_practice.simulate.chronic_multi_map import (
    ChronicMultiMapRecording,  # noqa: E402
)
from state_space_practice.streaming_fit import (  # noqa: E402
    _solve_aggregated_fields,
    _window_projection,
)  # noqa: E402
from state_space_practice.streaming_hmm import (  # noqa: E402
    backward_chunk,
    forward_chunk,
    parallel_backward_chunk,
    parallel_forward_chunk,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-neurons", type=int, default=16)
    parser.add_argument("--n-basis", type=int, default=8)
    parser.add_argument("--n-grid", type=int, default=64)
    parser.add_argument("--n-maps", type=int, default=2)
    parser.add_argument("--hours", type=float, default=0.01)
    parser.add_argument("--visits", type=int, default=1)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--neuron-batch-size", type=int, default=16)
    parser.add_argument("--max-iter", type=int, default=30)
    parser.add_argument(
        "--hmm-algorithm", choices=["sequential", "parallel"], default="parallel"
    )
    parser.add_argument("--seed", type=int, default=717)
    parser.add_argument("--dwell-seconds", type=float, default=30.0)
    parser.add_argument("--dropout", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--input-manifest", type=Path)
    args = parser.parse_args()
    root = args.out.parent / args.out.stem
    root.mkdir(parents=True, exist_ok=True)
    nt = int(round(args.hours * 3600 / args.dt))
    generator = ChronicMultiMapRecording(
        n_neurons=args.n_neurons,
        n_basis=args.n_basis,
        n_grid=args.n_grid,
        n_maps=args.n_maps,
        lengths=tuple([nt] * args.visits + [max(nt // 10, 10)]),
        dt=args.dt,
        seed=args.seed,
        dropout=args.dropout,
        dwell_bins=max(1, int(round(args.dwell_seconds / args.dt))),
    )
    start = time.perf_counter()
    manifest = (
        root / "inputs" / "recording.json"
        if args.input_manifest is None
        else args.input_manifest
    )
    if not manifest.exists():
        manifest = generator.export(
            root / "inputs",
            chunk_size=args.chunk_size,
            neuron_batch_size=args.neuron_batch_size,
        )
    generation_seconds = time.perf_counter() - start
    source = NpyRecording(manifest)
    if source.declared_fingerprint != generator.fingerprint:
        raise ValueError(
            "Input manifest does not match the declared generator configuration. "
            "Legacy manifests predate explicit dwell_bins; regenerate inputs or "
            "rerun their archived source commit. Historical reports remain unchanged."
        )
    training = VisitSubset(source, tuple(range(args.visits)))
    heldout = VisitSubset(source, (args.visits,))
    model = MultiMapPlaceFieldModel(
        args.n_maps,
        args.dt,
        penalty=0.2,
        batch_size=args.chunk_size,
        neuron_batch_size=args.neuron_batch_size,
        init_window_bins=args.chunk_size,
        seed=args.seed,
        transition_pseudocount=1.0,
    )
    device = jax.devices()[0]
    gpu_info = None
    if device.platform == "gpu":
        gpu_info = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.total",
                    "--format=csv,noheader",
                ],
                text=True,
            )
            .strip()
            .splitlines()
        )
    stop_monitor = threading.Event()
    peak_gpu_mib = [0.0]

    def monitor() -> None:
        if device.platform != "gpu":
            return
        while not stop_monitor.wait(0.5):
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_gpu_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
            )
            for line in result.stdout.splitlines():
                pid, _, memory = line.partition(",")
                if pid.strip() == str(os.getpid()):
                    try:
                        peak_gpu_mib[0] = max(peak_gpu_mib[0], float(memory))
                    except ValueError:
                        pass

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    # Compile representative bounded kernels without using simulator parameters.
    c, m, b, k, g = (
        args.chunk_size,
        min(args.neuron_batch_size, args.n_neurons),
        args.n_basis,
        args.n_maps,
        args.n_grid,
    )

    def struct(shape):
        return jax.ShapeDtypeStruct(shape, jnp.float64)

    mask = jax.ShapeDtypeStruct((c, m), jnp.bool_)
    start = time.perf_counter()
    per_map_log_likelihoods.lower(
        struct((c, b)),
        struct((c, m)),
        struct((m, b, k)),
        args.dt,
        obs_mask=mask,
        batch_size=c,
        neuron_batch_size=args.neuron_batch_size,
    ).compile()
    _solve_aggregated_fields.lower(
        struct((g, b)),
        struct((g, m, k)),
        struct((g, m, k)),
        struct((m, b, k)),
        struct((b, b)),
        args.dt,
        max_iter=40,
        tol=1e-8,
    ).compile()
    _window_projection.lower(
        struct((c, b)), struct((c, m)), mask, struct((b, b))
    ).compile()
    forward = (
        forward_chunk if args.hmm_algorithm == "sequential" else parallel_forward_chunk
    )
    backward = (
        backward_chunk
        if args.hmm_algorithm == "sequential"
        else parallel_backward_chunk
    )
    forward.lower(
        struct((k,)), struct((c, k, k)), struct((c, k)), jnp.asarray(True)
    ).compile()
    backward.lower(
        struct((c, k)),
        struct((c, k, k)),
        struct((c, k)),
        struct((k,)),
        jax.ShapeDtypeStruct((c,), jnp.bool_),
    ).compile()
    compilation_seconds = time.perf_counter() - start
    start = time.perf_counter()
    try:
        model.fit_recording(
            training,
            work_dir=root / "fit",
            chunk_size=args.chunk_size,
            max_iter=args.max_iter,
            resume=args.resume,
            retain_posterior=False,
            support_neurons=(0,) if args.n_grid <= 1000 else (),
            hmm_algorithm=args.hmm_algorithm,
        )
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        score = model.score_recording(
            heldout, chunk_size=args.chunk_size, algorithm=args.hmm_algorithm
        )
        score_seconds = time.perf_counter() - start
    finally:
        stop_monitor.set()
        thread.join(timeout=2)
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    maxrss_bytes = int(maxrss if platform.system() == "Darwin" else maxrss * 1024)
    disk_bytes = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
    source_root = Path(__file__).resolve().parents[2]
    source_hashes = {
        str(path.relative_to(source_root)): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in (source_root / "src" / "state_space_practice").rglob("*.py")
    }
    report = dict(
        configuration={
            **vars(args),
            "out": str(args.out),
            "input_manifest": None
            if args.input_manifest is None
            else str(args.input_manifest),
        },
        device=str(device),
        platform=platform.platform(),
        gpu_info=gpu_info,
        versions={
            name: importlib.metadata.version(name)
            for name in ["jax", "jaxlib", "numpy", "scipy", "optax"]
        },
        jax_x64=True,
        precision="highest float64",
        allocator_fraction=os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION"),
        preallocate=os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        generation_seconds=generation_seconds,
        generation_reused=args.input_manifest is not None,
        compilation_seconds=compilation_seconds,
        fit_seconds=fit_seconds,
        score_seconds=score_seconds,
        fit_stages=model.streaming_profile_,
        converged=model.converged_,
        accepted_iterations=len(model.log_likelihood_history_),
        completed_m_steps=len(model.log_likelihood_history_) - 1,
        objective_history=model.log_likelihood_history_,
        training_log_likelihood=model.log_likelihood_,
        heldout_log_likelihood=score,
        host_peak_rss_bytes=maxrss_bytes,
        gpu_peak_process_mib=peak_gpu_mib[0],
        jax_device_memory_stats=device.memory_stats(),
        disk_bytes=disk_bytes,
        input_fingerprint=source.fingerprint,
        source_hashes=source_hashes,
        scope="Matched static indexed-ring computational benchmark; no biological recurrence or complex-environment validation; generation and full fitting measured separately.",
    )
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: report[key]
                for key in [
                    "device",
                    "generation_seconds",
                    "compilation_seconds",
                    "fit_seconds",
                    "converged",
                    "accepted_iterations",
                    "heldout_log_likelihood",
                    "host_peak_rss_bytes",
                    "gpu_peak_process_mib",
                ]
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
