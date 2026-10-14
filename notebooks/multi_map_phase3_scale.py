"""Full physical population/chronic fits; measured failures remain outcomes.

Use an isolated directory and an external four-hour/RSS monitor. Inputs are lazy,
not a resident time x cell x map truth tensor. A common target mask applies to every
predictive arm; unsupported positions are excluded from B only, while all A stays.
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import re
import resource
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np
from multi_map_mechanism_validation import save

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice.multi_map_indexed_gamma import IndexedGammaFieldReference
from state_space_practice.recordings import CountBlock, VisitSubset
from state_space_practice.simulate.physical_chronic import PhysicalChronicRecording


class TimedReader:
    def __init__(self, reader):
        self.reader = reader
        self.n_neurons = reader.n_neurons
        self.n_basis = reader.n_basis
        self.n_covariates = reader.n_covariates
        self.lengths = reader.lengths
        self.metadata = reader.metadata
        self.fingerprint = reader.fingerprint
        self.generation_seconds = 0.0
        self.generated_bytes = 0
        self.design_seconds = 0.0

    def design_grid(self):
        return self.reader.design_grid()

    def read_indices(self, *args):
        return self.reader.read_indices(*args)

    def read_covariates(self, *args):
        return self.reader.read_covariates(*args)

    def read_design(self, *args):
        start = time.perf_counter()
        value = self.reader.read_design(*args)
        self.design_seconds += time.perf_counter() - start
        return value

    def read_counts(self, *args):
        start = time.perf_counter()
        value = self.reader.read_counts(*args)
        self.generation_seconds += time.perf_counter() - start
        self.generated_bytes += value.counts.nbytes + value.mask.nbytes
        return value


class PanelReader(TimedReader):
    def __init__(self, reader, cells, qualified, *, include_target, n_grid):
        super().__init__(reader)
        self.cells = cells
        self.qualified = qualified
        self.include_target = include_target
        self.n_grid = n_grid
        self.fingerprint = hashlib.sha256(
            (
                reader.fingerprint
                + str((cells, include_target))
                + qualified.tobytes().hex()
            ).encode()
        ).hexdigest()

    def read_counts(self, visit, start, stop, neurons):
        block = self.reader.read_counts(visit, start, stop, neurons)
        ids = np.arange(self.n_neurons)[neurons]
        rows = self.read_indices(visit, start, stop)
        contexts = rows
        mask = block.mask.copy()
        for j, n in enumerate(ids):
            if n in self.cells:
                mask[:, j] &= (
                    self.qualified[contexts, self.cells.index(int(n))]
                    if self.include_target
                    else False
                )
        return CountBlock(block.counts, mask)


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    result = dict(
        config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        status="running",
        budget=dict(fit_hours=4, host_gib=64, device_allocation_gib=args.gpu_budget),
        environment=dict(
            python=platform.python_version(),
            jax=jax.__version__,
            devices=[str(x) for x in jax.devices()],
        ),
        attempts=[],
    )
    compile_events = []

    class CompileReceipt(logging.Handler):
        def emit(self, record):
            matched = re.search(
                r"Finished XLA compilation of (.+) in ([0-9.]+) sec",
                record.getMessage(),
            )
            if matched:
                compile_events.append(
                    dict(
                        function=matched.group(1),
                        seconds=float(matched.group(2)),
                        phase=result.get("phase", "setup"),
                    )
                )

    logging.getLogger("jax").addHandler(CompileReceipt())
    jax.config.update("jax_log_compiles", True)
    save(args.out / "result.json", result)
    start = time.perf_counter()
    length = int(args.hours * 3600 / args.dt)
    visits = args.visits
    train_lengths = (length,) * visits
    query_length = length // 4 if visits == 1 else length
    registered_union = int(round(args.units / 0.8)) if visits > 1 else args.units
    physical = PhysicalChronicRecording(
        n_neurons=registered_union,
        n_basis=args.basis,
        n_grid=args.grid,
        n_maps=args.maps,
        lengths=train_lengths + (query_length,),
        dt=args.dt,
        seed=args.seed,
        mechanism=args.mechanism,
        noisy=args.noisy,
        dropout=(visits > 1 or args.dropout),
    )
    result["trajectory_setup_seconds"] = time.perf_counter() - start
    result["input_fingerprint"] = physical.fingerprint
    result["recorded_training_hours"] = sum(train_lengths) * args.dt / 3600
    result["training_visits"] = len(train_lengths)
    result["registered_union_neurons"] = registered_union
    result["available_units_by_visit"] = [
        int(physical.read_counts(v, 0, 1, slice(None)).mask[0].sum())
        for v in range(len(train_lengths))
    ]
    result["calendar_span_days"] = float(physical.calendar_days[len(train_lengths) - 1])
    result["dense_raw_uint16_bytes"] = 2 * sum(train_lengths) * registered_union
    reader = TimedReader(physical)
    train = VisitSubset(reader, tuple(range(len(train_lengths))))
    query = VisitSubset(reader, (len(train_lengths),))
    # Isolate a compilation probe at the actual B/K/N and declared chunk dimensions.
    tiny = VisitSubset(reader, (0,))
    tiny.lengths = (min(args.chunk, train_lengths[0]),)
    weights = np.zeros((registered_union, args.basis, args.maps))
    weights[:, 0] = 0.5
    prototype = MultiMapPlaceFieldModel.from_parameters(
        weights,
        np.full((args.maps, args.maps), 1 / args.maps),
        np.full(args.maps, 1 / args.maps),
        args.dt,
    )
    result["phase"] = "compile_probe"
    t = time.perf_counter()
    prototype.score_recording(tiny, chunk_size=args.chunk, algorithm="parallel")
    result["compile_probe_seconds"] = time.perf_counter() - t
    cells = tuple(range(min(32, registered_union // 2)))
    model = MultiMapPlaceFieldModel(
        args.maps,
        args.dt,
        penalty=0.5,
        seed=0,
        init_window_bins=max(10, train.n_basis + 2, int(2 / args.dt)),
        neuron_batch_size=args.neuron_batch,
    )
    if args.family in ("all", "static"):
        entry = dict(arm="static_hmm", status="running")
        result["attempts"].append(entry)
        save(args.out / "result.json", result)
        result["phase"] = "hmm_fit"
        initialization = []
        from state_space_practice import streaming_fit

        original_initialize = streaming_fit.initialize_recording

        def timed_initialize(*positional, **keywords):
            t0 = time.perf_counter()
            try:
                return original_initialize(*positional, **keywords)
            finally:
                initialization.append(time.perf_counter() - t0)

        streaming_fit.initialize_recording = timed_initialize
        t = time.perf_counter()
        model.fit_recording(
            train,
            work_dir=args.out / "hmm",
            chunk_size=args.chunk,
            max_iter=args.max_iter,
            retain_posterior=True,
            max_init_windows=128,
            hmm_algorithm="parallel",
        )
        streaming_fit.initialize_recording = original_initialize
        entry["initialization_seconds"] = sum(initialization)
        entry.update(
            status="converged" if model.converged_ else "nonconverged",
            fit_wall_seconds=time.perf_counter() - t,
            objectives=model.log_likelihood_history_,
        )
        # Training-only, confident map support at one common physical/direction scale.
        exposure = np.zeros((3 * args.grid, args.maps, len(cells)))
        independent = np.zeros_like(exposure, int)
        t = time.perf_counter()
        for visit, vl in enumerate(train_lengths):
            contribution = np.zeros_like(exposure)
            posterior = model.streaming_result_.read("smoothed", sequence=visit)
            for first in range(0, vl, args.chunk):
                last = min(first + args.chunk, vl)
                rows = train.read_indices(visit, first, last)
                ctx = rows
                g = np.asarray(posterior[first:last])
                mask = train.read_counts(visit, first, last, slice(0, len(cells))).mask
                for k in range(args.maps):
                    confident = (g.argmax(1) == k) & (g.max(1) >= 0.8)
                    for n in range(len(cells)):
                        contribution[:, k, n] += np.bincount(
                            ctx,
                            weights=args.dt * mask[:, n] * confident,
                            minlength=3 * args.grid,
                        )
            exposure += contribution
            independent += contribution > 0
        qualified = ((exposure >= 1) & (independent >= 2)).all(1)
        entry["support_scan_seconds"] = time.perf_counter() - t
        entry["qualified_context_cell_pairs"] = int(qualified.sum())
        receipt = dict(
            input_fingerprint=physical.fingerprint,
            target_cells=cells,
            training_visits=len(train_lengths),
            context="exact_registered_physical_node_x_travel_condition",
            thresholds=dict(seconds=1.0, visits=2, confidence=0.8),
        )
        np.savez(
            args.out / "support.npz",
            receipt=json.dumps(receipt, sort_keys=True),
            exposure=exposure,
            visits=independent,
            qualified=qualified,
        )
        a = PanelReader(query, cells, qualified, include_target=False, n_grid=args.grid)
        union = PanelReader(
            query, cells, qualified, include_target=True, n_grid=args.grid
        )
        t = time.perf_counter()
        entry["conditional_nats"] = model.score_recording(
            union, chunk_size=args.chunk, algorithm="parallel"
        ) - model.score_recording(a, chunk_size=args.chunk, algorithm="parallel")
        entries, spikes = 0, 0
        for visit, vl in enumerate(query.lengths):
            for first in range(0, vl, args.chunk):
                stop = min(first + args.chunk, vl)
                block = union.read_counts(visit, first, stop, slice(None))
                target_mask = block.mask[:, cells]
                entries += int(target_mask.sum())
                spikes += int(np.where(target_mask, block.counts[:, cells], 0).sum())
        entry["observed_target_entries"] = entries
        entry["target_spikes"] = spikes
        entry["nats_per_entry"] = (
            entry["conditional_nats"] / entries if entries else None
        )
        entry["mechanism_qualified"] = bool(model.converged_ and entries > 0)
        entry["score_wall_seconds"] = time.perf_counter() - t
        entry["scope"] = (
            "point-field exact conditional sequence; all conditioning cells retained"
        )
        save(args.out / "result.json", result)
    else:
        if args.support_from is not None and args.support_from.exists():
            saved = np.load(args.support_from)
            expected = dict(
                input_fingerprint=physical.fingerprint,
                target_cells=list(cells),
                training_visits=len(train_lengths),
                context="exact_registered_physical_node_x_travel_condition",
                thresholds=dict(seconds=1.0, visits=2, confidence=0.8),
            )
            if json.loads(str(saved["receipt"])) != expected:
                raise ValueError(
                    "Support receipt does not match this input, target cells, split and qualification protocol"
                )
            qualified = saved["qualified"]
        else:
            qualified = np.zeros((3 * args.grid, len(cells)), bool)
        union = PanelReader(
            query, cells, qualified, include_target=True, n_grid=args.grid
        )
        result["return_domain_status"] = (
            "training_reference_available"
            if qualified.any()
            else "unresolved_no_qualified_reference_domain"
        )
    for q in (
        [0.0, 0.1]
        if args.family == "all"
        else [0.0]
        if args.family == "gamma-static"
        else [0.1]
        if args.family == "gamma-discount"
        else []
    ):
        entry = dict(arm=f"indexed_gamma_q{q}", status="running")
        result["attempts"].append(entry)
        save(args.out / "result.json", result)
        result["phase"] = f"gamma_fit_q{q}"
        t = time.perf_counter()
        local = IndexedGammaFieldReference.fit_recording(
            train,
            discount_rate=q,
            chunk_size=args.chunk,
            neuron_batch_size=args.neuron_batch,
        )
        entry.update(status="exact_conjugate", fit_wall_seconds=time.perf_counter() - t)
        t = time.perf_counter()
        entry["prediction"] = local.predict_recording(
            union, cells=cells, chunk_size=args.chunk
        )
        entry["score_wall_seconds"] = time.perf_counter() - t
        entry["pooled_prediction_diagnostic"] = local.predict_recording(
            query, cells=cells, chunk_size=args.chunk
        )
        entry["direct_context_cell_pairs"] = int((local.exposure > 0).sum())
        entry["scope"] = (
            "validated exact alternative independent local count process, not Gaussian drift approximation"
        )
        del local
        save(args.out / "result.json", result)
    # Execute the actual reference rejection at the full registered B/N/K axes.
    # A single measured bin suffices to demonstrate a dimension cap; it is not a fit.
    from state_space_practice.multi_map_comparison import ComparisonVisits
    from state_space_practice.multi_map_field_uncertainty import FieldDriftReference
    from state_space_practice.multi_map_local_fields import TrialPatternReference

    probe_block = train.read_counts(0, 0, 1, slice(None))
    probe = ComparisonVisits(
        (train.read_design(0, 0, 1),),
        (probe_block.counts,),
        (probe_block.mask,),
        args.dt,
        np.array([0.0]),
    )
    for name, coordinates, cap, factory in [
        (
            "dense_joint_fields",
            registered_union * args.basis * args.maps,
            768,
            lambda: FieldDriftReference.fit(
                probe, prototype, precision=np.eye(args.basis), max_parameters=768
            ),
        ),
        (
            "exact_trial_patterns",
            registered_union,
            6,
            lambda: TrialPatternReference.fit(probe, prototype),
        ),
    ]:
        t = time.perf_counter()
        receipt = dict(
            arm=name,
            coordinates=coordinates,
            validated_cap=cap,
            estimated_dense_covariance_lower_bound_bytes=8 * coordinates**2
            if name == "dense_joint_fields"
            else None,
        )
        if coordinates <= cap:
            receipt.update(
                status="not_attempted_full_reference",
                scope="Full small-reference fits are supplied by the exact comparison/calibration runners; this one-bin dimension probe is not a fit",
            )
        else:
            try:
                factory()
                receipt.update(status="unexpected_cap_acceptance")
            except ValueError as error:
                receipt.update(
                    status="infeasible_reference_cap",
                    error=str(error),
                    scope="Actual validated API rejection at the full registered parameter axes; not hardware OOM or a smaller replacement fit",
                )
        receipt["rejection_probe_seconds"] = time.perf_counter() - t
        result["attempts"].append(receipt)
    result["compilation_events"] = compile_events
    result["logged_xla_compilation_seconds"] = sum(e["seconds"] for e in compile_events)
    result["compile_scope"] = (
        "Actual XLA compilation durations from JAX logs, plus a separately timed B/K/N probe; tracing/setup overlaps are not deducted from wall timings"
    )
    result["count_input_disk_io_bytes"] = 0
    result["count_input_io_scope"] = (
        "Replayable generated blocks; generated bytes/time are reported as simulation, checkpoint files supply actual disk I/O"
    )
    result.update(
        status="executed",
        generation_seconds_across_replays=reader.generation_seconds,
        generated_bytes_across_replays=reader.generated_bytes,
        design_seconds=reader.design_seconds,
        host_peak_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024**2 if platform.system() == "Linux" else 1024**3),
        total_seconds=time.perf_counter() - start,
        checkpoint_disk_bytes=sum(
            p.stat().st_size for p in args.out.rglob("*") if p.is_file()
        ),
        physical_24gb_device_gate="open_by_user_instruction",
        large_gaussian_joint_mechanism_gate="unmet_reference_infeasible",
    )
    save(args.out / "result.json", result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--units", type=int, default=1000)
    p.add_argument("--hours", type=float, default=1)
    p.add_argument("--visits", type=int, default=1)
    p.add_argument("--basis", type=int, default=64)
    p.add_argument("--grid", type=int, default=1000)
    p.add_argument("--maps", type=int, default=2)
    p.add_argument("--dt", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=2000)
    p.add_argument("--max-iter", type=int, default=40)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--neuron-batch", type=int, default=64)
    p.add_argument("--gpu-budget", type=int, default=24)
    p.add_argument("--mechanism", default="return")
    p.add_argument("--noisy", action="store_true")
    p.add_argument("--dropout", action="store_true")
    p.add_argument(
        "--family",
        choices=("all", "static", "gamma-static", "gamma-discount"),
        default="all",
    )
    p.add_argument("--support-from", type=Path)
    args = p.parse_args()
    try:
        run(args)
    except Exception as error:
        path = args.out / "result.json"
        record = json.loads(path.read_text()) if path.exists() else {}
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
        save(path, record)
        raise


if __name__ == "__main__":
    main()
