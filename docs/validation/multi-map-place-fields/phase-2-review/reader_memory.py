# ruff: noqa: E402
"""Darwin current-RSS reproductions for covariate and support replay.

Uses Mach task_info because getrusage reports only historical peak RSS.
"""

import argparse
import hashlib
import platform
import shutil

import jax

jax.config.update("jax_enable_x64", True)
import ctypes
import gc
import json
import tempfile
from pathlib import Path

import numpy as np

from state_space_practice.recording_support import recording_support
from state_space_practice.recordings import NpyRecording, release_mapped_pages

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path)
args = parser.parse_args()
root = Path(tempfile.mkdtemp(prefix="ssp-review-memory-"))
t, f = 2000000, 8
for name, shape, dtype in [
    ("counts", (t, 1), np.uint16),
    ("design", (t, 1), np.float64),
    ("covariates", (t, f), np.float64),
]:
    arr = np.lib.format.open_memmap(
        root / (name + ".npy"), mode="w+", dtype=dtype, shape=shape
    )
    for start in range(0, t, 8192):
        arr[start : start + 8192] = 1
        arr.flush()
        release_mapped_pages(arr)
    del arr
(root / "recording.json").write_text(
    json.dumps(
        dict(
            fingerprint="memory-review",
            n_basis=1,
            n_covariates=f,
            metadata=dict(neuron_ids=["a"]),
            visits=[
                dict(
                    length=t,
                    counts="counts.npy",
                    design="design.npy",
                    covariates="covariates.npy",
                )
            ],
        )
    )
)
r = NpyRecording(root / "recording.json")
lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")


class Info(ctypes.Structure):
    _fields_ = [
        ("virtual_size", ctypes.c_uint64),
        ("resident_size", ctypes.c_uint64),
        ("resident_size_max", ctypes.c_uint64),
        ("user_seconds", ctypes.c_int32),
        ("user_micros", ctypes.c_int32),
        ("system_seconds", ctypes.c_int32),
        ("system_micros", ctypes.c_int32),
        ("policy", ctypes.c_int32),
        ("suspend_count", ctypes.c_int32),
    ]


def rss():
    info = Info()
    n = ctypes.c_uint32(ctypes.sizeof(info) // 4)
    if lib.task_info(
        ctypes.c_uint32.in_dll(lib, "mach_task_self_").value,
        20,
        ctypes.byref(info),
        ctypes.byref(n),
    ):
        raise RuntimeError("task_info")
    return info.resident_size


gc.collect()
baseline = rss()
checksum = 0
for start in range(0, t, 8192):
    block = r.read_covariates(0, start, min(start + 8192, t))
    checksum += float(block.sum())
    del block
    if start in (0, 499712, 999424, 1499136):
        print(
            "rows",
            min(start + 8192, t),
            "RSS increase MiB",
            (rss() - baseline) / 2**20,
            flush=True,
        )
gc.collect()
after = rss()
print(
    "Covariates: file bytes",
    t * f * 8,
    "RSS increase bytes",
    after - baseline,
    "checksum",
    checksum,
)
release_mapped_pages(r._visits[0]["covariates"])
print("After explicit release RSS increase MiB", (rss() - baseline) / 2**20)
base_design = rss()
for start in range(0, t, 8192):
    checksum += float(r.read_design(0, start, min(start + 8192, t)).sum())
print("Design: RSS increase MiB", (rss() - base_design) / 2**20)

paths = []
for visit in range(3):
    p = root / f"gamma-{visit}.npy"
    arr = np.lib.format.open_memmap(p, mode="w+", dtype=float, shape=(t, 2))
    for start in range(0, t, 8192):
        arr[start : start + 8192] = [1, 0]
        arr.flush()
        release_mapped_pages(arr)
    del arr
    paths.append(p)


class SupportReader:
    lengths = (t, t, t)
    n_neurons = 1
    metadata = {}

    def design_grid(self):
        return np.ones((1, 1))

    def read_indices(self, visit, start, stop):
        return np.zeros(stop - start, dtype=np.int64)

    def read_counts(self, visit, start, stop, neurons):
        peak[0] = max(peak[0], rss())
        return r.read_counts(0, start, stop, neurons)


base = rss()
peak = [base]
support = recording_support(SupportReader(), paths, (0,), dt=0.1, chunk_size=8192)
print(
    "Support gamma file bytes",
    sum(p.stat().st_size for p in paths),
    "maximum in-pass RSS increase bytes",
    peak[0] - base,
)
print(
    "Support final result bytes",
    support.exposure_seconds.nbytes
    + support.confident_seconds.nbytes
    + support.independent_visits.nbytes,
)

report = dict(
    platform=platform.platform(),
    rows=t,
    features=f,
    chunk_size=8192,
    covariate_file_bytes=t * f * 8,
    retained_covariate_rss_delta_bytes=after - baseline,
    gamma_file_bytes=sum(p.stat().st_size for p in paths),
    support_in_pass_rss_delta_bytes=peak[0] - base,
    support_result_bytes=(
        support.exposure_seconds.nbytes
        + support.confident_seconds.nbytes
        + support.independent_visits.nbytes
    ),
    allowed_rss_delta_bytes=16 * 2**20,
    source_hashes={
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            Path("src/state_space_practice/recordings.py"),
            Path("src/state_space_practice/recording_support.py"),
        ]
    },
)
assert report["retained_covariate_rss_delta_bytes"] < report["allowed_rss_delta_bytes"]
assert report["support_in_pass_rss_delta_bytes"] < report["allowed_rss_delta_bytes"]
if args.output:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
print("Bounded reader/support RSS checks passed", flush=True)
shutil.rmtree(root)
