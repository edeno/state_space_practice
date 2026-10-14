"""Measure separate checkpoint read/write probes without modifying fit artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path


def counters():
    path = Path("/proc/self/io")
    return (
        {
            k: int(v)
            for k, v in (line.split(":") for line in path.read_text().splitlines())
        }
        if path.exists()
        else {}
    )


def probe(root, limit):
    files = sorted(root.rglob("checkpoint.npz"))
    files += sorted(root.rglob("*smoothed*.npy"))[:1]
    rows = []
    for file in files:
        before = counters()
        t = time.perf_counter()
        h = hashlib.sha256()
        size = 0
        with file.open("rb") as stream:
            while size < limit:
                block = stream.read(min(1024**2, limit - size))
                if not block:
                    break
                h.update(block)
                size += len(block)
        elapsed = time.perf_counter() - t
        after = counters()
        row = dict(
            file=str(file),
            file_bytes=file.stat().st_size,
            sampled_prefix_bytes=size,
            prefix_sha256=h.hexdigest(),
            read_seconds=elapsed,
            process_io_delta={k: after[k] - before[k] for k in before},
        )
        if file.name == "checkpoint.npz":
            with tempfile.TemporaryDirectory(
                prefix="phase3-io-", dir=root
            ) as temporary:
                target = Path(temporary) / "checkpoint-copy.npz"
                before = counters()
                t = time.perf_counter()
                with file.open("rb") as source, target.open("wb") as output:
                    while block := source.read(1024**2):
                        output.write(block)
                    output.flush()
                    os.fsync(output.fileno())
                after = counters()
                row.update(
                    write_fsync_seconds=time.perf_counter() - t,
                    copied_bytes=target.stat().st_size,
                    write_io_delta={k: after[k] - before[k] for k in before},
                )
        rows.append(row)
    return dict(
        root=str(root),
        records=rows,
        actual_disk_bytes=sum(f.stat().st_size for f in root.rglob("*") if f.is_file()),
        scope="Separate actual-artifact I/O probes; OS cache state is uncontrolled and kernel physical-I/O counters may be zero. Read timing includes checksum cost. Durable checkpoint-copy writes include fsync. These are not retrospective measurements of fit I/O and are not subtracted from fit wall time.",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--read-mib", type=int, default=64)
    a = p.parse_args()
    result = probe(a.root, a.read_mib * 1024**2)
    result["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    a.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
