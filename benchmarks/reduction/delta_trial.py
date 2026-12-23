"""Simulate missing members in a trusted ZIP. A synthetic base is never a standalone result."""
import argparse
from compression import zstd
import hashlib
import json
from pathlib import Path
import shutil
import struct
import tempfile
import time
import zipfile

from envelope import volumes
import chunks

HEADER = struct.Struct("<8s32s32sQQ")
BLOCK = 8 << 20


def base_from_target(target, base, percent):
    skipped = total = 0
    with zipfile.ZipFile(target) as z, zipfile.ZipFile(base, "x") as out:
        for item in z.infolist():
            if item.is_dir():
                continue
            h = hashlib.sha256(item.filename.encode("utf-8")).digest()
            if int.from_bytes(h[:4], "big") % 100 < percent:
                skipped += 1
                total += item.file_size
                continue
            with z.open(item) as f, out.open(item.filename, "w", force_zip64=item.file_size >= (1<<31)) as dst:
                shutil.copyfileobj(f, dst, 1 << 20)
    return skipped, total


def encode(base, target, archive, scratch):
    body = scratch / "operations"
    with body.open("xb") as f:
        counts = chunks.write_stream(base, target, f)
    size = body.stat().st_size
    with archive.open("xb") as out, body.open("rb") as f:
        out.write(HEADER.pack(b"PATCHZIP", bytes.fromhex(volumes.sha(base)),
                              bytes.fromhex(volumes.sha(target)), target.stat().st_size, size))
        while raw := f.read(BLOCK):
            packed = zstd.compress(raw, level=9)
            data = packed if len(packed) < len(raw) else raw
            out.write(struct.pack("<I", len(data)))
            out.write(data)
    body.unlink()
    return dict(ops=counts, plain_ops=size, compact=archive.stat().st_size)


def decode(base, archive, result, scratch):
    body = scratch / "read_ops"
    read = volumes.read_exact
    with archive.open("rb") as f:
        magic, old, new, length, remain = HEADER.unpack(read(f, HEADER.size))
        volumes.check(magic == b"PATCHZIP" and bytes.fromhex(volumes.sha(base)) == old, "wrong base")
        with body.open("xb") as out:
            while remain:
                n, = struct.unpack("<I", read(f, 4))
                size = min(remain, BLOCK)
                volumes.check(0 < n <= size, "bad operation length")
                data = read(f, n)
                raw = data if n == size else zstd.decompress(data)
                volumes.check(len(raw) == size, "operation length mismatch")
                out.write(raw)
                remain -= size
        volumes.check(not f.read(1), "trailing patch data")
    with body.open("rb") as src:
        chunks.read_stream(base, src, result, length)
    body.unlink()
    volumes.check(bytes.fromhex(volumes.sha(result)) == new, "wrong target digest")


def measure(target, percent, folder=None):
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=folder) as td:
        root = Path(td)
        old, patch, recovered = root/"old.zip", root/"patch", root/"recovered.zip"
        changed, payload = base_from_target(target, old, percent)
        print("simulation", percent, changed, payload, flush=True)
        stats = encode(old, target, patch, root)
        decode(old, patch, recovered, root)
        volumes.check(volumes.sha(recovered) == volumes.sha(target), "target mismatch")
        stats.update(base=old.stat().st_size, target=target.stat().st_size, omitted=changed,
                     omitted_bytes=payload, percent=percent, verified_zip=True,
                     seconds=round(time.perf_counter()-start, 3))
        return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("zip", type=Path)
    p.add_argument("--percent", type=int, default=5, choices=range(101))
    args = p.parse_args()
    print(json.dumps(measure(args.zip, args.percent)))
