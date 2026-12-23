"""Byte-exact reduction experiments on local files. Only aggregate metrics leave memory."""
from collections import Counter
from compression import zstd
from pathlib import Path
import argparse
import hashlib
import json
import mmap
import struct
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "pixpack"))
import volumes

FEATURE = struct.Struct("<I4Q")


def scan(path, gear, offset=0):
    t = time.perf_counter()
    records = subprocess.check_output([gear, path, str(offset)])
    seen, features = {}, {}
    stats = Counter(chunks=0, duplicates=0, duplicate_bytes=0, candidates=0,
                    candidate_bytes=0, delta_wins=0, net_delta_saved=0)
    pos = offset
    digest = hashlib.sha256()
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for n, *sketch in FEATURE.iter_unpack(records):
            if not (0 < n <= 32768 and pos + n <= len(data)):
                raise ValueError("invalid chunk length")
            block = data[pos:pos+n]
            digest.update(block)
            key = hashlib.sha256(block).digest()
            stats["chunks"] += 1
            if key in seen and data[seen[key]:seen[key]+n] == block:
                stats["duplicates"] += 1
                stats["duplicate_bytes"] += n
            else:
                seen[key] = pos
                refs = {features[x] for x in sketch if x in features}
                if refs:
                    stats["candidates"] += 1
                    stats["candidate_bytes"] += n
                    plain = min(n, len(zstd.compress(block, level=5)))
                    best = plain
                    for ref, size in refs:
                        basis = data[ref:ref+min(n, size)].ljust(n, b"\0")
                        diff = int.from_bytes(block, 'little') ^ int.from_bytes(basis, 'little')
                        encoded = zstd.compress(diff.to_bytes(n, "little"), level=5)
                        inverse = int.from_bytes(zstd.decompress(encoded), "little") ^ int.from_bytes(basis, "little")
                        if inverse.to_bytes(n, "little") != block:
                            raise ValueError("residual verification failed")
                        best = min(best, 12 + len(encoded))
                    if best < plain:
                        stats["delta_wins"] += 1
                        stats["net_delta_saved"] += plain - best
                for x in sketch:
                    features[x] = pos, n
            pos += n
        if pos != len(data):
            raise ValueError("uncovered bytes")
    stats.update(bytes=pos-offset, seconds=round(time.perf_counter()-t, 3))
    return dict(stats), digest.hexdigest()


def cipher(src, package, gear):
    current, _ = volumes.inspect(src)
    with package.open('rb') as f:
        saved = volumes.read_header(f, volumes.FULL)
        volumes.check(saved == current, "input volumes differ from cached envelope")
        offset = f.tell()
    result, digest = scan(package, gear, offset)
    volumes.check(digest == saved["digest"], "envelope SHA-256 mismatch")
    volumes.check(volumes.validate(saved) == result["bytes"], "envelope length")
    result.update(png_count=len(saved["parts"]), package=package.stat().st_size,
                  envelope_meta=offset, source_verified=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("package", type=Path)
    parser.add_argument("gear", type=Path)
    args = parser.parse_args()
    print(json.dumps(cipher(args.source, args.package, args.gear), indent=2))
