"""Reversible local archive experiment. Only decode streams produced in this run."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from compression import zstd
import hashlib
import json
import mmap
import lzma
from pathlib import Path
import struct
import subprocess
import tempfile
import time

import numpy as np
from envelope import FEATURE, volumes
import pixels

# Map original byte offsets to streams. TGA channels use independent references.
SPAN = struct.Struct("<QIII")  # start, length, stride, channels
ITEM = struct.Struct("<II")  # chunk id, length
GROUP = struct.Struct("<III")  # chunk count, recipe bytes, compressed bytes
LIMIT = 8 << 20
HEADER = struct.Struct("<8sQ32sII")


def bounded_layout(rows):
    # Offsets are 64-bit, but each on-disk span has a 32-bit length.
    for tag, width, c, start, length in rows:
        if length > 0xffffffff:
            limit = (LIMIT // c) * c if c else 0xffffffff
            while length > limit:
                yield tag, width, c, start, limit
                start += limit
                length -= limit
        yield tag, width, c, start, length


def separate(path, target, layout=None):
    spans = bytearray()
    kinds = []
    totals = Counter()
    with path.open("rb") as f, target.open("xb") as out:
        rows = pixels.spans(path) if layout is None else layout
        for tag, width, c, start, length in bounded_layout(rows):
            if start != out.tell():
                raise ValueError("noncontiguous layout")
            spans.extend(SPAN.pack(start, length, width, c))
            if not c:
                kind = ("headers" if not tag else "png" if tag == ".png" else
                        "other")
                kinds.append((out.tell(), kind, tag))
                left = length
                while left:
                    data = volumes.read_exact(f, min(left, LIMIT))
                    out.write(data)
                    left -= len(data)
                continue
            # Split before matching. Preserves RGB values even when alpha is zero.
            for ch in range(c):
                kind = "alpha" if ch == 3 else "color"
                kinds.append((out.tell(), kind, str(ch)))
                f.seek(start)
                left = length
                while left:
                    n = min(left, (LIMIT // c) * c)
                    data = volumes.read_exact(f, n)
                    out.write(data[ch::c])
                    left -= n
            totals["tga_spans"] += 1
            totals["tga_bytes"] += length
    if target.stat().st_size != path.stat().st_size:
        raise ValueError("transform length")
    return spans, kinds, totals


def build_index(planar, gear, kinds, stats, features=None):
    rows = subprocess.check_output([gear, planar, "0"])
    logical, unique, seen = bytearray(), [], {}
    by_kind = defaultdict(list)
    anchors = {}
    i = pos = 0
    with planar.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as src:
        for n, *sketch in FEATURE.iter_unpack(rows):
            if not 0 < n <= 32768 or pos + n > len(src):
                raise ValueError("chunk size")
            while i + 1 < len(kinds) and kinds[i+1][0] <= pos:
                i += 1
            _, kind, suffix = kinds[i]
            piece = src[pos:pos+n]
            key = hashlib.sha256(piece).digest()
            idx = seen.get(key)
            if idx is not None and unique[idx][1] == n and src[unique[idx][0]:unique[idx][0]+n] == piece:
                stats["duplicate_bytes"] += n
                stats["duplicates"] += 1
            else:
                idx = len(unique)
                seen[key] = idx
                # Only local maxima shared with preceding blocks can nominate a cluster.
                votes = [anchors[x] for x in sketch if x in anchors]
                cluster = Counter(votes).most_common(1)[0][0] if votes else idx
                if votes:
                    stats["cluster_candidates"] += 1
                for x in sketch:
                    anchors[x] = cluster
                if features is not None:
                    features.append(tuple(sketch))
                unique.append((pos, n, cluster, suffix))
                by_kind[kind].append(idx)
            logical.extend(ITEM.pack(idx, n))
            pos += n
    if pos != planar.stat().st_size:
        raise ValueError("layout coverage")
    stats.update(chunks=len(logical)//ITEM.size, unique=len(unique))
    return logical, unique, by_kind


def groups(index, unique):
    part, total = [], 0
    for k in index:
        n = unique[k][1]
        if part and total + n > LIMIT:
            yield part
            part, total = [], 0
        part.append(k)
        total += n
    if part:
        yield part


def compress_part(src, unique, ids):
    order = bytearray()
    raw = bytearray()
    for i in ids:
        pos, n = unique[i][:2]
        raw.extend(src[pos:pos+n])
        order.extend(ITEM.pack(i, n))
    recipe = zstd.compress(order, level=5)
    encoded = zstd.compress(raw, level=9)
    return GROUP.pack(len(ids), len(recipe), len(encoded)) + recipe + encoded


def tighten(frame):
    count, h, n = GROUP.unpack_from(frame)
    prefix = frame[GROUP.size:GROUP.size+h]
    encoded = frame[GROUP.size+h:]
    raw = zstd.decompress(encoded)
    if len(encoded) * 100 >= len(raw) * 99:
        return frame
    other = lzma.compress(raw, preset=4)
    if len(other) >= n:
        return frame
    return GROUP.pack(count, h, len(other)) + prefix + other


def frames(path):
    with path.open("rb") as f:
        while header := f.read(GROUP.size):
            _, h, n = GROUP.unpack(header)
            yield header + volumes.read_exact(f, h+n)


def encode(path, tmp, gear, workers=4, layout=None, deep=False, shared=False):
    planar = tmp / "transformed"
    spans, kinds, stats = separate(path, planar, layout)
    features = [] if shared else None
    logical, unique, by_kind = build_index(planar, gear, kinds, stats, features)
    print("indexed", dict(stats), flush=True)
    digest = bytes.fromhex(volumes.sha(path))
    meta = zstd.compress(struct.pack("<I", len(spans)) + spans + logical, level=9)
    target = tmp / "trial"
    details = {}
    with target.open("xb") as packed, planar.open("rb") as f, mmap.mmap(
            f.fileno(), 0, access=mmap.ACCESS_READ) as source, ThreadPoolExecutor(workers) as pool:
        magic = b"SHARECUT" if shared else b"LAYERCUT"
        packed.write(HEADER.pack(magic, len(source), digest, len(unique), len(meta)))
        packed.write(meta)
        for kind, ids in by_kind.items():
            ordered = sorted(ids, key=lambda i: (unique[i][3], unique[i][2], i))
            variants = [ids, ordered]
            costs = []
            for mode, order in enumerate(variants):
                with (tmp / str(mode)).open("wb") as output:
                    for frame in pool.map(lambda seq: compress_part(source, unique, seq),
                                          groups(order, unique), buffersize=workers*2):
                        output.write(frame)
                    costs.append(output.tell())
            winner = int(costs[1] < costs[0])
            before = packed.tell()
            best = tmp / str(winner)
            if shared:
                import shared_groups
                report = shared_groups.write(frames(best), packed, source, unique, features,
                                             pool, workers)
                stats.setdefault("shared", {})[kind] = report
            elif deep:
                for frame in pool.map(tighten, frames(best), buffersize=workers*2):
                    packed.write(frame)
            else:
                with best.open("rb") as source_file:
                    while buf := source_file.read(LIMIT):
                        packed.write(buf)
            details[kind] = dict(original=costs[0], reordered=costs[1], chosen=packed.tell()-before)
            print(kind, details[kind], flush=True)
    planar.unlink()
    stats.update(index=HEADER.size + len(meta), trial=target.stat().st_size)
    return target, dict(stats), details


def recover(target, tmp):
    read = volumes.read_exact
    dictionary = tmp / "dictionary"
    with target.open("rb") as f, dictionary.open("x+b") as bank:
        magic, size, digest, count, mlen = HEADER.unpack(read(f, HEADER.size))
        if magic not in (b"LAYERCUT", b"SHARECUT") or count > size or mlen > target.stat().st_size:
            raise ValueError("invalid header")
        meta = zstd.decompress(read(f, mlen))
        n, = struct.unpack_from("<I", meta)
        spans, logical = meta[4:4+n], meta[4+n:]
        offsets = [None] * count
        while f.tell() < target.stat().st_size:
            k, h, z = GROUP.unpack(read(f, GROUP.size))
            ids = zstd.decompress(read(f, h))
            frame = read(f, z)
            maximum = LIMIT
            if magic == b"SHARECUT":
                import shared_groups
                maximum = shared_groups.WINDOW
            if frame.startswith(b"SDCT") and magic == b"SHARECUT":
                payload = shared_groups.restore(frame, offsets, bank)
            else:
                payload = (lzma.decompress(frame) if frame.startswith(b"\xfd7zXZ\x00")
                           else zstd.decompress(frame))
            if len(ids) != k * ITEM.size or len(payload) > maximum:
                raise ValueError("bad group")
            cursor = 0
            for idx, length in ITEM.iter_unpack(ids):
                if idx >= count or offsets[idx] is not None or not 0 < length <= 32768:
                    raise ValueError("bad reference")
                offsets[idx] = bank.tell() + cursor, length
                cursor += length
            if cursor != len(payload):
                raise ValueError("bad group length")
            bank.write(payload)
    restored = tmp / "restored"
    with dictionary.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as bank, restored.open("xb") as out:
        for idx, length in ITEM.iter_unpack(logical):
            if idx >= count or offsets[idx] is None or offsets[idx][1] != length:
                raise ValueError("unknown reference")
            pos = offsets[idx][0]
            out.write(bank[pos:pos+length])
        if out.tell() != size:
            raise ValueError("bad restored size")
    dictionary.unlink()
    with restored.open("r+b") as f, mmap.mmap(f.fileno(), 0) as data:
        for start, length, width, c in SPAN.iter_unpack(spans):
            if c:
                if c not in (3, 4) or length % c or start + length > size:
                    raise ValueError("channel layout")
                block = np.frombuffer(data[start:start+length], dtype="u1")
                data[start:start+length] = block.reshape(c, -1).T.tobytes()
    if bytes.fromhex(volumes.sha(restored)) != digest:
        raise ValueError("restored archive SHA-256 mismatch")
    return restored


def measure(path, tmp, gear, workers=4):
    t = time.perf_counter()
    target, summary, details = encode(path, tmp, gear, workers)
    enc = time.perf_counter()-t
    restored = recover(target, tmp)
    dec = time.perf_counter()-t-enc
    if volumes.sha(path) != volumes.sha(restored):
        raise ValueError("input hash mismatch")
    return dict(size=path.stat().st_size, stats=summary, streams=details, verified_zip=True,
                encode=round(enc, 3), decode=round(dec, 3)), restored


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("zip", type=Path)
    parser.add_argument("gear", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        result, _ = measure(args.zip, Path(tmp), args.gear, args.workers)
        print(json.dumps(result, indent=2))
