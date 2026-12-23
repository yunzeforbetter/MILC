"""Byte-exact coding experiments for trusted PNG files and embedded DEFLATE streams."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from compression import zstd
import io
import json
from pathlib import Path
import struct
import subprocess
import threading
import time
import zipfile
import zlib

import numpy as np
from PIL import Image
from png_trial import U32, dissect

PAIR = struct.Struct("<II")
MAX = 32 << 20
GROUP = 8 << 20


class Workers:
    def __init__(self, binary):
        self.exe = str(binary.resolve(strict=True))
        self.local = threading.local()
        self.children = []

    def request(self, data, corrections=b""):
        child = getattr(self.local, "worker", None)
        if child is None:
            child = subprocess.Popen([self.exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            self.children.append(child)
            self.local.worker = child
        child.stdin.write(PAIR.pack(len(data), len(corrections)))
        child.stdin.write(data)
        child.stdin.write(corrections)
        child.stdin.flush()
        size, = struct.unpack("<I", child.stdout.read(4))
        result = child.stdout.read(size)
        if len(result) != size:
            raise EOFError("decision worker stopped")
        return result

    def close(self):
        for child in self.children:
            if child.poll() is None:
                child.stdin.write(bytes(8))
                child.stdin.close()
            child.stdout.close()
            if child.wait() != 0:
                raise RuntimeError("decision worker failed")


def join(parts):
    return b"".join(U32.pack(len(p)) + p for p in parts)


def separate(data):
    pos = 0
    while pos < len(data):
        size, = U32.unpack_from(data, pos)
        pos += 4
        if pos + size > len(data):
            raise ValueError("truncated field")
        yield data[pos:pos+size]
        pos += size


def inflate(stream):
    obj = zlib.decompressobj(-15)
    data = obj.decompress(stream, MAX)
    if not obj.eof or obj.unused_data or not data:
        return None
    return data


def predict(data, worker):
    if not (16 <= len(data) <= MAX):
        return None
    try:
        raw = inflate(data)
    except zlib.error:
        return None
    if not raw:
        return None
    correction = worker.request(data)
    if not correction or len(correction) >= len(data):
        return None
    if worker.request(raw, correction) != data:
        return None
    return raw, correction


def refilter(image, filters):
    array = np.asarray(image)
    h, w, c = array.shape
    if h != len(filters):
        raise ValueError("filter count")
    values = array.astype(np.int16)
    result = np.empty((h, w*c+1), dtype=np.uint8)
    result[:, 0] = np.frombuffer(filters, "u1")
    prev = np.zeros((w, c), dtype=np.int16)
    for i, mode in enumerate(filters):
        row = values[i]
        left = np.zeros_like(row)
        left[1:] = row[:-1]
        if mode == 0:
            prediction = 0
        elif mode == 1:
            prediction = left
        elif mode == 2:
            prediction = prev
        elif mode == 3:
            prediction = (prev + left) // 2
        elif mode == 4:
            corner = np.zeros_like(row)
            corner[1:] = prev[:-1]
            p = left + prev - corner
            a, b, d = abs(p-left), abs(p-prev), abs(p-corner)
            prediction = np.where((a <= b) & (a <= d), left, np.where(b <= d, prev, corner))
        else:
            raise ValueError("bad filter")
        result[i, 1:] = (row-prediction).reshape(-1)
        prev = row
    return result.tobytes()


def rebuild(encoded, worker):
    tag, data = encoded[:1], encoded[1:]
    if tag == b"B":
        return data
    if tag == b"D":
        raw, corrections = separate(data)
        return worker.request(raw, corrections)
    if tag not in (b"P", b"W"):
        raise ValueError("bad tag")
    pre, sizes, post, wrapper, corrections, raw = separate(data)
    if tag == b"W":
        filters, blob = separate(raw)
        mode = "RGBA" if pre[25] == 6 else "RGB"
        with Image.open(io.BytesIO(blob)) as im:
            raw = refilter(im.convert(mode), filters)
    compressed = wrapper[:2] + worker.request(raw, corrections) + wrapper[2:]
    out = bytearray(pre)
    pos = 0
    for n, in U32.iter_unpack(sizes):
        part = b"IDAT" + compressed[pos:pos+n]
        out.extend(U32.pack(n) + part + U32.pack(zlib.crc32(part)))
        pos += n
    if pos != len(compressed):
        raise ValueError("bad IDAT lengths")
    return bytes(out) + post


def webp_candidate(png, raw, pre):
    if len(pre) < 33 or pre[24] != 8 or pre[25] not in (2, 6) or pre[28]:
        return None
    w, h = struct.unpack_from(">II", pre, 16)
    stride = w * (4 if pre[25] == 6 else 3) + 1
    if not w or not h or max(w, h) > 16383 or stride*h != len(raw):
        return None
    with Image.open(io.BytesIO(png)) as im, io.BytesIO() as buffer:
        im.save(buffer, "WEBP", lossless=True, exact=True, quality=75, method=3)
        return join((raw[::stride], buffer.getvalue()))


def choices(png, worker):
    base = b"B" + png
    stats = Counter()
    parts = dissect(png)
    if parts:
        pre, sizes, post, stream = parts
        outcome = predict(bytes(stream[2:-4]), worker)
        if outcome:
            raw, corrections = outcome
            prefix = join((pre, sizes, post, bytes(stream[:2]+stream[-4:]), corrections))
            trial = b"P" + prefix + join((raw,))
            if rebuild(trial, worker) == png:
                stats.update(exact=1, exact_stream_bytes=len(stream)-6, corrections=len(corrections))
                best = trial
                z = lambda x: len(zstd.compress(x, level=5))
                before, after = z(base), z(trial)
                if after >= before:
                    best = base
                if len(raw) >= 16384:
                    try:
                        wp = webp_candidate(png, raw, pre)
                        if wp:
                            candidate = b"W" + prefix + join((wp,))
                            if z(candidate) < min(before, after) and rebuild(candidate, worker) == png:
                                best = candidate
                                stats["webp"] += 1
                    except (ValueError, OSError, Image.DecompressionBombError):
                        stats["webp_errors"] += 1
                return base, trial if after < before else base, best, trial, stats
    return base, base, base, base, stats


def compare(batch, worker, metrics):
    if not batch:
        return
    costs = []
    for col in range(4):
        stream = join(item[col] for item in batch)
        coded = zstd.compress(stream, level=9)
        costs.append(len(coded)+4)
        if zstd.decompress(coded) != stream:
            raise ValueError("bad group")
    winner = costs.index(min(costs))
    packed = zstd.compress(join(item[winner] for item in batch), level=9)
    decoded = list(separate(zstd.decompress(packed)))
    if len(decoded) != len(batch):
        raise ValueError("missing PNG")
    for encoded, item in zip(decoded, batch):
        if rebuild(encoded, worker) != item[0][1:]:
            raise ValueError("PNG replay failed")
        metrics["selected_"+encoded[:1].decode()] += 1
    metrics.update(groups=1, original=costs[0], rows=min(costs[0], costs[1], costs[3]),
                   chosen=costs[winner], checked=len(batch))


def measure(files, exe, workers):
    start = time.perf_counter()
    worker = Workers(exe)
    metrics = Counter(exact=0, corrections=0, webp=0, original=0, rows=0, chosen=0)
    batch, size = [], 0
    try:
        with ThreadPoolExecutor(workers) as pool:
            for item in pool.map(lambda f: choices(f, worker), files, buffersize=workers+1):
                n = max(map(len, item[:4]))
                if n + size > GROUP:
                    compare(batch, worker, metrics)
                    batch, size = [], 0
                batch.append(item)
                size += n
                metrics.update(item[4])
                metrics.update(files=1, source=len(item[0])-1)
                if metrics["files"] % 500 == 0:
                    print("processed", metrics["files"], flush=True)
            compare(batch, worker, metrics)
    finally:
        worker.close()
    return dict(metrics, seconds=round(time.perf_counter()-start, 3), workers=workers)


def members(path):
    if path.is_dir():
        for f in sorted(path.rglob("*")):
            if f.is_file() and f.suffix.lower() == ".png":
                yield f.read_bytes()
    else:
        with zipfile.ZipFile(path) as archive:
            for e in archive.infolist():
                if e.filename.lower().endswith(".png") and e.file_size <= 64 << 20:
                    yield archive.read(e)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("worker", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    for path in args.inputs:
        print(json.dumps(measure(members(path), args.worker, args.workers)), flush=True)
