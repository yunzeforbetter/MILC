"""Measure PNG reconstruction in a trusted ZIP. No member data is written to disk."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from compression import zstd
import ctypes
import hashlib
import json
from pathlib import Path
import struct
import time
import zipfile
import zlib

SIG = b"\x89PNG\r\n\x1a\n"
U32 = struct.Struct(">I")
ITEM = struct.Struct("<BIII")
LIMIT = 8 << 20
LEVELS = ((1, 0), (3, 2, 4, 5), (6,), (9, 7, 8))


classic = None


def compress(raw, mode, expected=None):
    if not classic:
        return zlib.compress(raw, mode-1)
    capacity = len(raw) + len(raw)//100 + 256
    dst = ctypes.create_string_buffer(capacity)
    n = classic(raw, len(raw), (mode-1) % 10, (mode-1) // 10, dst, capacity,
                expected, len(expected) if expected else 0)
    if n < 0:
        raise ValueError("classic deflate failed")
    return dst[:n]


def dissect(png):
    if not png.startswith(SIG):
        return None
    pos, start, end = 8, None, None
    data = bytearray()
    sizes = bytearray()
    while pos + 12 <= len(png):
        n, = U32.unpack_from(png, pos)
        tag = png[pos+4:pos+8]
        if pos + 12 + n > len(png):
            return None
        if tag == b"IDAT":
            if start is None:
                start = pos
            if end is not None and pos != end:
                return None
            data.extend(png[pos+8:pos+8+n])
            sizes.extend(U32.pack(n))
            end = pos + n + 12
        if tag == b"IEND":
            break
        pos += n + 12
    if len(data) < 6:
        return None
    return png[:start], bytes(sizes), png[end:], data


def rebuild(frame):
    mode, a, b, c = ITEM.unpack_from(frame)
    body = frame[ITEM.size:]
    if not mode:
        return body
    comp = compress(body[a+b+c:], mode)
    out = bytearray(body[:a])
    cursor = 0
    for (n,) in U32.iter_unpack(body[a:a+b]):
        part = b"IDAT" + comp[cursor:cursor+n]
        out.extend(U32.pack(n) + part + U32.pack(zlib.crc32(part)))
        cursor += n
    if cursor != len(comp):
        raise ValueError("invalid reconstructed length")
    out.extend(body[a+b:a+b+c])
    return bytes(out)


def try_png(png):
    unchanged = ITEM.pack(0, 0, 0, 0) + png
    parts = dissect(png)
    if not parts:
        return unchanged, unchanged, False
    pre, sizes, post, data = parts
    try:
        dec = zlib.decompressobj()
        raw = dec.decompress(data, 32 << 20)
        if not dec.eof or dec.unused_data:
            return unchanged, unchanged, False
    except zlib.error:
        return unchanged, unchanged, False
    data = bytes(data)
    modes = [1+lv+strategy for strategy in ((0, 10) if classic else (0,))
             for lv in LEVELS[data[1] >> 6]]
    for mode in modes:
        if compress(raw, mode, data) == data:
            trial = ITEM.pack(mode, len(pre), len(sizes), len(post)) + pre + sizes + post + raw
            if rebuild(trial) == png:
                return unchanged, trial, True
    return unchanged, unchanged, False


def frame_cost(items):
    sizes = b"".join(U32.pack(len(item)) for item in items)
    raw = U32.pack(len(items)) + sizes + b"".join(items)
    compressed = zstd.compress(raw, level=9)
    if zstd.decompress(compressed) != raw:
        raise ValueError("group check failed")
    return 4 + len(compressed)


def compare(a, b, stats):
    if not a:
        return
    before = frame_cost(a)
    after = before if all(x is y for x, y in zip(a, b)) else frame_cost(b)
    stats.update(groups=1, baseline=before, recompression=after, best=min(before, after),
                 savings=max(0, before-after), wins=int(after < before))


def unique_png(archive, ids, stats):
    seen = {}
    for entry in archive.infolist():
        if Path(entry.filename).suffix.lower() != ".png":
            continue
        if entry.compress_type != zipfile.ZIP_STORED or entry.file_size > 64 << 20:
            stats.update(skipped=1, skipped_bytes=entry.compress_size)
            continue
        png = archive.read(entry)
        stats.update(files=1, source=len(png))
        digest = hashlib.sha256(png).digest()
        prev = seen.get(digest)
        if prev is not None and archive.read(prev[1]) == png:
            ids.extend(U32.pack(prev[0]))
            stats.update(duplicates=1, duplicate_bytes=len(png))
            continue
        seen[digest] = stats["unique"], entry
        ids.extend(U32.pack(stats["unique"]))
        stats.update(unique=1, unique_bytes=len(png))
        yield png


def measure(path, workers):
    start = time.perf_counter()
    stats = Counter(skipped=0, duplicates=0, exact=0, exact_bytes=0, savings=0)
    ids = bytearray()
    a, b, total = [], [], 0
    with zipfile.ZipFile(path) as archive, ThreadPoolExecutor(workers) as pool:
        trials = pool.map(try_png, unique_png(archive, ids, stats), buffersize=workers*2)
        for src, test, exact in trials:
            size = max(len(src), len(test))
            if total + size > LIMIT:
                compare(a, b, stats)
                a, b, total = [], [], 0
            a.append(src)
            b.append(test)
            total += size
            if exact:
                stats.update(exact=1, exact_bytes=len(src)-ITEM.size)
    compare(a, b, stats)
    common = len(zstd.compress(ids, level=9)) + 4
    stats.update(index=common, baseline=common, recompression=common, best=common)
    return dict(stats, workers=workers, seconds=round(time.perf_counter()-start, 3),
                zlib="classic" if classic else zlib.ZLIB_RUNTIME_VERSION)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("zip", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--classic", type=Path, help="trusted locally built classic library")
    args = parser.parse_args()
    if args.classic:
        classic = ctypes.CDLL(str(args.classic.resolve())).png_compress
        classic.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_int, ctypes.c_int,
                            ctypes.c_void_p, ctypes.c_uint, ctypes.c_char_p, ctypes.c_uint]
        classic.restype = ctypes.c_int
    print(json.dumps(measure(args.zip, args.workers), indent=2))
