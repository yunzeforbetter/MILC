"""Read-only ZIP probes for trusted local corpora. Nothing is extracted by member name."""
from collections import Counter
from compression import zstd
import argparse
import io
import json
from pathlib import Path
import struct
import time
import zipfile
import zlib

from decisions import Workers, predict, join, separate, rebuild, measure, MAX

WINDOW = 8 << 20


def embedded(buf):
    if buf.startswith(b"PK\x03\x04"):
        with zipfile.ZipFile(io.BytesIO(buf)) as archive:
            for item in sorted(archive.infolist(), key=lambda x: x.header_offset):
                if (item.compress_type == zipfile.ZIP_DEFLATED and not item.flag_bits & 1
                        and item.file_size < MAX):
                    a, b = struct.unpack_from("<HH", buf, item.header_offset+26)
                    start = item.header_offset + 30 + a + b
                    yield start, start + item.compress_size
    elif buf.startswith(b"\x1f\x8b\x08"):
        flags, pos = buf[3], 10
        if flags & 4:
            pos += 2 + struct.unpack_from("<H", buf, pos)[0]
        for flag in (8, 16):
            if flags & flag:
                pos = buf.index(b"\x00", pos) + 1
        if flags & 2:
            pos += 2
        yield pos, len(buf)-8
    elif len(buf) >= 6 and buf[0] == 120 and int.from_bytes(buf[:2], "big") % 31 == 0:
        yield 2, len(buf)-4


def unpack_parts(frame, worker):
    if frame[:1] == b"B":
        return frame[1:]
    if frame[:1] != b"N":
        raise ValueError("unknown composite")
    return b"".join(rebuild(item, worker) for item in separate(frame[1:]))


def trial(buf, worker, stats):
    raw = b"B"+buf
    try:
        ranges = list(embedded(buf))
    except (IndexError, ValueError, struct.error, zipfile.BadZipFile, NotImplementedError):
        return raw, raw
    parts, pos, expanded = [], 0, 0
    for start, end in ranges:
        if not pos <= start < end <= len(buf):
            return raw, raw
        if expanded >= MAX:
            break
        outcome = predict(buf[start:end], worker)
        if outcome:
            data, correction = outcome
            parts.extend((b"B"+buf[pos:start], b"D"+join((data, correction))))
            pos = end
            expanded += len(data)
            stats.update(streams=1, stream_bytes=end-start, corrections=len(correction))
    if not parts:
        return raw, raw
    test = b"N" + join([*parts, b"B"+buf[pos:]])
    if unpack_parts(test, worker) != buf:
        raise ValueError("container mismatch")
    return raw, test


def compare(batch, worker, stats):
    if not batch:
        return
    frames = [zstd.compress(join(x[col] for x in batch), level=9) for col in range(2)]
    winner = min(frames, key=len)
    restored = list(separate(zstd.decompress(winner)))
    if len(restored) != len(batch):
        raise ValueError("missing members")
    for actual, (raw, _) in zip(restored, batch):
        if unpack_parts(actual, worker) != raw[1:]:
            raise ValueError("wrong member")
    stats.update(original=len(frames[0])+4, trial=len(frames[1])+4,
                 chosen=len(winner)+4, groups=1, checked=len(batch))


def inspect(path, exe):
    start = time.perf_counter()
    stats = Counter(original=0, chosen=0, streams=0, checked=0)
    worker = Workers(exe)
    batch, n = [], 0
    try:
        with zipfile.ZipFile(path) as archive:
            for e in archive.infolist():
                stats.update(members=1, total=e.file_size)
                if e.is_dir() or e.flag_bits & 1:
                    continue
                with archive.open(e) as src:
                    head = src.read(12)
                    if head.startswith(b"PK\x03\x04"):
                        kind = "zip"
                    elif head.startswith(b"\x1f\x8b\x08"):
                        kind = "gzip"
                    elif len(head) > 5 and head[0] == 120 and int.from_bytes(head[:2], "big") % 31 == 0:
                        kind = "zlib_hint"
                    else:
                        continue
                    stats.update({kind: 1, kind+"_bytes": e.file_size})
                    if e.file_size > MAX:
                        stats.update(skipped=1, skipped_bytes=e.file_size)
                        continue
                    raw = head + src.read()
                a, b = trial(raw, worker, stats)
                if n + max(len(a), len(b)) > WINDOW:
                    compare(batch, worker, stats)
                    batch, n = [], 0
                batch.append((a, b))
                n += max(len(a), len(b))
            compare(batch, worker, stats)
    finally:
        worker.close()
    return dict(stats, seconds=round(time.perf_counter()-start, 3))


def png_sample(path, rate):
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            if (item.filename.lower().endswith(".png") and item.file_size <= 64 << 20
                    and item.CRC % rate == 0):
                yield archive.read(item)


def probe(archive, exe, workers=4, rate=16):
    if rate < 1 or workers < 1:
        raise ValueError("rate and workers must be positive")
    nested = inspect(archive, exe)
    print("nested", json.dumps(nested), flush=True)
    png = measure(png_sample(archive, rate), exe, workers)
    print("png", json.dumps(png), flush=True)
    return dict(nested=nested, png=png, rate=rate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("worker", type=Path)
    parser.add_argument("--rate", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(probe(args.archive, args.worker, args.workers, args.rate)))
