"""Trusted, local-only experiment. Do not use this reader for downloaded archives."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from compression import zstd
from pathlib import Path
import hashlib
import io
import json
import lzma
import shutil
import struct
import tempfile
import time

from PIL import Image
import numpy as np

import fusion
from fusion import volumes, pixels
import updates

LENGTH = struct.Struct("<I")
TAG = b"IMGLAYER"
CHUNK = 8 << 20


def webp(data, w, h, mode):
    with Image.frombytes(mode, (w, h), data) as image, io.BytesIO() as f:
        image.save(f, "WEBP", lossless=True, exact=True, method=3, quality=75)
        return f.getvalue()


def planes(raw, c):
    values = np.frombuffer(raw, "u1").reshape(-1, c)
    return values[:, :3].tobytes(), values[:, 3].tobytes() if c == 4 else b""


def combine(color, alpha):
    if not alpha:
        return color
    rgb = np.frombuffer(color, "u1").reshape(-1, 3)
    data = np.empty((len(rgb), 4), dtype="u1")
    data[:, :3] = rgb
    data[:, 3] = np.frombuffer(alpha, "u1")
    return data.tobytes()


def split_image(inp, rest):
    rows, layout = [], []
    with inp.open("rb") as src, rest.open("xb") as dst:
        for tag, width, c, offset, size in pixels.spans(inp):
            if not c or width // c > 16383:
                layout.append((tag, width, 0, dst.tell(), size))
                while size:
                    n = min(CHUNK, size)
                    dst.write(volumes.read_exact(src, n))
                    size -= n
                continue
            src.seek(size, 1)
            step = min(16383, max(1, CHUNK // width)) * width
            for i in range(0, size, step):
                rows.append((offset+i, min(step, size-i), width, c))
    return rows, layout


def offer(src, row, refs):
    pos, n, width, c = row
    data = src[pos:pos+n]
    w, h = width // c, n // width
    color, alpha = planes(data, c)
    together = webp(data, w, h, "RGBA" if c == 4 else "RGB")
    options = {b"W": together, b"Z": zstd.compress(data, level=9)}
    modes = [pixels.px.PLAIN, pixels.px.GRADIENT, pixels.px.PLANES, pixels.px.LEFT]
    sample = data[:max(1, 131072 // width) * width]
    best = min(modes, key=lambda m: len(zstd.compress(pixels.px.transform(sample, m, width, c), level=2)))
    trial = pixels.px.transform(data, best, width, c)
    options[b"X"] = bytes([best]) + lzma.compress(trial, preset=4)
    baseline = min(len(v) for v in options.values())
    if alpha or refs[0] is not None:
        parts = bytearray()
        for raw, ref, mode in zip((color, alpha), refs, ("RGB", "L")):
            if not raw:
                continue
            if ref is not None:
                parts.extend(b"R" + LENGTH.pack(ref))
            else:
                wp = webp(raw, w, h, mode)
                z = zstd.compress(raw, level=9)
                marker, buf = (b"W", wp) if len(wp) <= len(z) else (b"Z", z)
                parts.extend(marker + LENGTH.pack(len(buf)) + buf)
        options[b"S"] = bytes(parts)
    kind, payload = min(options.items(), key=lambda kv: len(kv[1]))
    stats = Counter(strips=1, source=n, whole_bytes=baseline+5, best_bytes=len(payload)+5,
                    webp_bytes=len(together)+5, split_saved=baseline-len(payload))
    stats[kind.decode()] += 1
    if kind == b"S":
        stats["color_refs"] += int(refs[0] is not None)
        stats["alpha_refs"] += int(refs[1] is not None)
    return kind + LENGTH.pack(len(payload)) + payload, stats


def nominate(src, rows):
    seen = {}
    for i, row in enumerate(rows):
        pos, n, width, c = row
        refs = []
        for channel, layer in enumerate(planes(src[pos:pos+n], c)):
            ref = None
            if layer:
                key = (channel, width // c, n // width, hashlib.sha256(layer).digest())
                ref = seen.get(key)
                if ref is not None:
                    a, b, _, channels = rows[ref]
                    if planes(src[a:a+b], channels)[channel] != layer:
                        ref = None
                seen.setdefault(key, i)
            refs.append(ref)
        yield row, refs


def encode_images(inp, rows, dst, workers):
    stats = Counter()
    with inp.open("rb") as f, fusion.mmap.mmap(f.fileno(), 0, access=fusion.mmap.ACCESS_READ) as src:
        with ThreadPoolExecutor(workers) as pool:
            jobs = pool.map(lambda a: offer(src, *a), nominate(src, rows), buffersize=workers+1)
            for frame, counts in jobs:
                dst.write(frame)
                stats.update(counts)
                if stats["strips"] % 100 == 0:
                    print("TGA", stats["strips"], len(rows), stats["best_bytes"], flush=True)
    return dict(stats)


def read_image(stream, shape, mode):
    with Image.open(io.BytesIO(stream)) as im:
        volumes.check(im.size == shape, "bad dimensions")
        return im.convert(mode).tobytes()


def decode_image(f, row, past, out):
    pos, n, width, c = row
    shape = width // c, n // width
    tag = volumes.read_exact(f, 1)
    size, = LENGTH.unpack(volumes.read_exact(f, 4))
    body = volumes.read_exact(f, size)
    if tag == b"W":
        return read_image(body, shape, "RGBA" if c == 4 else "RGB")
    if tag == b"Z":
        return zstd.decompress(body)
    if tag == b"X":
        return pixels.px.transform(lzma.decompress(body[1:]), body[0], width, c, True)
    volumes.check(tag == b"S", "bad image command")
    src = io.BytesIO(body)
    layers = []
    for k in range(2 if c == 4 else 1):
        mode = volumes.read_exact(src, 1)
        count, = LENGTH.unpack(volumes.read_exact(src, 4))
        if mode == b"R":
            volumes.check(count < len(past), "unknown base")
            offset, length, old_width, channels = past[count]
            volumes.check((old_width // channels, length // old_width) == shape, "reference shape")
            out.seek(offset)
            plane = planes(volumes.read_exact(out, length), channels)[k]
            out.seek(pos)
        elif mode == b"Z":
            plane = zstd.decompress(volumes.read_exact(src, count))
        else:
            volumes.check(mode == b"W", "bad plane command")
            plane = read_image(volumes.read_exact(src, count), shape, "L" if k else "RGB")
        volumes.check(len(plane) == n // c * (1 if k else 3), "plane size")
        layers.append(plane)
    volumes.check(not src.read(1), "plane trailing data")
    return combine(layers[0], layers[1] if c == 4 else b"")


def pack(inp, work, gear, metadata, workers):
    rest = work / 'other'
    rows, layout = split_image(inp, rest)
    other, stats, groups = fusion.encode(rest, work, gear, workers, layout, deep=True)
    rest.unlink()
    recipe = dict(info=metadata, rows=rows, rest_size=other.stat().st_size)
    result = work / 'candidate'
    with result.open('xb') as dst:
        dst.write(volumes.header(TAG, recipe))
        cost = dst.tell()
        with other.open('rb') as src:
            shutil.copyfileobj(src, dst, CHUNK)
        other.unlink()
        images = encode_images(inp, rows, dst, workers)
    return result, dict(other=stats, groups=groups, recipe=cost, images=images,
                        plain=result.stat().st_size)


def unpack(path, work):
    with path.open('rb') as f:
        recipe = volumes.read_header(f, TAG)
        other = work / 'nonimage'
        remaining = recipe['rest_size']
        with other.open('xb') as dest:
            while remaining:
                n = min(CHUNK, remaining)
                dest.write(volumes.read_exact(f, n))
                remaining -= n
        rest = fusion.recover(other, work)
        other.unlink()
        original = work / 'rebuilt.zip'
        past = []
        with rest.open('rb') as src, original.open('x+b') as dst:
            for row in recipe['rows']:
                start = row[0]
                volumes.check(start >= dst.tell(), 'layout order')
                while dst.tell() < start:
                    dst.write(volumes.read_exact(src, min(CHUNK, start-dst.tell())))
                data = decode_image(f, row, past, dst)
                volumes.check(len(data) == row[1], 'strip length')
                dst.write(data)
                past.append(row)
            shutil.copyfileobj(src, dst, CHUNK)
        volumes.check(not f.read(1), 'trailing bytes')
        rest.unlink()
        info = recipe['info']
        volumes.check(original.stat().st_size == info['zip_size'] and
                      volumes.sha(original) == info['zip_sha'], 'ZIP verification')
        return original, info


def replay(sealed, key, work, stats, report, output=None, expected=None):
    check = work / 'readback'
    volumes.pp._decrypt_file(sealed, check, key, None, None)
    t = time.perf_counter()
    rebuilt, saved = unpack(check, work)
    check.unlink()
    if expected is not None:
        volumes.check(saved == expected, 'unexpected metadata')
    volumes.validate(saved['envelope'])
    stats.update(verified_zip=True, decode_zip=round(time.perf_counter()-t, 3))
    report(stats)
    t = time.perf_counter()
    raw = updates.recompress(rebuilt, saved, work)
    volumes.check(volumes.sha(raw) == saved['raw'], 'original compression stream mismatch')
    stats.update(verified_pre_encryption=True, recompress_seconds=round(time.perf_counter()-t, 3))
    report(stats)
    t = time.perf_counter()
    encrypted = work / 'replay'
    updates.replay_original(saved, raw, key, encrypted)
    target = work / 'render'
    with encrypted.open('rb') as f:
        volumes.render(saved['envelope'], f, target, verify_only=output is None)
    stats.update(verified_volumes=len(saved['envelope']['parts']),
                 render_seconds=round(time.perf_counter()-t, 3))
    if output is not None:
        volumes.publish(target, output)


def check_encrypted(package, gear, key, work, report, workers=6, output=None):
    start = time.perf_counter()
    info, inp = updates.unpack(package, work/'source', key)
    volumes.check(info['method'] != 'px25', 'requires a plain ZIP or a reproducible XZ/gzip stream')
    print('authenticated', info['method'], info['zip_size'], flush=True)
    t = time.perf_counter()
    candidate, stats = pack(inp, work, gear, info, workers)
    inp.unlink()
    sealed = work/'sealed'
    volumes.pp._encrypt_file(candidate, sealed, key, None, None)
    candidate.unlink()
    stats.update(encrypted=sealed.stat().st_size, encode=round(time.perf_counter()-t, 3),
                 verified_zip=False, verified_volumes=0, method=info['method'])
    report(stats)
    replay(sealed, key, work, stats, report, expected=info)
    if output is not None:
        volumes.publish(sealed, output)
    stats.update(elapsed=round(time.perf_counter()-start, 3))
    report(stats)


def run(package, key, report, gear=None, workers=6, output=None, restore=False):
    if output is not None:
        output = volumes.destination(output, [package])
    volumes.check(restore or (gear is not None and gear.is_file() and workers > 0), 'check gear and workers')
    with tempfile.TemporaryDirectory(dir=output.parent if output else None) as folder:
        work = Path(folder)
        if restore:
            stats = {}
            replay(package, key, work, stats, report, output=output)
            report(stats)
        else:
            check_encrypted(package, gear, key, work, report, workers, output)


if __name__ == '__main__':
    import argparse
    import getpass
    import warnings
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package', type=Path)
    parser.add_argument('gear', type=Path, nargs='?')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--output', type=Path, help='new archive, or new PNG directory for --restore')
    parser.add_argument('--restore', action='store_true', help='read a trusted experimental archive')
    args = parser.parse_args()
    if args.restore == (args.gear is not None) or args.workers < 1:
        parser.error('Pass gear for encoding only, and a positive worker count')
    warnings.simplefilter('error', getpass.GetPassWarning)
    run(args.package, getpass.getpass(), lambda s: print(json.dumps(s), flush=True),
        args.gear, args.workers, args.output, args.restore)
