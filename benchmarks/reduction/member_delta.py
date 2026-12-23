"""Trusted ZIP experiment. Bind an offset recipe to an exact, already present base."""
import argparse
from compression import zstd
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import decisions
import json
from pathlib import Path
import shutil
import struct
import tempfile
import time
import zipfile

import hybrid
from fusion import volumes
from delta_trial import base_from_target, BLOCK

HEAD = struct.Struct("<8s32s32sQQ")
REF = struct.Struct("<QQQ")


def layout(path):
    with zipfile.ZipFile(path) as z, path.open("rb") as src:
        for item in sorted(z.infolist(), key=lambda e: e.header_offset):
            if item.is_dir() or item.compress_type != 0 or not item.file_size:
                continue
            src.seek(item.header_offset)
            header = volumes.read_exact(src, 30)
            a, b = struct.unpack_from("<HH", header, 26)
            yield item.filename, item.header_offset+30+a+b, item.file_size, item.CRC


def same(old, src, offset, start, n):
    old.seek(offset)
    src.seek(start)
    while n:
        count = min(BLOCK, n)
        if volumes.read_exact(old, count) != volumes.read_exact(src, count):
            return False
        n -= count
    return True


def copy(src, dst, n):
    while n:
        count = min(n, BLOCK)
        dst.write(volumes.read_exact(src, count))
        n -= count


def make(base, target, archive, tmp, gear, workers, worker, shared=False):
    members = {(name, n, crc): pos for name, pos, n, crc in layout(base)}
    refs = bytearray()
    images, png, candidates = [], [], []
    with base.open("rb") as old, target.open("rb") as src:
        for name, start, n, crc in layout(target):
            off = members.get((name, n, crc))
            if off is not None and same(old, src, off, start, n):
                refs.extend(REF.pack(start, off, n))
            elif name.lower().endswith(".png") and n <= decisions.MAX:
                candidates.append((start, n))
            elif name.lower().endswith(".tga") and n >= 18:
                src.seek(start)
                h = volumes.read_exact(src, 18)
                w, height = struct.unpack_from("<HH", h, 12)
                c = h[16]//8
                pre = 18+h[0]
                size = w*height*c
                if (h[1:3] == b"\x00\x02" and h[16] in (24, 32) and 0 < w <= 16383
                        and 0 < size <= n-pre):
                    step = min(16383, BLOCK//(w*c))*w*c
                    for i in range(0, size, step):
                        images.append((start+pre+i, min(size-i, step), w*c, c))
    def evaluate(row):
        start, n = row
        with target.open("rb") as source:
            source.seek(start)
            selected = decisions.choices(volumes.read_exact(source, n), worker)[2]
        return selected if selected[:1] != b"B" else None

    rest = tmp/"rest"
    skip = [(a, n, False) for a, _, n in REF.iter_unpack(refs)]
    skip += [(a, n, False) for a, n, _, _ in images]
    skip += [(a, n, True) for a, n in candidates]
    with (target.open("rb") as f, rest.open("xb") as out,
          ThreadPoolExecutor(workers) as pool):
        coded = pool.map(evaluate, candidates, buffersize=workers+1)
        cursor = 0
        for start, n, is_png in sorted(skip):
            volumes.check(cursor <= start, "invalid ZIP offsets")
            f.seek(cursor)
            copy(f, out, start-cursor)
            cursor = start+n
            if is_png:
                result = next(coded)
                if result is None:
                    copy(f, out, n)
                else:
                    png.append((start, n, len(result)))
                    out.write(result)
        f.seek(cursor)
        shutil.copyfileobj(f, out, BLOCK)
    payload, detail, _ = hybrid.fusion.encode(rest, tmp, gear, workers,
                                               [("",0,0,0,rest.stat().st_size)], deep=True, shared=shared)
    recipe = zstd.compress(struct.pack("<I", len(refs))+refs+json.dumps([images, png]).encode(), level=12)
    with archive.open("xb") as f:
        f.write(HEAD.pack(b"DELTAMEM", bytes.fromhex(volumes.sha(base)),
                          bytes.fromhex(volumes.sha(target)), len(recipe), payload.stat().st_size))
        f.write(recipe)
        with payload.open("rb") as src:
            shutil.copyfileobj(src, f, BLOCK)
        counts = hybrid.encode_images(target, images, f, workers)
    stats = dict(references=len(refs)//REF.size, recipe=len(recipe), other=detail["trial"],
                 images=counts, png=len(png), png_candidates=len(candidates), compact=archive.stat().st_size)
    if shared:
        stats["groups"] = detail["shared"]
    return stats


def replay(base, archive, tmp, worker):
    with archive.open("rb") as f:
        magic, a, b, size, rest = HEAD.unpack(volumes.read_exact(f, HEAD.size))
        volumes.check(magic == b"DELTAMEM" and volumes.sha(base) == a.hex(), "base mismatch")
        recipe = zstd.decompress(volumes.read_exact(f, size))
        n, = struct.unpack_from("<I", recipe)
        refs = list(REF.iter_unpack(recipe[4:4+n]))
        images, png = json.loads(recipe[4+n:])
        other = tmp/"other_data"
        with other.open("xb") as out:
            copy(f, out, rest)
        literals = hybrid.fusion.recover(other, tmp)
        dest = tmp/"target.zip"
        past = []
        with dest.open("x+b") as dst, base.open("rb") as src, literals.open("rb") as data:
            for row in sorted(refs+images+[p+[0,0] for p in png], key=lambda x: x[0]):
                volumes.check(row[0] >= dst.tell(), "overlapping reference")
                copy(data, dst, row[0]-dst.tell())
                if len(row) == 3:
                    src.seek(row[1])
                    copy(src, dst, row[2])
                elif len(row) == 5:
                    restored = decisions.rebuild(volumes.read_exact(data, row[2]), worker)
                    volumes.check(len(restored) == row[1], "PNG size")
                    dst.write(restored)
                else:
                    strip = hybrid.decode_image(f, row, past, dst)
                    volumes.check(len(strip) == row[1], "wrong strip size")
                    dst.write(strip)
                    past.append(row)
            shutil.copyfileobj(data, dst, BLOCK)
        volumes.check(not f.read(1) and volumes.sha(dest) == b.hex(), "target mismatch")


def measure(target, gear, exe, percent, workers=5, shared=False):
    t = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        base, patch = tmp/"base.zip", tmp/"patch"
        files, size = base_from_target(target, base, percent)
        with closing(decisions.Workers(exe)) as worker:
            stats = make(base, target, patch, tmp, gear, workers, worker, shared=shared)
        with closing(decisions.Workers(exe)) as worker:
            replay(base, patch, tmp, worker)
        stats.update(base=base.stat().st_size, omitted=files, omitted_bytes=size,
                     percent=percent, verified_zip=True, seconds=round(time.perf_counter()-t, 3))
        return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("zip", type=Path)
    parser.add_argument("gear", type=Path)
    parser.add_argument("worker", type=Path)
    parser.add_argument("--percent", type=int, default=5, choices=range(101))
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--shared", action="store_true", help="try cross-group dictionaries")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    print(json.dumps(measure(args.zip, args.gear, args.worker, args.percent, args.workers, args.shared)))
