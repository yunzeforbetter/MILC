"""Inspect overlap in a local trusted ZIP. Store only aggregate counts."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import time
import zipfile
import zlib

from png_trial import LIMIT, U32, dissect, frame_cost, unique_png


def inspect(png):
    parts = dissect(png)
    if not parts:
        return None
    pre, _, _, data = parts
    stream = zlib.decompressobj()
    try:
        rows = stream.decompress(data, 64 << 20)
    except zlib.error:
        return None
    if not stream.eof or stream.unused_data:
        return None
    # The digest of the filtered bytes alone does not imply equal RGBA pixels.
    ancillary = Counter()
    texts = []
    pos = 8
    while pos + 12 <= len(png):
        n, = U32.unpack_from(png, pos)
        tag = png[pos+4:pos+8]
        if pos+n+12 > len(png):
            break
        if tag != b'IDAT':
            name = tag.decode('ascii') if tag.isalpha() else 'unknown'
            ancillary[name] += n
            if tag == b'iTXt':
                texts.append(png[pos+8:pos+8+n])
        pos += n + 12
        if tag == b'IEND':
            ancillary['trailing'] += len(png) - pos
            break
    return (texts, ancillary, hashlib.sha256(data).digest(), hashlib.sha256(rows).digest(),
            len(png), len(data), len(rows), data[:2].hex(), pre[24:26].hex())


def measure(path, workers):
    start = time.perf_counter()
    results, headers, formats = Counter(), Counter(), Counter()
    ids, raw = set(), set()
    non_idat = Counter()
    batch, total = [], 0
    with zipfile.ZipFile(path) as archive, ThreadPoolExecutor(workers) as pool:
        for row in pool.map(inspect, unique_png(archive, bytearray(), results), buffersize=2*workers):
            if row is None:
                results.update(unrecognized=1)
                continue
            texts, extra, comp, scan, size, n, m, magic, fmt = row
            for payload in texts:
                if batch and total + len(payload) > LIMIT:
                    results.update(itxt_packed=frame_cost(batch), itxt_groups=1)
                    batch, total = [], 0
                batch.append(payload)
                total += len(payload)
                results.update(itxt_chunks=1)
            non_idat.update(extra)
            headers[magic] += 1
            formats[fmt] += 1
            results.update(parsed=1, idat_bytes=n, row_bytes=m, remainder=size-n)
            if comp in ids:
                results.update(same_idat=1, same_idat_bytes=n)
            if scan in raw:
                results.update(same_rows=1, same_rows_idat_bytes=n)
            ids.add(comp)
            raw.add(scan)
    if batch:
        results.update(itxt_packed=frame_cost(batch), itxt_groups=1)
    return dict(results, zlib_headers=dict(headers), png_depth_and_type=dict(formats),
                top_non_idat_payloads=dict(non_idat.most_common(10)),
                seconds=round(time.perf_counter()-start, 3), workers=workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("zip", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(measure(args.zip, args.workers), indent=2))
