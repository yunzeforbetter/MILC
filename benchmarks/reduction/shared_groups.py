"""Cross-group matching on trusted, deduplicated input before sealing the archive."""
from collections import Counter
from compression import zstd
from itertools import batched
import lzma
import struct

import fusion

PREFIX = 2 << 20
BATCH = 4
WINDOW = BATCH * fusion.LIMIT
WORD = struct.Struct("<I")


def plans(frames, features, unique):
    # Update only after each group. No chunk can depend on its own group.
    recent = {}
    previous = []
    for frame in frames:
        _, h, _ = fusion.GROUP.unpack_from(frame)
        order = zstd.decompress(frame[fusion.GROUP.size:fusion.GROUP.size+h])
        ids = [i for i, _ in fusion.ITEM.iter_unpack(order)]
        votes = Counter(recent[x] for i in ids for x in features[i] if x in recent)
        for i in ids:
            for x in features[i]:
                recent[x] = i
        refs = []
        total = 0
        for candidate, _ in votes.most_common():
            length = unique[candidate][1]
            if length >= 8 and total + length <= PREFIX:
                refs.append(candidate)
                total += length
        # Also test the most recent bytes when the stronger matches have
        # already been grouped together by the original similarity ordering.
        for i in reversed(previous):
            if i in votes:
                continue
            length = unique[i][1]
            if total + length > PREFIX:
                break
            if length >= 8:
                refs.append(i)
                total += length
        previous = ids
        yield frame, order, refs[::-1]


def with_prefix(raw, refs, src, unique):
    prefix = bytearray()
    ids = bytearray()
    for i in refs:
        pos, n = unique[i][:2]
        prefix.extend(src[pos:pos+n])
        ids.extend(WORD.pack(i))
    dictionary = zstd.ZstdDict(bytes(prefix), is_raw=True)
    data = zstd.compress(raw, level=9, zstd_dict=dictionary.as_prefix)
    return b"SDCT" + WORD.pack(len(ids)) + ids + data


def restore(frame, offsets, bank):
    n, = WORD.unpack_from(frame, 4)
    if not n or n % WORD.size or n > 4*1024 or n + 8 >= len(frame):
        raise ValueError("invalid prefix recipe")
    cursor = bank.tell()
    data = bytearray()
    for i, in WORD.iter_unpack(frame[8:8+n]):
        if i >= len(offsets) or offsets[i] is None:
            raise ValueError("missing prefix source")
        pos, length = offsets[i]
        if pos + length > cursor or length + len(data) > PREFIX:
            raise ValueError("invalid prefix bounds")
        bank.seek(pos)
        data.extend(fusion.volumes.read_exact(bank, length))
    bank.seek(cursor)
    dictionary = zstd.ZstdDict(bytes(data), is_raw=True)
    return zstd.decompress(frame[8+n:], zstd_dict=dictionary.as_prefix)


def choose(batch, src, unique):
    stats = Counter(groups=len(batch))
    raw = bytearray()
    order = bytearray()
    individual = bytearray()
    for frame, ids, refs in batch:
        base = fusion.tighten(frame)
        stats["baseline"] += len(base)
        count, h, _ = fusion.GROUP.unpack_from(frame)
        start = fusion.GROUP.size + h
        data = zstd.decompress(frame[start:])
        raw.extend(data)
        order.extend(ids)
        if refs:
            stats["prefix_tried"] += 1
            candidate = with_prefix(data, refs, src, unique)
            if start + len(candidate) < len(base):
                selected = fusion.GROUP.pack(count, h, len(candidate)) + frame[fusion.GROUP.size:start] + candidate
                stats["prefix_savings_before_merge"] += len(base) - len(selected)
                stats["prefix_groups"] += 1
                stats["prefix_refs"] += len(refs)
                stats["prefix_metadata"] += 8+WORD.size*len(refs)
                base = selected
        individual.extend(base)
    stats["after_prefix"] = len(individual)
    if len(batch) > 1:
        header = zstd.compress(order, level=5)
        z = zstd.compress(raw, options={zstd.CompressionParameter.compression_level: 12,
                                       zstd.CompressionParameter.window_log: WINDOW.bit_length()-1})
        best = z
        codec = "zstd"
        if len(z) * 100 < len(raw) * 99:
            x = lzma.compress(raw, filters=[dict(id=lzma.FILTER_LZMA2, preset=4, dict_size=WINDOW)])
            if len(x) < len(z):
                best = x
                codec = "xz"
        size = len(header) + len(best) + fusion.GROUP.size
        if size < len(individual):
            stats["merged_"+codec] += 1
            stats["merge_savings"] += len(individual)-size
            stats["prefix_groups"] = stats["prefix_refs"] = stats["prefix_metadata"] = 0
            individual = fusion.GROUP.pack(len(order)//fusion.ITEM.size, len(header), len(best)) + header + best
    stats["selected"] = len(individual)
    return individual, stats


def write(frames, dst, src, unique, features, pool, workers):
    totals = Counter()
    batches = batched(plans(frames, features, unique), BATCH)
    for buf, stats in pool.map(lambda b: choose(b, src, unique), batches, buffersize=workers+1):
        dst.write(buf)
        totals.update(stats)
        if totals["groups"] % 64 == 0:
            print("shared", dict(totals), flush=True)
    return dict(totals)
