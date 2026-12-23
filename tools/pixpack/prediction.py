"""Optional predictive group candidates. Original group encoding always competes."""
import lzma
import re
import struct
import zlib
from collections import Counter
from compression import zstd

import numpy as np
import pixel_archive as px

ZHEADER = re.compile(rb'\x78[\x01\x5e\x9c\xda]')
MAX_KEYS = 600_000


def similarity(data, offset, serial, anchors):
    """Vote using distributed probes. The vote only nominates a base."""
    n = len(data)
    if n < 4096:
        return None
    votes = Counter()
    for i in range(8):
        pos = (n - 64) * i // 7
        sample = data[pos:pos+64]
        if sample == sample[:4] * 16:
            continue
        key = (n, i, zlib.crc32(sample))
        old = anchors.get(key)
        if old:
            votes[old] += 1
        if old or len(anchors) < MAX_KEYS:
            anchors[key] = (serial, offset)
    if votes:
        match, count = votes.most_common(1)[0]
        if count >= 2:
            return match
    return None


def residuals(raw, matches, path):
    out = bytearray(raw)
    records = bytearray()
    used = 0
    with path.open('rb') as f:
        for start, n, ref, offset in matches:
            f.seek(offset)
            base = f.read(n)
            if len(base) != n:
                raise ValueError('引用的原始数据长度变化')
            part = raw[start:start+n]
            xor = np.bitwise_xor(np.frombuffer(part, 'u1'), np.frombuffer(base, 'u1')).tobytes()
            if len(zstd.compress(xor, level=1)) + 32 < len(zstd.compress(part, level=1)):
                records.extend(struct.pack('<II', start, ref))
                out[start:start+n] = xor
                used += n
    if records:
        return bytes(records + out), used


def png_chain(data, start):
    pos = start
    chunks = []
    while pos + 12 <= len(data) and data[pos+4:pos+8] == b'IDAT':
        length, = struct.unpack_from('>I', data, pos)
        end = pos + 12 + length
        if end > len(data) or len(chunks) >= 8192:
            return None
        if zlib.crc32(data[pos+4:end-4]) != struct.unpack_from('>I', data, end-4)[0]:
            return None
        chunks.append(data[pos+8:end-4])
        pos = end
    if chunks:
        return b''.join(chunks), [len(c) for c in chunks], pos


def predict(blob, limit, embedded):
    """FLEVEL hints search order only. Never assume it determines an encoder."""
    if len(blob) < 96 or limit <= 0:
        return None
    try:
        d = zlib.decompressobj()
        raw = d.decompress(blob, limit + 1)
    except zlib.error:
        return None
    if not d.eof or not raw or len(raw) > limit or (not embedded and d.unused_data):
        return None
    packed = len(blob) - len(d.unused_data)
    if packed < 96:
        return None
    window = max(9, (blob[0] >> 4) + 8)
    levels = ((1, 0), (3, 2, 4, 5), (6,), (9, 7, 8))[blob[1] >> 6]
    for mem in (8, 9, 7):
        for level in levels:
            if px.deflate_bytes(raw, level, window, mem) == blob[:packed]:
                return raw, packed, level, window, mem
        if len(raw) > 2 << 20:
            break
    return None


def streams(data, png):
    pos = cursor = count = packed_total = 0
    recipe = bytearray(4)
    # Only try a bounded number of false positives in arbitrary binary inputs.
    attempts = 0
    view = memoryview(data)
    while count < 8192 and attempts < (8192 if png else 384):
        if png:
            marker = data.find(b'IDAT', pos)
            if marker < 0:
                break
            pos = marker + 4
            start = marker - 4
            if start < cursor:
                continue
            chain = png_chain(data, start)
            if not chain:
                continue
            blob, parts, pos = chain
        else:
            m = ZHEADER.search(data, pos)
            if not m:
                break
            start = m.start()
            pos = start + 2
            blob, parts = view[start:], []
        attempts += 1
        room = px.RECIPE_LIMIT - len(recipe) - (start - cursor) - px.STREAM.size - 4 * len(parts)
        if room <= 0:
            break
        result = predict(blob, min(room, 12 << 20), not png)
        if not result:
            continue
        raw, packed, level, window, mem = result
        if not png:
            pos = start + packed
        recipe.extend(px.STREAM.pack(start-cursor, len(raw), packed, level, window, mem, len(parts)))
        recipe.extend(view[cursor:start])
        for length in parts:
            recipe.extend(px.U32.pack(length))
        recipe.extend(raw)
        cursor = pos
        count += 1
        packed_total += packed
    if count and len(recipe) + len(data) - cursor <= px.RECIPE_LIMIT:
        recipe.extend(view[cursor:])
        px.U32.pack_into(recipe, 0, count)
        return bytes(recipe), packed_total, count


def compress(raw, branch=None):
    filters = [{'id': branch}] if branch else []
    filters.append({'id': lzma.FILTER_LZMA2, 'preset': 5,
                    'dict_size': min(px.BLOCK, max(65536, 1 << (len(raw)-1).bit_length()))})
    return lzma.compress(raw, filters=filters)


def compete(item, legacy, path):
    raw, _, _, tag, matches = item
    original, size, mode = legacy
    best, metrics = original, Counter()
    def offer(data, transform, stride, label, covered, hits=0):
        nonlocal best, mode, metrics
        if len(data) + px.GROUP.size < len(best):
            mode = transform
            best = px.GROUP.pack(size, len(data), stride, mode, 0) + data
            metrics = Counter({label+'_coverage': covered, label+'_gain': len(original)-len(best)})
            if hits:
                metrics['streams_used'] = hits
    if matches:
        delta = residuals(raw, matches, path)
        if delta:
            recipe, used = delta
            offer(compress(recipe), px.RESIDUAL, len(recipe), 'residual', used)
    if tag in ('.dll', '.exe', '.so') and size >= 4096:
        branch = lzma.FILTER_ARM if tag == '.so' else lzma.FILTER_X86
        offer(compress(raw, branch), px.PLAIN, 0, 'branch', size)
    if tag not in ('', 'tga') and size >= 256:
        png = tag == '.png' or b'\x89PNG\r\n\x1a\n' in raw
        found = streams(raw, png)
        if found:
            recipe, used, count = found
            offer(compress(recipe), px.DEFLATE, len(recipe), 'deflate', used, count)
    # A high-entropy three-window sample can miss very compressible regions.
    if len(original) == px.GROUP.size + size and size >= 65536:
        if len(zstd.compress(raw, level=1)) < size * .995:
            offer(compress(raw), px.PLAIN, 0, 'rescue', size)
    metrics['legacy_group_bytes'] = len(original)
    return best, size, mode, metrics
