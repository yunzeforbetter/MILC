"""Bounded COPY / literal / sparse XOR stream over the original ZIP bytes."""
import hashlib
import re
import struct
import zipfile
import zlib
from collections import Counter
from volumes import check, read_exact

# A content anchor occurs on average once every 32 KiB for uniform data.
ANCHOR = re.compile(rb'[\x4f\xd7]\x92')
MIN = 16384
MAX = 131072
INDEX_LIMIT = 1500000
RECORD = struct.Struct('<cIIQ')


def pieces(path):
    """Include every local header, file body, data descriptor and directory byte."""
    with path.open('rb') as source:
        native = source.read(6) == b'PX25\r\n'
    if native:
        # Preserve the exact compressed bytes for authenticated envelope replay.
        spans = []
    else:
        with zipfile.ZipFile(path) as archive:
            entries = sorted(archive.infolist(), key=lambda x: x.header_offset)
            spans = [(e.header_offset, e.filename, e.compress_type, e.compress_size) for e in entries]
    end = path.stat().st_size
    bounds = [(0, '', 0, False)]
    with path.open('rb') as f:
        for start, name, method, length in spans:
            f.seek(start)
            local = read_exact(f, 30)
            check(local[:4] == b'PK\x03\x04', 'ZIP 本地头异常')
            a, b = struct.unpack_from('<HH', local, 26)
            data = start + 30 + a + b
            hint = 0
            if method == 0 and name.lower().endswith('.tga'):
                f.seek(data)
                kind = f.read(18)
                if len(kind) == 18 and kind[1] == 0 and kind[2] == 2 and kind[16] in (24, 32):
                    hint = kind[16] // 8
            # ZIP descriptors and the central directory can change independently
            # of the final file. Do not attach them to the last content chunk.
            bounds.extend(((start, name, 0, False), (data, name, hint, True),
                           (data + length, '', 0, False)))
        bounds.append((end, '', 0, False))
        for i, (start, name, hint, body) in enumerate(bounds[:-1]):
            stop = bounds[i+1][0]
            check(start <= stop <= end, 'ZIP 边界异常')
            pos = start
            f.seek(start)
            pending = b''
            while pos < stop:
                if not pending:
                    pending = read_exact(f, min(4*MAX, stop-pos))
                elif len(pending) < MAX and pos+len(pending) < stop:
                    pending += read_exact(f, min(4*MAX, stop-pos-len(pending)))
                match = ANCHOR.search(pending, MIN, MAX)
                size = match.end() if match else min(MAX, len(pending))
                yield pos, pending[:size], (name, body, pos-start), hint
                pending = pending[size:]
                pos += size


def xor(a, b):
    return (int.from_bytes(a, 'little') ^ int.from_bytes(b, 'little')).to_bytes(len(a), 'little')


def split(data, stride):
    return b''.join(data[i::stride] for i in range(stride))


def join(data, stride):
    result = bytearray(len(data))
    pos = 0
    for c in range(stride):
        n = len(result[c::stride])
        result[c::stride] = data[pos:pos+n]
        pos += n
    return bytes(result)


def differences(plane):
    # Widen every byte before subtraction so no borrow crosses a sample.
    lanes = bytearray(b'\0\1' * len(plane))
    lanes[::2] = plane
    prev = bytearray(len(lanes))
    prev[2::2] = plane[:-1]
    diff = int.from_bytes(lanes, 'little') - int.from_bytes(prev, 'little')
    return diff.to_bytes(len(lanes), 'little')[::2]


def encode(data, ref, offset, stride):
    options = [(b'L', data, 0), (b'Z', zlib.compress(data, 4), 0)]
    if ref is not None:
        options.append((b'X', zlib.compress(xor(data, ref), 4), offset))
    if stride and len(data) > 256:
        # Channel planes, then modular first differences within each plane.
        plane = split(data, stride)
        pred = differences(plane)
        options.append((bytes([48+stride]), zlib.compress(pred, 4), 0))
    return min(options, key=lambda opt: len(opt[1]))


def write_stream(base, target, f):
    index, positions, history = {}, {}, {}
    for off, data, ident, _ in pieces(base):
        if len(index) >= INDEX_LIMIT or len(positions) >= INDEX_LIMIT:
            break
        index[hashlib.sha256(data).digest()] = off
        positions[ident] = (off, len(data))
    stats = Counter()
    with base.open('rb') as old:
        for off, data, ident, hint in pieces(target):
            n = len(data)
            key = hashlib.sha256(data).digest()
            if key in index:
                kind, pay, src = b'B', b'', index[key]
            elif key in history:
                kind, pay, src = b'H', b'', history[key]
            else:
                addr, length = positions.get(ident, (0, 0))
                ref = None
                if n == length:
                    old.seek(addr)
                    ref = read_exact(old, n)
                kind, pay, src = encode(data, ref, addr, hint)
                if len(history) < INDEX_LIMIT:
                    history[key] = off
            stats[kind.decode()] += n
            f.write(RECORD.pack(kind, n, len(pay), src))
            f.write(pay)
    return dict(stats)


def read_stream(base, f, out, total):
    base_n = base.stat().st_size
    pos = 0
    with base.open('rb') as old, out.open('x+b') as result:
        while pos < total:
            kind, n, p, off = RECORD.unpack(read_exact(f, RECORD.size))
            check(0 < n <= min(MAX, total-pos) and p <= n, '增量块长度无效')
            check(kind in (b'B', b'H', b'X', b'L', b'Z', b'3', b'4'), '未知增量类型')
            data = read_exact(f, p)
            if kind in (b'B', b'H', b'X'):
                is_base = kind != b'H'
                check(off+n <= (base_n if is_base else pos), '引用超出范围')
                src = old if is_base else result
                src.seek(off)
                ref = read_exact(src, n)
                if not is_base:
                    result.seek(pos)
            if kind in (b'B', b'H'):
                check(not p, '引用含有额外字节')
                data = ref
            elif kind != b'L':
                z = zlib.decompressobj()
                data = z.decompress(data, n+1)
                check(len(data) == n and z.eof and not z.unused_data, '压缩块无效')
                if kind == b'X':
                    data = xor(data, ref)
                elif kind in (b'3', b'4'):
                    from itertools import accumulate
                    data = join(bytes(x & 255 for x in accumulate(data)), int(kind))
            check(len(data) == n, '还原块长度不符')
            result.write(data)
            pos += n
    check(not f.read(1), '增量流尾端多出数据')
