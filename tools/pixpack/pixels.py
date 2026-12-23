"""Plaintext pixel volumes. Only the outer PNG representation is expendable."""
import hashlib
import lzma
import os
import shutil
import struct
import tempfile
import zipfile
import zlib
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from compression import zstd
from pathlib import Path

from volumes import assemble, check, destination, pp, publish, read_exact, sha
import pixel_archive as px
import prediction

PIECE = 128 << 10
NAMES = ('plain', 'transpose', 'vertical', 'bits', 'left', 'gradient', 'planes', 'residual', 'deflate')


def spans(path):
    """Map the original ZIP bytes without extracting members or normalizing names."""
    rows = []
    def append(start, size, tag, stride=0, channels=0):
        if size:
            rows.append((tag, stride, channels, start, size))
    with zipfile.ZipFile(path) as z, path.open('rb') as src:
        cursor = 0
        for e in sorted(z.infolist(), key=lambda m: m.header_offset):
            src.seek(e.header_offset)
            h = read_exact(src, 30)
            check(h[:4] == b'PK\x03\x04' and cursor <= e.header_offset, 'ZIP 成员重叠或损坏')
            start = e.header_offset + 30 + sum(struct.unpack_from('<HH', h, 26))
            size = e.compress_size
            end = start + size
            ext = Path(e.filename).suffix.lower()
            if ext == '.tga' and e.compress_type == 0 and size >= 18:
                src.seek(start)
                header = read_exact(src, 18)
                w, height = struct.unpack_from('<HH', header, 12)
                c = header[16] // 8
                skip = 18 + header[0]
                n = w * height * c
                if (header[1:3] == b'\x00\x02' and header[16] in (24, 32)
                        and n and n + skip <= size):
                    append(cursor, start + skip - cursor, '')
                    append(start + skip, n, 'tga', w * c, c)
                    cursor = start + skip + n
                    continue
            append(cursor, start - cursor, '')
            append(start, size, ext or '*', size if size <= PIECE else 0)
            cursor = end
        check(cursor <= path.stat().st_size, 'ZIP 成员超出文件边界')
        append(cursor, path.stat().st_size - cursor, '')
    return rows


def groups(path, index, stats, advanced):
    # Keep a common dictionary of unique pieces. Each logical span points directly
    # to its first occurrence; reconstructing references never requires recursion.
    blocks = []
    for tag, stride, channels, start, size in spans(path):
        step = max(1, PIECE // stride) * stride if channels else PIECE
        for offset in range(0, size, step):
            length = min(step, size - offset)
            check(len(blocks) < px.MAX_SPANS, '分块数超过 上限')
            blocks.append((tag, channels, stride, start + offset, length, len(blocks)))
    index.extend(bytes(8 * len(blocks)))
    seen = {}
    anchors, matches = {}, []
    buf = bytearray()
    group = None
    common = 0
    sequence = 0
    sizes = Counter((tag, s) for tag, c, s, _, _, _ in blocks if s and not c)
    with path.open('rb') as f:
        for tag, channels, stride, offset, n, idx in sorted(blocks):
            if offset != f.tell():
                f.seek(offset)
            data = read_exact(f, n)
            digest = hashlib.sha256(data).digest() if n >= 256 else None
            if digest in seen:
                serial = seen[digest]
                stats['shared_bytes'] += n
            else:
                serial = sequence
                sequence += 1
                if digest:
                    seen[digest] = serial
                same_rows = stride and stride * sizes[tag, stride] >= PIECE
                kind = (tag, channels, stride if channels or same_rows else 0)
                if buf and (group != kind or len(buf) + n > px.BLOCK):
                    yield bytes(buf), common, group[1], group[0], matches
                    buf.clear()
                    matches = []
                if not buf:
                    common = stride
                elif stride != common:
                    common = 0
                group = kind
                if advanced:
                    ref = prediction.similarity(data, offset, serial, anchors)
                    if ref is not None:
                        matches.append((len(buf), n, *ref))
                buf.extend(data)
            struct.pack_into('<II', index, 8 * idx, n, serial)
    if buf:
        yield bytes(buf), common, group[1], group[0], matches


def encode_group(item):
    raw, width, channels = item
    n = len(raw)
    candidates = [(px.PLAIN, 0)]
    if n >= 512:
        candidates.append((px.BITS, 0))
        if channels:
            candidates.extend((mode, width) for mode in (px.PLANES, px.LEFT, px.GRADIENT, px.VERTICAL))
        else:
            candidates.extend([(px.TRANSPOSE, 4), (px.TRANSPOSE, 2)])
            if width and 2 * width <= n:
                candidates.extend([(px.TRANSPOSE, width), (px.VERTICAL, width)])
    # Rank on row-aligned windows at three positions. Pay for a second full
    # XZ encode only when the sample favours a reversible predictor.
    step = width or 8
    sample_len = max(2, (48 << 10) // step) * step
    if n > sample_len * 3:
        sample = b''.join(raw[i:i+sample_len] for i in
                          (0, (n//2)//step*step, (n-sample_len)//step*step))
    else:
        sample = raw
    def trial(pair):
        mode, stride = pair
        return len(zstd.compress(px.transform(sample, mode, stride, channels), level=2))
    scores = [(trial(p), p) for p in candidates]
    score, choice = min(scores)
    best = raw
    chosen = (px.PLAIN, 0)
    if score < len(sample) * .996 or n < 65536:
        for mode, stride in dict.fromkeys([candidates[0], choice]):
            candidate = px.transform(raw, mode, stride, channels)
            compressed = lzma.compress(candidate, filters=[{
                'id': lzma.FILTER_LZMA2, 'preset': 5,
                'dict_size': min(px.BLOCK, max(1 << 16, 1 << (n - 1).bit_length()))
            }])
            if len(compressed) < len(best):
                best, chosen = compressed, (mode, stride)
    mode, stride = chosen
    return px.GROUP.pack(n, len(best), stride, mode, channels) + best, n, mode


def choose_group(item, path, advanced):
    legacy = encode_group(item[:3])
    if advanced:
        return prediction.compete(item, legacy, path)
    return (*legacy, Counter(legacy_group_bytes=len(legacy[0])))


def encode(path, target, workers=None, advanced=True):
    total = path.stat().st_size
    check(0 < total <= px.LIMIT, '原始 ZIP 超过 256 GiB')
    digest = bytes.fromhex(sha(path))
    memory = pp._available_memory() or 1 << 30
    workers = max(1, min(workers or 8, os.cpu_count() or 1, memory // (320 << 20)))
    index = bytearray()
    stats = Counter()
    futures = deque()
    done = 0
    def flush():
        nonlocal done
        data, size, mode, metrics = futures.popleft().result()
        stats.update(metrics)
        out.write(data)
        stats[NAMES[mode]] += size
        stats['blocks'] += 1
        if (done + size) // (512 << 20) != done // (512 << 20):
            print('已编码唯一数据', (done + size) >> 20, 'MiB，当前载荷', out.tell() >> 20, 'MiB', flush=True)
        done += size
    with target.open('xb') as out, ThreadPoolExecutor(workers) as pool:
        out.write(bytes(px.HEAD.size))
        for item in groups(path, index, stats, advanced):
            futures.append(pool.submit(choose_group, item, path, advanced))
            if len(futures) >= workers + 1:
                flush()
        while futures:
            flush()
        check(done + stats['shared_bytes'] == total, 'ZIP 分块长度不一致')
        table = lzma.compress(index, preset=4)
        out.write(table)
        out.seek(0)
        magic = px.PREDICTIVE_MAGIC if stats['deflate'] or stats['residual'] else px.MAGIC
        out.write(px.HEAD.pack(magic, total, digest, len(index)//8, len(table)))
    stats['legacy_bytes'] = stats.pop('legacy_group_bytes') + px.HEAD.size + len(table)
    stats['encoding'] = 'predictive' if magic == px.PREDICTIVE_MAGIC else 'basic'
    check(target.stat().st_size <= stats['legacy_bytes'], '候选选择异常')
    stats.update(workers=workers, index_bytes=len(table), zip_bytes=total,
                 structured_bytes=target.stat().st_size)
    return dict(stats)


def from_encrypted(src, tmp, key):
    sealed, archive = tmp/'sealed', tmp/'authenticated'
    info = assemble(src, sealed)
    pp._decrypt_file(sealed, archive, key, None, None)
    sealed.unlink()
    with archive.open('rb') as f:
        magic = f.read(6)
    if magic == b'\xfd7zXZ\x00':
        zip_path = tmp/'original.zip'
        with lzma.open(archive, 'rb') as f, zip_path.open('xb') as out:
            while part := f.read(1 << 20):
                check(out.tell() + len(part) <= px.LIMIT, '原始 ZIP 超过 256 GiB')
                out.write(part)
        baseline = archive
    else:
        zip_path = pp._expand_archive(archive, None, None, authenticated=True)
        baseline = None
    return zip_path, baseline, info['flags'] & pp.FLAG_SINGLE_FILE


def optimize_frame(path):
    """Transcode only our own generated filter-0 RGB files, in bounded buffers."""
    candidate = path.with_suffix('.trial')
    with path.open('rb') as src, candidate.open('xb') as dst:
        check(src.read(8) == pp._PNG_SIG, 'PNG 文件头无效')
        dst.write(pp._PNG_SIG)
        decoder = zlib.decompressobj()
        encoder = zlib.compressobj(6)
        for tag, data in pp._png_parts(src, None):
            if tag == b'IHDR':
                pp._png_chunk(dst, tag, data)
            elif tag == b'IDAT':
                chunk = encoder.compress(decoder.decompress(data))
                if chunk:
                    pp._png_chunk(dst, tag, chunk)
            elif tag == b'IEND':
                check(decoder.eof and not decoder.unused_data, 'PNG 数据不完整')
                pp._png_chunk(dst, b'IDAT', encoder.flush())
                pp._png_chunk(dst, b'IEND', b'')
    if candidate.stat().st_size < path.stat().st_size:
        candidate.replace(path)
    else:
        candidate.unlink()


def write_verified(zip_path, tmp, output, flags=0, baseline=None, compare_xz=False,
                   workers=None, optimize_png=False, advanced=True):
    structured = tmp/'structured.px'
    stats = encode(zip_path, structured, workers, advanced)
    options = {stats['encoding']: structured, 'ZIP': zip_path}
    if compare_xz and baseline is None:
        baseline = tmp/'baseline.xz'
        filters = [{'id': lzma.FILTER_LZMA2, 'preset': 4, 'dict_size': 2 << 20}]
        with zip_path.open('rb') as f, lzma.open(baseline, 'xb', filters=filters) as out:
            shutil.copyfileobj(f, out, 1 << 20)
    if baseline:
        options['XZ'] = baseline
        stats['xz_bytes'] = baseline.stat().st_size
    selected = min(options, key=lambda name: options[name].stat().st_size)
    stats['selected'] = selected
    print('选择', {'basic': '基础编码', 'predictive': '预测编码'}.get(selected, selected), options[selected].stat().st_size, 'B，正在生成无加密 PNG', flush=True)
    paths = pp.encode_blob(options[selected], output, max_side=4096, parts=None,
                           prefix='pixels', flags=flags, compact_idat=True, log=lambda _: None)
    if optimize_png:
        print('逐张比较 PNG 重编码体积', flush=True)
        with ThreadPoolExecutor(min(stats['workers'], 4)) as pool:
            list(pool.map(optimize_frame, paths))
    stats['png_bytes'] = sum(q.stat().st_size for q in paths)
    stats['images'] = len(paths)
    verify = tmp/'verification'
    verify.mkdir()
    restored = pp._load_zip(pp._collect_parts(paths), verify, '')
    check(sha(restored) == sha(zip_path), '从 PNG 重新读取后 ZIP 哈希不匹配')
    restored.unlink()
    print('整包 SHA-256 通过', stats['images'], '张 PNG 共', stats['png_bytes'], 'B', flush=True)
    return stats


def input_manifest(src):
    """Check for skipped entries and changes while PixPack constructs the ZIP."""
    entries = {}
    pending = [src]
    while pending:
        path = pending.pop()
        check(not path.is_symlink() and not path.is_junction(), '请移除符号链接或目录联接后再打包')
        name = path.name if path == src else path.relative_to(src).as_posix()
        check(name == name.strip(), '路径首尾空白无法由 PixPack 精确还原')
        if path.is_dir():
            children = list(path.iterdir())
            if not children and path != src:
                entries[name + '/'] = (0, 0)
            pending.extend(children)
        else:
            check(path.is_file(), '输入包含无法打包的特殊文件')
            st = path.stat()
            entries[name] = (st.st_size, st.st_mtime_ns)
    return entries


def pack(src, dst, key=None, compare_xz=False, workers=None, optimize_png=False, advanced=True):
    check(src.is_dir() or src.is_file(), '找不到输入文件或目录')
    dst = destination(dst, [src])
    print('注意，输出的 PNG 不加密，任何人都能提取其中的文件。', flush=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as td:
        tmp = Path(td)
        if key is not None:
            z, baseline, flags = from_encrypted(src, tmp, key)
            del key
        else:
            z, baseline = tmp/'original.zip', None
            flags = pp.FLAG_SINGLE_FILE if src.is_file() else 0
            before = input_manifest(src)
            pp.build_zip(src, z, 0, None)
            check(before == input_manifest(src), '打包期间文件发生变化，请重试')
            with zipfile.ZipFile(z) as archive:
                check(len(before) == len(archive.infolist()) and
                      all(before.get(item.filename, (-1,))[0] == item.file_size for item in archive.infolist()),
                      '文件清单或大小不一致，已取消输出')
            del before
        out = tmp/'images'
        stats = write_verified(z, tmp, out, flags, baseline, compare_xz, workers, optimize_png, advanced)
        publish(out, dst)
    return stats


def restore(src, dst):
    dst = destination(dst, [src])
    with tempfile.TemporaryDirectory(dir=dst.parent) as td:
        folder = Path(td)/'files'
        images, files = pp.unpack_directory(src, folder)
        publish(folder, dst)
    print('已从', images, '张图片还原', files, '个文件')
