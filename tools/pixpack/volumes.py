"""Lossless PixPack envelope for MILC. Each encoder decision is checked by replay."""
import hashlib
import json
import ntpath
import os
import shutil
import struct
import sys
import tempfile
from pathlib import Path, PureWindowsPath

if not getattr(sys, 'frozen', False):
    source = os.environ.get('PIXPACK_SRC')
    if not source or not (Path(source) / 'pixpack.py').is_file():
        raise SystemExit('Set PIXPACK_SRC to the trusted directory containing pixpack.py')
    sys.path.insert(0, str(Path(source).resolve()))
import pixpack as pp

FULL = b'MILC22F\n'
DELTA = b'MILC22D\n'
HEAD = struct.Struct('<8sI32s')
LIMIT = 32 << 20
BUF = 1 << 20


def check(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_exact(f, n):
    b = f.read(n)
    check(len(b) == n, '归档截断')
    return b


def header(magic, info):
    data = json.dumps(info, ensure_ascii=False, separators=(',', ':'), sort_keys=True).encode()
    check(0 < len(data) <= LIMIT, '索引长度越界')
    return HEAD.pack(magic, len(data), hashlib.sha256(data).digest()) + data


def read_header(f, magic):
    tag, n, digest = HEAD.unpack(read_exact(f, HEAD.size))
    check(tag == magic and 0 < n <= LIMIT, '归档版本或索引长度不正确')
    data = read_exact(f, n)
    check(hashlib.sha256(data).digest() == digest, '索引校验失败')
    return json.loads(data.decode('utf8'))


def destination(path, sources):
    path = path.absolute()
    check(not os.path.lexists(path), '请指定全新的输出路径，已有文件和目录均不会覆盖')
    for src in sources:
        if src.is_dir():
            check(not path.resolve().is_relative_to(src.resolve()), '输出须在输入目录外')
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def publish(tmp, dst):
    check(not os.path.lexists(dst), '目标路径已存在')
    if os.name == 'nt' or tmp.is_dir():
        tmp.rename(dst)
    else:
        os.link(tmp, dst)


def validate(info):
    flags = info['flags']
    check(type(flags) is int and flags & pp.FLAG_ENCRYPTED and
          flags & ~pp.FLAG_SINGLE_FILE in (2, 34, 98, 130), '只支持加密的渐变、RGB 兼容、RGBA 8/16 位分卷')
    check(len(bytes.fromhex(info['digest'])) == 32 and 0 < len(info['parts']) <= 65535,
          '分卷索引无效')
    seen = set()
    total = 0
    for part in info['parts']:
        name = part['name']
        check(isinstance(name, str) and name.lower().endswith('.png') and
              PureWindowsPath(name).name == name and not any(c in name for c in '/\\:<>"|?*\0')
              and not ntpath.isreserved(name) and name.casefold() not in seen,
              '分卷名非法或重名')
        seen.add(name.casefold())
        n, w, h = part['n'], part['w'], part['h']
        check(all(type(v) is int and v > 0 for v in (n, w, h)) and
              max(w, h) <= 32768 and n <= 0xffffffff, '分卷参数越界')
        dense = 16 if flags & pp.FLAG_16BIT else 8 if flags & pp.FLAG_DENSE else 0
        stride = pp._dense_row_size(w, dense // 2) if dense else w * (4 if flags & pp.FLAG_GRADIENT else 3)
        check(n + pp.HEADER_SIZE <= stride*h <= n + pp.HEADER_SIZE + 2*stride,
              '分卷尺寸与有效数据不匹配')
        check(len(bytes.fromhex(part['sha'])) == 32, '分卷摘要无效')
        total += n
    return total


def inspect(src):
    frames = pp._collect_parts([src])
    check(len(frames) == len(list(src.iterdir())) and not any(p.is_symlink() for p in src.iterdir()),
          '输入目录须仅包含一套 PixPack PNG，不可混入额外文件、链接或子目录')
    parts = []
    for frame in frames:
        path = frame['path']
        with path.open('rb') as f:
            w, h = struct.unpack('>II', read_exact(f, 24)[16:])
        parts.append(dict(name=path.name, n=frame['chunk_size'], w=w, h=h,
                          crc=frame['crc'], sha=sha(path)))
    info = dict(flags=frames[0]['flags'], digest=frames[0]['sha256'].hex(), parts=parts)
    check(validate(info) == frames[0]['total'], '分卷合计长度不匹配')
    return info, frames


def assemble(src, blob):
    if src.is_dir():
        info, frames = inspect(src)
        pp._assemble_zip(frames, blob)
    else:
        with src.open('rb') as f:
            info = read_header(f, FULL)
            check(src.stat().st_size - f.tell() == validate(info), '归档长度不符')
            with blob.open('xb') as out:
                shutil.copyfileobj(f, out, BUF)
        check(sha(blob) == info['digest'], '整包密文校验失败')
    with blob.open('rb') as f:
        pp._parse_crypto_header(read_exact(f, pp.CRYPTO_HEADER.size))
    return info


def render(info, obj, dest, verify_only=False):
    total = validate(info)
    flags = info['flags']
    digest = bytes.fromhex(info['digest'])
    dense = 16 if flags & pp.FLAG_16BIT else 8 if flags & pp.FLAG_DENSE else 0
    count = len(info['parts'])
    dest.mkdir()
    offset = 0
    for i, part in enumerate(info['parts']):
        n = part['n']
        head = pp._pack_header(i, count, offset, total, n, part['crc'], digest, flags)
        out = dest / part['name']
        pp._write_rgb_png(out, part['w'], part['h'], pp._header_then_file(head, obj, n, None),
                          payload_size=n + len(head), dense=dense, gradient=bool(flags & pp.FLAG_GRADIENT))
        check(sha(out) == part['sha'], f'第 {i+1} 卷未能逐字节复现，请保留原件并使用匹配的编码版本')
        if verify_only:
            out.unlink()
        offset += n
        if count <= 4 or i % 5 == 4 or i == count - 1:
            print(f'PNG SHA-256  {i+1}/{count}', flush=True)
    check(not obj.read(1), '归档尾端多出数据')


def replay(path, dest, verify_only=False):
    with path.open('rb') as f:
        info = read_header(f, FULL)
        pos = f.tell()
        check(path.stat().st_size - pos == validate(info), '归档长度不符')
        digest = hashlib.sha256()
        while chunk := f.read(BUF):
            digest.update(chunk)
        check(digest.hexdigest() == info['digest'], '整包密文校验失败')
        f.seek(pos)
        render(info, f, dest, verify_only)


def full(src, dst):
    dst = destination(dst, [src])
    with tempfile.TemporaryDirectory(dir=dst.parent) as td:
        root = Path(td)
        archive = root/'full'
        info, frames = inspect(src)
        print('正在校验分卷并合并密文', flush=True)
        h = hashlib.sha256()
        with archive.open('xb') as f:
            f.write(header(FULL, info))
            for item in frames:
                check(pp._copy_chunk(item, f, h, None) == item['crc'], '分卷 CRC 错误')
        check(h.hexdigest() == info['digest'], '整包 SHA-256 错误')
        replay(archive, root/'verify', True)
        publish(archive, dst)
    print('全量包已验证', dst.stat().st_size, 'B', flush=True)


def restore(src, dst):
    dst = destination(dst, [src])
    with tempfile.TemporaryDirectory(dir=dst.parent) as td:
        out = Path(td)/'restored'
        replay(src, out)
        publish(out, dst)
