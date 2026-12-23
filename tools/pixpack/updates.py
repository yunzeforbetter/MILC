"""Authenticated, version-bound PixPack patch. Only replay a verified original envelope."""
import gzip
import hmac
import lzma
import zipfile
import tempfile
from pathlib import Path

from chunks import read_stream, write_stream
from volumes import (BUF, DELTA, assemble, check, destination, header, pp, publish,
                     read_exact, read_header, render, sha, validate)

MAX_RAW = 256 << 30


def unpack(src, root, key):
    root.mkdir()
    sealed, raw = root/'sealed', root/'raw'
    meta = assemble(src, sealed)
    with sealed.open('rb') as f:
        auth = read_exact(f, pp.CRYPTO_HEADER.size)
        f.seek(-pp._GCM_TAG_SIZE, 2)
        tag = read_exact(f, pp._GCM_TAG_SIZE)
    pp._decrypt_file(sealed, raw, key, None, None)
    sealed.unlink()
    with raw.open('rb') as f:
        magic = f.read(6)
    method = 'zip'
    if magic == b'PX25\r\n':
        method = 'px25'
    elif magic.startswith(b'\xfd7zXZ\x00'):
        method = 'xz'
        # Our single-filter XZ streams have no optional block sizes.
        with raw.open('rb') as f:
            f.seek(12)
            if f.read(5) == b'\x02\x00\x21\x01\x18':
                method = 'xz16'
    elif magic.startswith(b'\x1f\x8b'):
        method = 'gzip'
    info = dict(envelope=meta, auth=auth.hex(), tag=tag.hex(), method=method, raw=sha(raw))
    archive = root/'original.zip'
    if method in ('zip', 'px25'):
        raw.rename(archive)
    else:
        opener = gzip.open if method == 'gzip' else lzma.open
        with opener(raw, 'rb') as inp, archive.open('xb') as out:
            while data := inp.read(BUF):
                check(out.tell()+len(data) <= MAX_RAW, '解压超过单包 256 GiB 限制')
                out.write(data)
        raw.unlink()
    info.update(zip_size=archive.stat().st_size, zip_sha=sha(archive))
    return info, archive


def recompress(archive, info, tmp):
    method = info['method']
    if method in ('zip', 'px25'):
        return archive
    if method in ('xz', 'xz16'):
        dictionary = (16 if method == 'xz16' else 2) << 20
        codec = lzma.LZMACompressor(filters=[dict(id=lzma.FILTER_LZMA2, preset=4, dict_size=dictionary)])
    elif method == 'gzip':
        import zlib
        codec = zlib.compressobj(level=9, wbits=31)
    else:
        raise ValueError('未知整包压缩参数')
    result = tmp/'exact'
    with archive.open('rb') as inp, result.open('xb') as dst:
        while data := inp.read(pp.IO_BLOCK):
            dst.write(codec.compress(data))
        dst.write(codec.flush())
    return result


def replay_original(info, raw, key, path):
    # For new patches _encrypt_file always generates a fresh salt and nonce.
    # Replay only the original authenticated bytes. Never publish unverified output.
    check(sha(raw) == info['raw'], '不能精确重建原始 ZIP/XZ 流，请使用全量模式')
    head = bytes.fromhex(info['auth'])
    check(len(head) == pp.CRYPTO_HEADER.size, '加密头长度异常')
    fields = pp._parse_crypto_header(head)
    derived = pp._derive_aes_key(key, fields['salt'], fields['iterations'])
    check(hmac.compare_digest(pp._key_verifier(derived), fields['verifier']), '目标密钥不匹配')
    enc = pp.Cipher(pp.algorithms.AES(derived), pp.modes.GCM(fields['nonce'])).encryptor()
    enc.authenticate_additional_data(head)
    with raw.open('rb') as inp, path.open('xb') as dst:
        dst.write(head)
        while data := inp.read(BUF):
            dst.write(enc.update(data))
        dst.write(enc.finalize())
        check(hmac.compare_digest(enc.tag, bytes.fromhex(info['tag'])), '目标原始认证标签不匹配')
        dst.write(enc.tag)
    check(sha(path) == info['envelope']['digest'], '目标密文哈希不匹配')


def recover(base_info, old, patch, tmp, password, verify_only, output=None):
    plain = tmp/'instructions'
    pp._decrypt_file(patch, plain, password, None, None)
    archive = tmp/'recovered.zip'
    with plain.open('rb') as stream:
        info = read_header(stream, DELTA)
        check(base_info['envelope']['digest'] == info['base'] and
              base_info['zip_sha'] == info['base_zip'], '基础版本不匹配')
        validate(info['envelope'])
        check(0 < info['zip_size'] <= MAX_RAW, '目标 ZIP 长度越界')
        read_stream(old, stream, archive, info['zip_size'])
    plain.unlink()
    check(sha(archive) == info['zip_sha'], '目标 ZIP 哈希不匹配')
    print('ZIP 已核验，重建原始加密流和 PNG', flush=True)
    raw = recompress(archive, info, tmp)
    exact = tmp/'recovered.enc'
    replay_original(info, raw, password, exact)
    with exact.open('rb') as f:
        render(info['envelope'], f, output or tmp/'output', verify_only)


def delta(base, target, dst, key, budget=None):
    dst = destination(dst, [base, target])
    with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory(dir=dst.parent) as stage:
        tmp = Path(td)
        print('读取并认证基础版本和目标版本', flush=True)
        old_info, old = unpack(base, tmp/'base', key)
        info, new = unpack(target, tmp/'target', key)
        info.update(base=old_info['envelope']['digest'], base_zip=old_info['zip_sha'])
        check(info['zip_size'] <= MAX_RAW, '目标过大')
        plain, patch = tmp/'recipe', Path(stage)/'patch'
        print('匹配跨版本内容块', flush=True)
        with plain.open('xb') as f:
            f.write(header(DELTA, info))
            stats = write_stream(old, new, f)
        new.unlink()
        pp._encrypt_file(plain, patch, key, None, None)
        plain.unlink()
        size = patch.stat().st_size
        check(budget is None or size <= budget, f'所需 {size} 字节，超过上限，未输出')
        recover(old_info, old, patch, tmp, key, True)
        publish(patch, dst)
    print('已验证加密补丁', size, 'B，复用基础数据', stats.get('B', 0), 'B', flush=True)
    return stats


def apply(base, patch, dst, key):
    dst = destination(dst, [base, patch])
    with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory(dir=dst.parent) as stage:
        tmp = Path(td)
        info, old = unpack(base, tmp/'base', key)
        out = Path(stage)/'output'
        recover(info, old, patch, tmp, key, False, out)
        publish(out, dst)


def empty_base(tmp):
    old = tmp/'empty.zip'
    with zipfile.ZipFile(old, 'w'):
        pass
    return {'envelope': {'digest': 'standalone'}, 'zip_sha': sha(old)}, old


def deep(src, dst, key, verified_base=None):
    from volumes import full, FULL
    dst = destination(dst, [src])
    with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory(dir=dst.parent) as stage:
        tmp = Path(td)
        prev, old = empty_base(tmp)
        info, new = unpack(src, tmp/'target', key)
        info.update(base='standalone', base_zip=prev['zip_sha'])
        plain, patch = tmp/'recipe', Path(stage)/'patch'
        with plain.open('xb') as f:
            f.write(header(DELTA, info))
            stats = write_stream(old, new, f)
        new.unlink()
        compact_size = validate(info['envelope']) + len(header(FULL, info['envelope']))
        print('深度候选字节数', plain.stat().st_size + pp.CRYPTO_OVERHEAD, '全量字节数', compact_size, stats, flush=True)
        if plain.stat().st_size + pp.CRYPTO_OVERHEAD < compact_size:
            pp._encrypt_file(plain, patch, key, None, None)
            plain.unlink()
            try:
                recover(prev, old, patch, tmp, key, True)
            except ValueError:
                print('重建未通过，回退原始密文', flush=True)
            else:
                publish(patch, dst)
                print('深度全量包已核验', dst.stat().st_size, 'B')
                return
        else:
            print('深度候选未减小体积，采用原始密文', flush=True)
    if verified_base is not None:
        check(verified_base == src and src.is_file(), '需要已有的已核验全量包')
        return src
    full(src, dst)


def unseal(src, dst, key):
    dst = destination(dst, [src])
    with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory(dir=dst.parent) as stage:
        tmp = Path(td)
        info, old = empty_base(tmp)
        out = Path(stage)/'output'
        recover(info, old, src, tmp, key, False, out)
        publish(out, dst)
