"""End-to-end test with a throwaway key. Uses only generated input."""
import lzma
from pathlib import Path
import random
import secrets
import struct
import sys
import tempfile
import zipfile

import hybrid
from fusion import volumes
from cryptography.exceptions import InvalidTag


def manifest(folder):
    return {p.name: volumes.sha(p) for p in folder.iterdir()}


def test(gear):
    pp = volumes.pp
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        zip_path = root / 'source.zip'
        source = root / 'parts'
        rng = random.Random(34)
        header = struct.pack('<BBB9xHHBB', 0, 0, 2, 256, 256, 32, 8)
        base = bytearray(rng.randbytes(256 * 256 * 4))
        with zipfile.ZipFile(zip_path, 'w') as z:
            for i in range(3):
                base[3::4] = bytes([i]) * (256 * 256)
                z.writestr(f'img{i}.tga', header + base)
            z.writestr('file.bin', rng.randbytes(130017))
        xz = root / 'source.xz'
        filters = [dict(id=lzma.FILTER_LZMA2, preset=4, dict_size=2 << 20)]
        xz.write_bytes(lzma.compress(zip_path.read_bytes(), filters=filters))
        key = secrets.token_hex(24)
        sealed = root / 'source.enc'
        pp._encrypt_file(xz, sealed, key, None, None)
        pp.encode_blob(sealed, source, max_side=256, parts=3, prefix='test',
                       flags=pp.FLAG_DENSE | pp.FLAG_16BIT | pp.FLAG_ENCRYPTED)
        original = manifest(source)
        if len(original) < 2:
            raise AssertionError("multi-volume test needs at least two parts")
        result = root / 'example.milclab'
        reports = []
        hybrid.run(source, key, lambda s: reports.append(dict(s)), gear, 2, result)
        if not reports[-1]['verified_volumes'] == len(original):
            raise AssertionError("incomplete verification")
        for path in [zip_path, xz, sealed, *source.iterdir()]:
            path.unlink()
        source.rmdir()
        out = root / 'restored'
        hybrid.run(result, key, lambda s: None, output=out, restore=True)
        if manifest(out) != original:
            raise AssertionError("restored PNG mismatch")
        try:
            hybrid.run(result, key, lambda s: None, output=out, restore=True)
        except ValueError:
            pass
        else:
            raise AssertionError("overwrote output")
        with result.open("r+b") as f:
            f.seek(-1, 2)
            b = f.read(1)
            f.seek(-1, 1)
            f.write(bytes([b[0] ^ 1]))
        rejected = root / 'bad'
        try:
            hybrid.run(result, key, lambda s: None, output=rejected, restore=True)
        except pp.PixpackError as error:
            if not isinstance(error.__cause__, InvalidTag):
                raise
        else:
            raise AssertionError("accepted damaged archive")
        if rejected.exists():
            raise AssertionError("published bad data")
        print("verified", len(original), "PNG files independently, tampering rejected")


if __name__ == '__main__':
    test(Path(sys.argv[1]))
