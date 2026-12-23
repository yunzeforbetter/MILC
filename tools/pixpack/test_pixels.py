import gzip
import lzma
import os
from pathlib import Path
import struct
import tempfile
import unittest
from PIL import Image

import pixels as v
from pixels import pp, px


class PixelTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root/'src'
        self.src.mkdir()
        self.images = self.root/'png'
        self.out = self.root/'out'

    def test_transforms(self):
        for channels in (3, 4):
            for mode in range(7):
                for n in (31, 65537, 131079):
                    data = os.urandom(n)
                    stride = 7 * channels
                    t = px.transform(data, mode, stride, channels)
                    self.assertEqual(px.transform(t, mode, stride, channels, True), data)

    def test_shared_png_rewrite(self):
        data = os.urandom(450000)
        for name in ['甲.bin', 'other.dat', 'third.bin']:
            (self.src/name).write_bytes(data)
        (self.src/'empty').mkdir()
        (self.src/'zero').touch()
        stats = v.pack(self.src, self.images)
        self.assertEqual(stats['selected'], 'basic')
        self.assertGreaterEqual(stats['shared_bytes'], 2 * len(data))
        for f in self.images.glob('*.png'):
            with Image.open(f) as im:
                rgb = im.convert('RGB')
            rgb.save(f, compress_level=6)
        v.restore(self.images, self.out)
        self.assertTrue((self.out/'empty').is_dir())
        self.assertEqual(pp._snapshot(self.out), pp._snapshot(self.src))

    def test_tga_multiblock(self):
        w, h, c = 1024, 2200, 4
        header = struct.pack('<BBB9xHHBB', 3, 0, 2, w, h, 32, 8)
        data = (header + b'ID!' + bytes((x*y % 256 for x in range(4096) for y in range(4))) * 550 + b'footer')
        self.assertEqual(len(data), 21+w*h*c+6)
        target = self.src/'x.tga'
        target.write_bytes(data)
        v.pack(target, self.images)
        v.restore(self.images, self.out)
        self.assertEqual((self.out/target.name).read_bytes(), data)

    def test_xz_gzip_zip(self):
        (self.src/'x').write_bytes(os.urandom(55000))
        z = self.root/'z'
        pp.build_zip(self.src, z, 0, None)
        for i, codec in enumerate((lzma.compress, gzip.compress, bytes)):
            payload = self.root/f'p{i}'
            payload.write_bytes(codec(z.read_bytes()))
            paths = pp.encode_blob(payload, self.images/str(i), max_side=4096,
                                   parts=3, prefix='x', log=lambda _: None)
            pp.unpack_directory(list(reversed(paths)), self.out/str(i))
            self.assertEqual(pp._snapshot(self.src), pp._snapshot(self.out/str(i)))
            with self.assertRaises(pp.PixpackError):
                pp.unpack_directory(paths[:-1], self.root/'missing')

    def test_damage_and_existing(self):
        (self.src/'x').write_bytes(os.urandom(70000))
        v.pack(self.src, self.images, compare_xz=True)
        f = next(self.images.iterdir())
        d = bytearray(f.read_bytes())
        d[len(d)//2] ^= 1
        f.write_bytes(d)
        with self.assertRaises(pp.PixpackError):
            v.restore(self.images, self.out)
        self.assertFalse(self.out.exists())
        with self.assertRaises(ValueError):
            v.pack(self.src, self.images)
        with self.assertRaises(ValueError):
            v.pack(self.src, self.src/'nested')

    def test_png_trial(self):
        blob = self.root/'payload'
        blob.write_bytes(bytes(range(32)) * 32000)
        paths = pp.encode_blob(blob, self.images, max_side=1024, prefix='test', parts=None,
                               compact_idat=True, log=lambda _: None)
        before = paths[0].stat().st_size
        v.optimize_frame(paths[0])
        self.assertLess(paths[0].stat().st_size, before)
        pp._assemble_zip(pp._collect_parts(paths), self.out)
        self.assertEqual(blob.read_bytes(), self.out.read_bytes())

    def test_last_file_excludes_central_directory(self):
        import chunks
        z = self.root/'original.zip'
        data = bytes(range(256)) * 900
        (self.src/'last').write_bytes(data)
        pp.build_zip(self.src, z, 0, None)
        pieces = list(chunks.pieces(z))
        self.assertEqual(b''.join(b for _, b, (_, body, _), _ in pieces if body), data)
        self.assertEqual(b''.join(b for _, b, _, _ in pieces), z.read_bytes())

    def test_incomplete_source_is_rejected(self):
        from unittest.mock import patch
        (self.src/'important.bin').write_bytes(b'must survive')
        with patch.object(pp, '_iter_tree', return_value=[]):
            with self.assertRaises((ValueError, pp.PixpackError)):
                v.pack(self.src, self.images)
        self.assertFalse(self.images.exists())

    def test_invalid_index(self):
        (self.src/'x').write_bytes(bytes(40000))
        z = self.root/'z'
        pp.build_zip(self.src, z, 0, None)
        archive = self.root/'test.px'
        v.encode(z, archive)
        raw = archive.read_bytes()
        for i, d in enumerate((raw[:-1], raw + b'x', raw[:14] + bytes(32) + raw[46:])):
            bad = self.root/f'bad{i}'
            bad.write_bytes(d)
            with self.assertRaises((ValueError, lzma.LZMAError, EOFError)):
                px.expand(bad, self.root/f'out{i}')

    def test_from_encrypted(self):
        (self.src/'x').write_bytes(bytes(range(256))*4096)
        encrypted = self.root/'cipher'
        pp.pack_directory(self.src, encrypted, key='unit-test-only', level=10, log=lambda _: None)
        with self.assertRaises(pp.PixpackError):
            v.pack(encrypted, self.images, key='wrong')
        self.assertFalse(self.images.exists())
        v.pack(encrypted, self.images, key='unit-test-only')
        v.restore(self.images, self.out)
        self.assertEqual(pp._snapshot(self.src), pp._snapshot(self.out))


if __name__ == '__main__':
    unittest.main()
