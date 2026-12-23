import hashlib
import io
import lzma
import random
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

import pixels as v
from pixels import px, pp, prediction as pred


class PredictTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.files = self.root/'input'
        self.files.mkdir()

    def compare(self):
        z = self.root/'input.zip'
        pp.build_zip(self.files, z, 0, None)
        stats = None
        for advanced in [False, True]:
            output = self.root/str(advanced)
            decoded = self.root/(str(advanced)+'.zip')
            result = v.encode(z, output, 2, advanced)
            px.expand(output, decoded)
            self.assertEqual(v.sha(z), v.sha(decoded))
            if not advanced:
                baseline = output.stat().st_size
            else:
                stats = result
                self.assertEqual(baseline, result['legacy_bytes'])
                self.assertLessEqual(output.stat().st_size, baseline)
        return stats

    def test_distant_base_and_chain(self):
        self.check_bases(3, 250000)

    def test_one_base_per_group(self):
        self.check_bases(1, 800000)

    def check_bases(self, group_size, expected):
        rng = random.Random(23)
        data = bytearray(rng.randbytes(128 << 10))
        for i in range(8):
            data[128+i] ^= 255
            (self.files/f'image{i}.group{i//group_size}').write_bytes(data)
        s = self.compare()
        self.assertGreater(s['residual_gain'], expected)
        self.assertEqual(s['encoding'], 'predictive')

    def test_png_chain(self):
        self.check_png_chain(bytearray(random.Random(24).randbytes(35000)), 0)

    def test_changed_bit_layout(self):
        self.check_png_chain(bytearray(x % 32 for x in random.Random(24).randbytes(64000)), 100000)

    def check_png_chain(self, scan, expected):
        for i in range(6):
            scan[20+i] ^= 255
            z = zlib.compress(scan, 6)
            f = io.BytesIO()
            f.write(pp._PNG_SIG)
            for offset in range(0, len(z), 2900):
                pp._png_chunk(f, b'IDAT', z[offset:offset+2900])
            pp._png_chunk(f, b'IEND', b'')
            (self.files/f'{i}.png').write_bytes(f.getvalue())
        result = self.compare()
        self.assertGreater(result['deflate_gain'], expected)
        self.assertEqual(result['streams_used'], 6)

    def test_nested_streams(self):
        data = random.Random(41).randbytes(80000)
        raw = b'container' + zlib.compress(data, 9) + b'data' + zlib.compress(data, 3) + b'tail'
        recipe, _, count = pred.streams(raw, False)
        self.assertEqual(count, 2)
        self.assertEqual(px.replay_streams(recipe, len(raw)), raw)
        self.assertIsNone(pred.streams(raw[:10000], False))
        with self.assertRaises(ValueError):
            px.replay_streams(recipe + b'bad', len(raw))
        with self.assertRaises(ValueError):
            px.replay_streams(recipe, len(raw) - 1)

    def test_no_exact_reproduction(self):
        data = bytes(range(256)) * 20
        obj = zlib.compressobj(6)
        blob = obj.compress(data) + obj.flush(zlib.Z_SYNC_FLUSH) + obj.compress(data) + obj.flush()
        self.assertIsNone(pred.predict(blob, 65536, False))
        self.assertIsNone(pred.predict(zlib.compress(data), 128, False))

    def test_future_reference(self):
        n = 16384
        body = bytes(n)
        table = lzma.compress(struct.pack('<II', n, 0))
        recipe = struct.pack('<II', 0, 0) + body
        group = lzma.compress(recipe)
        header = px.HEAD.pack(px.PREDICTIVE_MAGIC, n, hashlib.sha256(body).digest(), 1, len(table))
        p = self.root/'bad'
        p.write_bytes(header + px.GROUP.pack(n, len(group), len(recipe), px.RESIDUAL, 0) + group + table)
        with self.assertRaises(ValueError):
            px.expand(p, self.root/'out')

    def test_incompressible(self):
        (self.files/'demo.bin').write_bytes(random.Random(3).randbytes(100000))
        stats = self.compare()
        self.assertEqual(stats['encoding'], 'basic')
        self.assertEqual(stats['structured_bytes'], stats['legacy_bytes'])


if __name__ == '__main__':
    unittest.main()
