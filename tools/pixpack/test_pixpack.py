import io
import os
import secrets
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import chunks
import milc_pixpack
import updates
import volumes as v
from volumes import pp


def files(folder):
    return {p.name:v.sha(p) for p in folder.iterdir()}


def pack(src, dst, key, **kw):
    pp.pack_directory(src, dst, key=key, max_side=1024, log=lambda _:None, **kw)


class RoundTrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.area = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.area.cleanup)
        p = cls.p = Path(cls.area.name)
        cls.key = secrets.token_urlsafe(24)
        src = cls.src = p/'src'
        src.mkdir()
        (src/'old.bin').write_bytes(os.urandom(80000))
        (src/'delete').touch()
        (src/'keep').write_bytes(os.urandom(220000))
        data = os.urandom(24000) + b'\x4f\x92' + os.urandom(155998)
        (src/'shift').write_bytes(data)
        pack(src, p/'old', cls.key, level=10, gradient=True, parts=2)
        v.full(p/'old',p/'base')
        (src/'shift').write_bytes(b'offset'+data)
        (src/'delete').unlink()
        (src/'old.bin').rename(src/'名字.bin')
        (src/'empty').touch()
        (src/'new').write_bytes(os.urandom(35000))
        pack(src,p/'new',cls.key,level=10,gradient=True,parts=3)
        cls.stats=updates.delta(p/'base',p/'new',p/'delta',cls.key)

    def test_deep_payload_replay(self):
        import lzma
        p = self.p
        for name, data, method in [
            ('native', b'PX25\r\n' + os.urandom(180000), 'px25'),
            ('wide_dictionary', lzma.compress(b'AB' * 10000, filters=[
                dict(id=lzma.FILTER_LZMA2, preset=4, dict_size=16 << 20)]), 'xz16'),
        ]:
            plain = p / (name + '.plain')
            plain.write_bytes(data)
            sealed = p / (name + '.sealed')
            pp._encrypt_file(plain, sealed, self.key, None, None)
            pp.encode_blob(sealed, p/name, max_side=1024, parts=None, prefix=name,
                           flags=pp.FLAG_ENCRYPTED)
            root = p / (name + '.tmp')
            info, archive = updates.unpack(p/name, root, self.key)
            self.assertEqual(info['method'], method)
            if method == 'px25':
                self.assertEqual(b''.join(d for _,d,_,_ in chunks.pieces(archive)), data)
            self.assertEqual(updates.recompress(archive, info, root).read_bytes(), data)

    def test_patch(self):
        self.assertGreater(self.stats.get('B',0),250000)
        self.assertLess((self.p/'delta').stat().st_size,150000)
        updates.apply(self.p/'old',self.p/'delta',self.p/'target',self.key)
        self.assertEqual(files(self.p/'target'),files(self.p/'new'))

    def test_wrong_base_or_key(self):
        for base, key in [('new', self.key), ('base', 'wrong')]:
            with self.assertRaises((ValueError,pp.PixpackError)):
                updates.apply(self.p/base,self.p/'delta',self.p/'unexpected',key)
            self.assertFalse((self.p/'unexpected').exists())

    def test_tampering(self):
        for part in ('delta','base'):
            corrupted = self.p/'broken'
            data = bytearray((self.p/part).read_bytes())
            data[-6] ^= 4
            corrupted.write_bytes(data)
            with self.assertRaises((ValueError,pp.PixpackError)):
                if part=='delta':
                    updates.apply(self.p/'base',corrupted,self.p/'bad',self.key)
                else:
                    v.restore(corrupted,self.p/'bad')
            self.assertFalse((self.p/'bad').exists())

    def test_budget(self):
        p=self.p
        with self.assertRaisesRegex(ValueError,'超过上限'):
            updates.delta(p/'old',p/'new',p/'big',self.key,128)
        self.assertFalse((p/'big').exists())

    def test_refuse_overwrite(self):
        p=self.p
        with self.assertRaises(ValueError):
            v.restore(p/'base',p/'src')
        with self.assertRaises(ValueError):
            v.full(p/'new',p/'new'/'inside')
        with self.assertRaises(ValueError):
            v.full(p/'new',p/'delta')

    def test_layouts(self):
        for i, opt in enumerate([{},dict(dense=8),dict(dense=16),dict(gradient=True)]):
            p=self.p/str(i)
            pack(self.src,p/'png',self.key,level=0,**opt)
            v.full(p/'png',p/'archive')
            v.restore(p/'archive',p/'out')
            self.assertEqual(files(p/'png'),files(p/'out'))

    def test_deep(self):
        p=self.p/'deep'
        src=p/'files'
        src.mkdir(parents=True)
        (src/'a').write_bytes(b'milc'*50000)
        (src/'b').write_bytes(b'milc'*50000)
        pack(src,p/'png',self.key,level=0,dense=8)
        with patch.object(milc_pixpack,'prompt',return_value=self.key):
            milc_pixpack.main(['full',str(p/'png'),str(p/'pack'),'--deep'])
            self.assertLess((p/'pack').stat().st_size,10000)
            milc_pixpack.main(['restore',str(p/'pack'),str(p/'out')])
        self.assertEqual(files(p/'png'),files(p/'out'))

    def test_fallback(self):
        p=self.p
        updates.deep(p/'old',p/'optional',self.key)
        self.assertEqual(v.sha(p/'optional'),v.sha(p/'base'))

    def test_dangerous_name(self):
        p=self.p
        with (p/'base').open('rb') as f:
            info=v.read_header(f,v.FULL)
        for name in ('../x.png','D:out.png','NUL.png','..\\x.png','bad:more.png'):
            info['parts'][0]['name']=name
            with self.assertRaises(ValueError):
                v.validate(info)

    def test_tga_and_xor(self):
        for stride in (3,4):
            plane = bytes((i//stride*(i%stride+1))%256 for i in range(60001))
            label, compressed, _ = chunks.encode(plane,None,0,stride)
            self.assertEqual(label,str(stride).encode())
            stream = io.BytesIO(chunks.RECORD.pack(label,len(plane),len(compressed),0)+compressed)
            out=self.p/f'plane{stride}'
            chunks.read_stream(self.p/'base',stream,out,len(plane))
            self.assertEqual(out.read_bytes(),plane)
        raw=os.urandom(65536)
        self.assertEqual(chunks.encode(raw,raw[:-1]+b'a',0,0)[0],b'X')

    def test_bad_reference(self):
        fake=io.BytesIO(chunks.RECORD.pack(b'H',10,0,0))
        with self.assertRaises(ValueError):
            chunks.read_stream(self.p/'base',fake,self.p/'incomplete',10)


if __name__=='__main__':
    unittest.main(verbosity=2)
