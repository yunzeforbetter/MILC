"""Regression tests. All data and archives are temporary."""
from contextlib import closing
import gzip
import io
import lzma
from pathlib import Path
import random
import secrets
import struct
import member_delta
import sys
import tempfile
import zipfile
import zlib
from PIL import Image

import containers
import decisions
import delta_trial
import replay_delta
import fusion
from fusion import volumes
import updates


def check_sealed(target, root, gear, exe):
    key = secrets.token_hex(24)
    pp = volumes.pp
    compressed, encrypted, source = root/"test.xz", root/"encrypted", root/"parts"
    filters = [dict(id=lzma.FILTER_LZMA2, preset=4, dict_size=2 << 20)]
    compressed.write_bytes(lzma.compress(target.read_bytes(), filters=filters))
    pp._encrypt_file(compressed, encrypted, key, None, None)
    pp.encode_blob(encrypted, source, max_side=256, parts=3, prefix="test",
                   flags=pp.FLAG_DENSE | pp.FLAG_16BIT | pp.FLAG_ENCRYPTED)
    info, unpacked = updates.unpack(source, root/"opened", key)
    count = len(list(source.iterdir()))
    assert count > 1
    results = []
    replay_delta.verify(unpacked, info, key, gear, exe, 50, root,
                        lambda row: results.append(dict(row)), workers=2)
    stats = results[-1]
    assert stats["verified_zip"] and stats["verified_stream"] and stats["verified_volumes"] == count
    assert stats["sealed"] > stats["compact"] + stats["header"]
    old = root/"baseline.zip"
    with zipfile.ZipFile(old, "x") as base, zipfile.ZipFile(target) as new:
        base.writestr("nested", new.read("nested"))
        base.writestr("other", b"old bytes")
    saved_hash = volumes.sha(old)
    replay_delta.verify(unpacked, info, key, gear, exe, None, root,
                        lambda row: results.append(dict(row)), workers=2, base_zip=old)
    stats = results[-1]
    assert stats["existing_base"] and "percent" not in stats
    assert stats["references"] == 1 and stats["verified_volumes"] == count
    assert volumes.sha(old) == saved_hash

    replay_delta.verify(unpacked, info, key, gear, exe, 100, root,
                        lambda row: results.append(dict(row)), workers=2)
    stats = results[-1]
    assert stats["references"] == 0 and stats["base"] == 22
    with zipfile.ZipFile(target) as archive:
        files = [item for item in archive.infolist() if not item.is_dir()]
        assert stats["omitted"] == len(files)
        assert stats["omitted_bytes"] == sum(item.file_size for item in files)
    assert stats["verified_zip"] and stats["verified_stream"] and stats["verified_volumes"] == count
    replay_delta.verify(unpacked, info, key, gear, exe, 100, root,
                        lambda row: results.append(dict(row)), workers=2, shared=True)
    shared = results[-1]
    assert shared["references"] == 0 and shared["base"] == 22
    assert shared["verified_zip"] and shared["verified_stream"] and shared["verified_volumes"] == count
    assert shared["sealed"] <= stats["sealed"] and "groups" in shared


def check_bad_member_patch(old, target, gear, exe, root):
    with tempfile.TemporaryDirectory(dir=root) as td, closing(decisions.Workers(exe)) as worker:
        folder = Path(td)
        patch = folder/"member.patch"
        member_delta.make(old, target, patch, folder, gear, 2, worker)
        for path in (target, old):
            if path == old:
                with patch.open("r+b") as f:
                    f.truncate(patch.stat().st_size - 1)
            try:
                member_delta.replay(path, patch, folder, worker)
            except (ValueError, EOFError):
                pass
            else:
                raise AssertionError("accepted invalid member patch")


def test(exe, gear):
    for size in (0xffffffff, 1 << 32, 10056275172):
        rows = list(fusion.bounded_layout([("", 0, 0, 0, size)]))
        cursor = 0
        for _, width, channels, pos, n in rows:
            assert pos == cursor and 0 < n <= 0xffffffff
            assert fusion.SPAN.unpack(fusion.SPAN.pack(pos, n, width, channels)) == (pos, n, 0, 0)
            cursor += n
        assert cursor == size
    rng = random.Random(84)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        target = folder/"target.zip"
        payload = bytes(rng.randrange(16) for _ in range(60000)) + bytes(52000)
        with io.BytesIO() as f:
            with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED) as inner:
                inner.writestr("a", payload)
                inner.writestr("b", payload)
            nested = f.getvalue()
        with zipfile.ZipFile(target, "w") as z:
            z.writestr("nested", nested)
            header = struct.pack("<BBB9xHHBB", 0, 0, 2, 128, 64, 32, 8)
            z.writestr("image.tga", header + payload[:32768] + b"extra")
            z.writestr("other", gzip.compress(payload))
            z.writestr("z", zlib.compress(payload))
            z.writestr("truncated", b"PK\x03\x04")
            for i in range(12):
                with Image.frombytes("RGBA", (128, 64), payload[i:i+32768]) as im, io.BytesIO() as f:
                    im.save(f, "PNG", compress_level=i%10)
                    z.writestr(f"im{i}.png", f.getvalue()+b"tail")
        measured = containers.probe(target, exe, 2, 1)
        assert measured["nested"]["checked"] == 4 and measured["nested"]["streams"] >= 3
        assert measured["png"]["checked"] == 12 and measured["png"]["exact"] > 0
        for percent in (0, 10, 100):
            assert delta_trial.measure(target, percent, folder)["verified_zip"]
            stats = member_delta.measure(target, gear, exe, percent, 2)
            assert stats["verified_zip"]
            if percent == 100:
                assert stats["png_candidates"] and stats["images"]["strips"]
        old = folder/"old.zip"
        patch = folder/"patch"
        delta_trial.base_from_target(target, old, 30)
        check_bad_member_patch(old, target, gear, exe, folder)
        check_sealed(target, folder, gear, exe)
        delta_trial.encode(old, target, patch, folder)
        for path in (target, old):
            if path == old:
                with patch.open("r+b") as f:
                    f.truncate(patch.stat().st_size-1)
            try:
                delta_trial.decode(path, patch, folder/"invalid", folder)
            except ValueError:
                pass
            else:
                raise AssertionError("bad patch accepted")
    print("decision, nested stream, delta and rejection tests passed")


if __name__ == "__main__":
    test(Path(sys.argv[1]), Path(sys.argv[2]))
