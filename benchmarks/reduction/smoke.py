"""Run with the path to the local Gear helper as the first argument."""
from pathlib import Path
import random
import struct
import sys
import tempfile
import zipfile
import zlib
from compression import zstd

from fusion import encode, recover, volumes
from envelope import scan
from png_trial import SIG, U32, try_png, rebuild


def png_test():
    def chunk(kind, data):
        return U32.pack(len(data)) + kind + data + U32.pack(zlib.crc32(kind+data))

    header = SIG + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0))
    for level in range(10):
        body = zlib.compress(b"\0\xff\x01\x07\0", level)
        png = (header + chunk(b"IDAT", body[:2]) + chunk(b"IDAT", body[2:])
               + chunk(b"IEND", b"") + b"after")
        _, trial, exact = try_png(png)
        if not exact or rebuild(trial) != png:
            raise AssertionError("PNG replay failed")
        bad = png[:len(header)+10] + b"\x05" + png[len(header)+11:]
        _, trial, exact = try_png(bad)
        if exact or rebuild(trial) != bad:
            raise AssertionError("bad IDAT CRC did not fall back")


def test(gear):
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        source = tmp / "mixed.zip"
        rng = random.Random(101)
        header = struct.pack("<BBB9xHHBB", 0, 0, 2, 512, 512, 32, 8)
        base = bytearray(rng.randbytes(512 * 512 * 4))
        with zipfile.ZipFile(source, "w") as archive:
            for i in range(3):
                base[3::4] = bytes([i]) * (512 * 512)
                archive.writestr(f"{i}.tga", header + base)
            archive.writestr("shift", b"unaligned" + base)
            archive.writestr("shift2", base)
            archive.writestr("empty", b"")
            alpha = rng.randbytes(512 * 512)
            for i in range(2):
                rgba = bytearray(rng.randbytes(len(base)))
                rgba[3::4] = alpha
                archive.writestr(f"new{i}.tga", header + rgba)
            base[3::4] = alpha
            archive.writestr("combined.tga", header + base)
        import hybrid
        secondary = tmp / "hybrid"
        secondary.mkdir()
        info = dict(zip_sha=volumes.sha(source), zip_size=source.stat().st_size)
        coded, counts = hybrid.pack(source, secondary, gear, info, 2)
        recovered, _ = hybrid.unpack(coded, secondary)
        if (recovered.read_bytes() != source.read_bytes() or
                counts["images"].get("color_refs") != 3 or counts["images"].get("alpha_refs") != 2):
            raise AssertionError("hybrid layer test failed")
        print(counts["images"])
        result, _ = scan(source, gear)
        if not result["duplicates"]:
            raise AssertionError("failed to find shifted repeats")
        target, stats, _ = encode(source, tmp, gear)
        if stats["tga_spans"] != 6 or not stats["duplicate_bytes"]:
            raise AssertionError(stats)
        restored = recover(target, tmp)
        if restored.read_bytes() != source.read_bytes():
            raise AssertionError("bytes changed")
        restored.unlink()
        with target.open("r+b") as f:
            f.seek(-3, 2)
            b = f.read(1)
            f.seek(-1, 1)
            f.write(bytes([b[0] ^ 1]))
        try:
            recover(target, tmp)
        except (ValueError, zstd.ZstdError):
            pass
        else:
            raise AssertionError("damaged archive accepted")
    print("round trip, shifted duplicates, transparent RGB and corruption OK")


if __name__ == "__main__":
    png_test()
    test(Path(sys.argv[1]))
