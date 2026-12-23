"""Generate a deterministic negative control without an external image library."""
import hashlib
from pathlib import Path
import struct
import sys
import zlib


def chunk(tag, body):
    return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))


def generate(dest):
    dest.mkdir(exist_ok=False)
    w = h = 128
    header = chunk(b"IHDR", struct.pack(">2I5B", w, h, 8, 6, 0, 0, 0))
    for i in range(16):
        data = hashlib.shake_256(f"milc-control-{i}".encode()).digest(4 * w * h)
        rows = b"".join(b"\0" + data[j:j+4*w] for j in range(0, len(data), 4*w))
        # A single stored block per 32 KiB keeps the fixture independent of zlib heuristics.
        stream = bytearray(b"\x78\x01")
        for offset in range(0, len(rows), 32768):
            part = rows[offset:offset+32768]
            last = offset + len(part) == len(rows)
            stream += struct.pack("<BHH", last, len(part), 65535 - len(part)) + part
        stream += struct.pack(">I", zlib.adler32(rows))
        png = b"\x89PNG\r\n\x1a\n" + header + chunk(b"IDAT", stream) + chunk(b"IEND", b"")
        (dest / f"{i:02d}.png").write_bytes(png)


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
