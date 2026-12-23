"""Exercise byte replay with altered physical PNG layouts on a real corpus."""
import argparse
import json
import os
import struct
import tempfile
import zlib
from pathlib import Path

from check_archives import check
from compare import sha
from shared_bases import run


def chunk(tag, body, bad_crc=False):
    crc = zlib.crc32(tag + body) ^ int(bad_crc)
    return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", crc)


def variant(source, index):
    data = source.read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(source.name)
    start = 8
    result = bytearray(data[:start])
    while start + 12 <= len(data):
        n, tag = struct.unpack_from(">I4s", data, start)
        end = start + 12 + n
        if end > len(data):
            raise ValueError("Truncated source")
        if tag == b"IDAT" and n >= 2:
            payload = data[start + 8:end - 4]
            cut = 1 + index % (n - 1)
            result += chunk(tag, payload[:cut]) + chunk(tag, payload[cut:])
        else:
            result += data[start:end]
        if tag == b"IHDR":
            result += chunk(b"tEXt", b"Title\0layout-" + str(index).encode(), index % 4 == 0)
        start = end
        if tag == b"IEND":
            return bytes(result) + data[end:] + b"\0tail" + struct.pack("<I", index)
    raise ValueError("Missing IEND")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    exe = args.exe.resolve()
    inputs = sorted(args.source.glob("*.png"), key=lambda f: f.name)[:args.count]
    if args.count < 2 or len(inputs) != args.count:
        parser.error("Need at least --count PNGs and a count of two or more")
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        folder = root / "variants"
        folder.mkdir()
        for i, path in enumerate(inputs):
            (folder / path.name).write_bytes(variant(path, i))
        archive = root / "decisions.imgp"
        _, log = run(exe, "compress", folder, archive, "--level", "bytes", "--shared-bases",
                     "--speed", "balanced", "--threads", "1", "--no-resume")
        os.environ["MILC_FACTOR"] = "off"  # Decoding is driven by the archive.
        result = check(exe, archive, folder)
        data = archive.read_bytes()
        result.update(executable_sha256=sha(exe), archive_bytes=len(data),
                      invalid_text_crcs=(args.count + 3) // 4,
                      factor=b"BFAC" in data, joint=b"SJNT" in data,
                      diagnostics=[line for line in log.splitlines() if "PNG 联合" in line])
    print(json.dumps(result, ensure_ascii=False))
    if args.json:
        with args.json.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False)
            handle.write("\n")


if __name__ == "__main__":
    main()
