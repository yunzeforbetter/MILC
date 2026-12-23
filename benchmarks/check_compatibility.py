"""Cross-decode with two local MILC builds and verify boundary cases without Pillow."""
import argparse
import json
import lzma
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib

from check_archives import equal_bytes
from compare import manifest, sha


def cli(exe, *args, reject=False):
    env = {k: v for k, v in os.environ.items() if not k.startswith("MILC_")}
    result = subprocess.run([exe, *args], capture_output=True, env=env, timeout=180)
    if reject:
        if result.returncode != 1 or b"panicked at" in result.stderr:
            raise ValueError(f"Expected clean rejection of {args[1]}: {result.returncode}")
    elif result.returncode:
        raise ValueError(result.stderr[-1500:].decode(errors="replace"))


def chunk(name, data):
    return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))


def png(w, h, depth, seed=0, tail=b"", level=6):
    header = struct.pack(">IIBBBBB", w, h, depth, 6, 0, 0, 0)
    raw = b"".join(b"\0" + bytes((x + seed + y * 7) % 256 if (x + 1) % 4 else 0
                                 for x in range(w * depth // 2)) for y in range(h))
    z = zlib.compress(raw, level)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"tEXt", b"k\0value")
            + chunk(b"IDAT", z[:1]) + chunk(b"IDAT", b"") + chunk(b"IDAT", z[1:])
            + chunk(b"IEND", b"") + tail)


def same(a, b):
    files = manifest(a)
    if manifest(b) != files or not all(equal_bytes(a / f, b / f) for f in files):
        raise ValueError(f"Files differ: {a.name}, {b.name}")


def legacy_forms(archive):
    """Construct single-shard containers from a real, encoded tiny PNG fixture."""
    start = archive.index(b"MILC2")
    offset = start + 8
    old = bytearray(b"MILC1" + archive[start + 5:start + 6])
    for tag in (b"TABL", b"PIXL", b"STRU", b"TOKN"):
        name, n = struct.unpack_from("<4sQ", archive, offset)
        offset += 12
        if tag != name or offset + n > len(archive):
            raise ValueError("Missing legacy test section")
        block = archive[offset:offset + n]
        offset += n
        if tag == b"TABL":
            table = lzma.decompress(block)
            count, length = struct.unpack_from("<IH", table)
            if count != 1 or table[6 + length] != 0 or table[-2:] != b"\0\0":
                raise ValueError("Need a single coded PNG")
            block = lzma.compress(table[:-2])
        else:
            if struct.unpack_from("<HQ", block) != (1, len(block) - 10):
                raise ValueError("Expected a single shard")
            block = block[10:]
        old.extend(struct.pack("<4sQ", tag, len(block)) + block)
    return bytes(old), archive[start:offset]


def exercise(root, before, after):
    simple = root / "png"
    simple.mkdir()
    (simple / "图.png").write_bytes(png(33, 17, 8, level=0))
    mixed = root / "混合 文件"
    mixed.mkdir()
    for i, dims in enumerate(((1, 1), (1, 19), (17, 1), (13, 17), (33, 17), (33, 17))):
        d = mixed / str(i)
        d.mkdir()
        (d / "同名.png").write_bytes(png(*dims, 8, i, b"\0end"))
    (mixed / "空.bin").write_bytes(b"")
    (mixed / "duplicate.png").write_bytes((mixed / "0/同名.png").read_bytes())
    (mixed / "截断.png").write_bytes(png(1, 1, 8)[:59])
    (mixed / "deep.png").write_bytes(png(5, 9, 16))
    (mixed / "opaque.bin").write_bytes(bytes(range(256)) * 4)
    results = []
    for label, folder, flags in [
        ("single", simple, ["--level", "bytes", "--speed", "balanced"]),
        ("fast", mixed, ["--level", "bytes", "--speed", "fast"]),
        ("mixed", mixed, ["--level", "bytes", "--shared-bases", "--threads", "3"]),
        ("balanced", mixed, ["--level", "bytes"]),
        ("high", simple, ["--level", "bytes", "--speed", "high"]),
        ("max", simple, ["--level", "bytes", "--speed", "max"]),
        ("pixel", simple, ["--level", "pixel"]),
        ("visual", simple, ["--level", "visual"]),
        ("lossy-zero", simple, ["--level", "lossy", "--quality", "0"]),
        ("lossy-full", simple, ["--level", "lossy", "--quality", "100"]),
    ]:
        archives, outputs = [], []
        for i, (writer, reader) in enumerate(((before, after), (after, before))):
            arc = root / f"{label}-{i}.imgp"
            out = root / f"{label}-{i}"
            cli(writer, "compress", folder, arc, "--no-resume", *flags)
            cli(reader, "decompress", arc, out)
            if flags[1] == "bytes":
                same(folder, out)
            archives.append(arc)
            outputs.append(out)
        same(*outputs)
        if not equal_bytes(*archives):
            raise ValueError(f"Archive differs for {label}")
        results.append(dict(case=label, files=len(manifest(folder)), archive_bytes=archives[0].stat().st_size,
                            archive_identical=True, cross_decode_equal=True, original_compared=flags[1] == "bytes"))
        print(label, "ok", flush=True)

    single = (root / "single-0.imgp").read_bytes()
    old, inner = legacy_forms(single)
    for data in (old, inner):
        label = data[:5].decode()
        arc = root / (label + ".imgp")
        arc.write_bytes(data)
        for i, reader in enumerate([before, after]):
            out = root / f"{label}-{i}"
            cli(reader, "decompress", arc, out)
            same(simple, out)
        print(label, "ok", flush=True)
    malformed = [b"", inner[:4], inner[:7], inner[:-1], inner[:12] + b"\xff" * 8 + inner[20:],
                 single[:-1], single[:15], old[:-1]]
    for i, data in enumerate(malformed):
        arc = root / f"damaged-{i}.imgp"
        arc.write_bytes(data)
        cli(after, "decompress", arc, root / f"bad-{i}", reject=True)
    return dict(cases=results, constructed_legacy_containers=["MILC1", "MILC2"],
                clean_rejections=len(malformed), previous_sha256=sha(before), current_sha256=sha(after))


def check_network(root, before, after, archive, source, tag):
    """Exercise the pixel decoder itself, including without outer checksums."""
    data = archive.read_bytes()
    start = data.index(b"MILC2")
    offset = start + 8
    for expected in (b"TABL", b"PIXL", b"STRU", b"TOKN"):
        name, size = struct.unpack_from("<4sQ", data, offset)
        offset += 12
        if name != expected or offset + size > len(data):
            raise ValueError("Expected one valid MILC2 payload")
        if name == b"PIXL":
            if struct.unpack_from("<HQ", data, offset) != (1, size - 10):
                raise ValueError("Expected one pixel shard")
            pixel = offset + 10
            if data[pixel:pixel + 5] != tag:
                raise ValueError(f"Expected pixel tag {tag.hex()}")
        offset += size
    inner = root / "gated.imgp"
    inner.write_bytes(data[start:offset])
    cli(before, "decompress", archive, root / "unsupported", reject=True)
    cli(before, "decompress", inner, root / "inner-unsupported", reject=True)
    restored = root / "restored"
    cli(after, "decompress", inner, restored)
    same(source, restored)
    invalid = (0, 1, 126, 190, 255)
    for flag in invalid:
        modified = bytearray(data[start:offset])
        modified[pixel + 4 - start] = flag
        inner.write_bytes(modified)
        cli(after, "decompress", inner, root / f"flags-{flag}", reject=True)
    return dict(archive_sha256=sha(archive), previous_reader_rejected=True,
                previous_reader_rejected_inner=True, inner_byte_equal=True,
                invalid_flags_rejected=list(invalid))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--json", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--multiscale", nargs=2, metavar=("ARCHIVE", "SOURCE"), type=Path,
                       help="Verify a shared multiscale archive against an older reader")
    group.add_argument("--local", nargs=2, metavar=("ARCHIVE", "SOURCE"), type=Path,
                       help="Verify a per-image multiscale archive against an older reader")
    group.add_argument("--gated", nargs=2, metavar=("ARCHIVE", "SOURCE"), type=Path,
                        help="Also verify one new single-shard gated archive against an older reader")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        report = exercise(Path(tmp), args.before.resolve(), args.after.resolve())
        for key, tag in [("gated", b"MLC\x0e\xfe"), ("multiscale", b"MLC\x0f\xfe"), ("local", b"MLC\x10\xfe")]:
            if files := getattr(args, key):
                report[key] = check_network(Path(tmp), args.before.resolve(), args.after.resolve(), *files, tag)
    if args.json:
        with args.json.open("x", encoding="utf-8") as fp:
            json.dump(report, fp, indent=2)
            fp.write("\n")
    print("Compatibility checks passed.")


if __name__ == "__main__":
    main()
