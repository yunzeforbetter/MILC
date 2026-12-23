"""Check the independent pixel/PNG ablations on single-segment benchmark archives."""
import argparse
import json
import struct
from pathlib import Path


def sections(path):
    data = path.read_bytes()
    offset = data.index(b"MILC2") + 8
    result = {}
    for expected in (b"TABL", b"PIXL", b"STRU", b"TOKN"):
        name, size = struct.unpack_from("<4sQ", data, offset)
        offset += 12
        if name != expected or size > len(data) - offset:
            raise ValueError(f"Unexpected section in {path.name}, expected {expected!r}")
        result[name] = data[offset:offset + size]
        offset += size
    return len(data), result


def check(name, folders):
    runs = [sections(root / name) for root in folders]
    (old, a), (both, b), (scale, d), (png, s), (chosen, c) = runs
    pixels, p = (both, b) if both <= scale else (scale, d)
    if not (a[b"TABL"] == b[b"TABL"] == d[b"TABL"] == s[b"TABL"] == c[b"TABL"]):
        raise ValueError(f"File table changed in {name}")
    if not (a[b"PIXL"] == s[b"PIXL"] and c[b"PIXL"] == p[b"PIXL"]):
        raise ValueError(f"Pixel stream mismatch in {name}")
    if not (a[b"STRU"] == b[b"STRU"] == d[b"STRU"] and c[b"STRU"] == s[b"STRU"]):
        raise ValueError(f"Structure stream mismatch in {name}")
    if not (a[b"TOKN"] == b[b"TOKN"] == s[b"TOKN"] == d[b"TOKN"] == c[b"TOKN"]):
        raise ValueError(f"DEFLATE tokens changed in {name}")
    px = len(a[b"PIXL"]) - len(c[b"PIXL"])
    st = len(a[b"STRU"]) - len(c[b"STRU"])
    if min(px, st) < 0 or (px, st, px + st) != (old - pixels, old - png, old - chosen):
        raise ValueError(f"Unaccounted cost in {name}")
    return dict(dataset=Path(name).stem, previous_bytes=old, current_bytes=chosen,
                pixels_saved=px, structure_saved=st, streams_identical_to_controls=True,
                pixel_control="pixels" if both <= scale else "scale")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("previous", "pixels", "scale", "png", "current"):
        parser.add_argument(label, type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    folders = (args.previous, args.pixels, args.scale, args.png, args.current)
    names = sorted(f.name for f in args.pixels.glob("*.imgp"))
    if not names or any(set(names) != {f.name for f in root.glob("*.imgp")}
                        for root in (args.png, args.scale)):
        parser.error("The pixel and PNG control directories must contain the same archives")
    rows = [check(name, folders) for name in names]
    for row in rows:
        print(row["dataset"], row["pixels_saved"], row["structure_saved"])
    if args.json:
        with args.json.open("x", encoding="utf-8") as handle:
            json.dump(rows, handle, indent=2)
            handle.write("\n")


if __name__ == "__main__":
    main()
