"""Attribute changes in matched, single-block, single-shard bytes archives."""
import argparse
import json
from pathlib import Path
import struct

from check_joint import sections
from compare import sha


def pixel_tag(stream):
    if len(stream) < 10 or struct.unpack_from("<HQ", stream) != (1, len(stream) - 10):
        raise ValueError("Expected a single pixel shard")
    return stream[10:14].hex()


def compare(old, new, tag=b"MLC\x0d"):
    old_size, a = sections(old)
    new_size, b = sections(new)
    if any(a[k] != b[k] for k in (b"TABL", b"STRU", b"TOKN")):
        raise ValueError(f"Different file table or PNG side information in {new.name}")
    old_px, new_px = a[b"PIXL"], b[b"PIXL"]
    before, after = pixel_tag(old_px), pixel_tag(new_px)
    saved = old_size - new_size
    if saved < 0 or saved != len(old_px) - len(new_px):
        raise ValueError(f"Size change not explained by pixel coding in {new.name}")
    old_hash, new_hash = sha(old), sha(new)
    if not saved and old_hash != new_hash:
        raise ValueError(f"Expected byte-identical fallback in {new.name}")
    if saved and after != tag.hex():
        raise ValueError(f"Expected pixel tag {tag.hex()} in {new.name}")
    return dict(dataset=new.stem, previous_sha256=old_hash, current_sha256=new_hash,
                previous_bytes=old_size, current_bytes=new_size, previous_pixels=len(old_px),
                current_pixels=len(new_px), previous_tag=before, current_tag=after,
                structure_bytes=len(b[b"STRU"]), token_bytes=len(b[b"TOKN"]),
                saved_bytes=saved, side_streams_identical=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path, help="Directory created by delta.py --keep")
    parser.add_argument("current", type=Path)
    parser.add_argument("datasets", nargs="+", help="Archive names without .imgp")
    parser.add_argument("--json", type=Path)
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--multiscale", choices=("local", "shared"),
                       help="Require the specified multiscale predictor for smaller archives")
    model.add_argument("--gln", action="store_true", help="Require the gated model for smaller archives")
    args = parser.parse_args()
    tag = {"local": b"MLC\x10", "shared": b"MLC\x0f"}.get(
        args.multiscale, b"MLC\x0e" if args.gln else b"MLC\x0d")
    rows = []
    for name in args.datasets:
        if not name.replace("-", "").isalnum():
            parser.error("Invalid dataset name")
        fn = name + ".imgp"
        row = compare(args.previous / fn, args.current / fn, tag)
        print(name, row["previous_bytes"], row["current_bytes"], row["saved_bytes"], flush=True)
        rows.append(row)
    if args.json:
        with args.json.open("x", encoding="utf-8") as out:
            json.dump(rows, out, indent=2)
            out.write("\n")


if __name__ == "__main__":
    main()
