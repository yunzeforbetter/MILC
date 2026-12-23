# SPDX-License-Identifier: Apache-2.0
"""Reproduce the static WebP subset from the previously locked, verified crate."""
from pathlib import Path
import argparse
import hashlib
import tarfile

root = Path(__file__).resolve().parents[1] / "third_party" / "libwebp"
digest = "54cd30df7c7165ce74a456e4ca9732c603e8dc5e60784558c1c6dc047f876733"
directories = {"sharpyuv", "src/enc", "src/dec", "src/utils", "src/dsp", "src/webp"}
notices = {"COPYING", "PATENTS", "AUTHORS"}


def integrate(data):
    # The original notices stay in place. Only this upstream file changes.
    changes = [
        ('#include "src/enc/cost_enc.h"', '\n// Modified by MILC: optional per-picture rate controls.\n#include "milc_rate.h"'),
        ('  // purely indicative in the bitstream', '  MilcRemapSegments(enc);\n\n'),
        ('  const int method = it->enc_->method_;\n\n  InitScore(rd);', ''),
        ('  VP8SetSkip(it, is_skipped);', '\n  MilcRestoreWeights(it, &saved);'),
    ]
    source = data.decode("utf-8").replace("\r\n", "\n")
    for anchor, extra in changes:
        if source.count(anchor) != 1:
            raise ValueError(f"Review upstream change at {anchor!r}")
        if anchor.startswith("  //"):
            replacement = extra + anchor
        elif not extra:
            replacement = anchor.replace("  InitScore(rd);", "  MilcWeights saved;\n  MilcScaleWeights(it, &saved);\n  InitScore(rd);")
        else:
            replacement = anchor + extra
        source = source.replace(anchor, replacement)
    return source.encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crate", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if hashlib.sha256(args.crate.read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected libwebp-sys crate digest")
    files = {}
    prefix = "libwebp-sys-0.9.6/vendor/"
    with tarfile.open(args.crate, "r:gz") as archive:
        for member in archive:
            if not member.isfile() or not member.name.startswith(prefix):
                continue
            rel = Path(member.name[len(prefix):])
            if rel.as_posix() not in notices and not (
                rel.parent.as_posix() in directories and rel.suffix in (".h", ".c")
                and rel.name not in ("mux.h", "demux.h")
            ):
                continue
            data = archive.extractfile(member).read()
            files[rel] = integrate(data) if rel.as_posix() == "src/enc/quant_enc.c" else data
    if not all(Path(n) in files for n in notices | {"src/enc/quant_enc.c"}):
        raise ValueError("Missing required source or notice")
    if args.check:
        actual = {p.relative_to(root) for p in root.rglob("*") if p.is_file() and p.name != "MILC.md"}
        if actual != set(files):
            raise ValueError(f"Source selection changed: {actual ^ set(files)}")
        for rel, data in files.items():
            if (root / rel).read_bytes() != data:
                raise ValueError(f"Unexpected modification to {rel}")
    else:
        root.mkdir(parents=True, exist_ok=False)
        for rel, data in files.items():
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    print(f"WebP source subset verified from {digest}: {len(files)} files")


if __name__ == "__main__":
    main()
