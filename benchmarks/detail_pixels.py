# SPDX-License-Identifier: Apache-2.0
"""Compare complete balanced archives and verify every extracted PNG locally."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from PIL import Image

from local_rate import digest, manifest, timed


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def fingerprint(files):
    h = hashlib.sha256()
    for name in sorted(files, key=lambda p: p.as_posix()):
        h.update(name.as_posix().encode("utf8") + b"\0" + bytes.fromhex(files[name]))
    return h.hexdigest()


def pixels(file):
    with Image.open(file) as im:
        check(im.format == "PNG" and not im.is_animated, f"Expected a static PNG: {file}")
        # Do not silently turn 16-bit samples into an 8-bit comparison.
        with file.open("rb") as f:
            check(f.read(25)[24] <= 8, f"Expected at most 8 bits per channel: {file}")
        return im.size, im.convert("RGBA").tobytes()


def run(cli, tag, root, files, args):
    with tempfile.TemporaryDirectory() as temp:
        arc, out = Path(temp) / "data.imgp", Path(temp) / "decoded"
        check(root not in arc.parents, "Set a temporary directory outside the input tree")
        enc, log, peak = timed([cli, "compress", root, arc, *args])
        check(b"verify=ok" in log, "Missing built-in verification")
        dec, _, dpeak = timed([cli, "decompress", arc, out])
        restored = manifest(out)
        check(files.keys() == restored.keys(), "Output paths differ")
        if args[1] == "bytes":
            check(files == restored, "Original file hash mismatch")
        for name in files:
            check(pixels(root / name) == pixels(out / name), f"RGBA mismatch: {name}")
        check(files == manifest(root), "Input changed while measuring")
        return dict(tag=tag, exe=digest(cli), args=args, size=arc.stat().st_size, sha=digest(arc),
                    enc=enc, dec=dec, peak=peak, dpeak=dpeak, decoded=fingerprint(restored),
                    exact=len(files))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--cli", type=Path, required=True)
    p.add_argument("--previous", type=Path, help="Optional reference binary, otherwise compare on/off")
    p.add_argument("--level", choices=("pixel", "bytes"), default="pixel")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--compare-fast", action="store_true", help="Compare complete detail search with pilot and per-image switching")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--source-textures", action="store_true", help="Use the original RGBA trial in both runs")
    opt = p.parse_args()
    if opt.repeat < 1 or opt.threads < 1 or (opt.source_textures and opt.level != "pixel"):
        p.error("Positive counts required. --source-textures requires pixel mode")
    root = opt.directory.resolve()
    check(root.is_dir(), "Input must be a directory")
    files = manifest(root)
    check(files and all(f.suffix.lower() == ".png" for f in files), "Expected a PNG-only directory")
    args = ["--level", opt.level, "--threads", str(opt.threads), "--speed", "balanced",
            "--no-resume", "--memory-mib", "4096"]
    if opt.source_textures:
        args.append("--source-textures")
    if opt.compare_fast:
        args.append("--detail-pixels")
    runs = []
    pair = [((opt.previous or opt.cli).resolve(), "base", args),
            (opt.cli.resolve(), "detail", args + ["--detail-fast" if opt.compare_fast else "--detail-pixels"])]
    for i in range(opt.repeat):
        result = {name: run(exe, name, root, files, flags)
                  for exe, name, flags in (pair if i % 2 == 0 else pair[::-1])}
        base = result["base"]["size"]
        result["saved_bytes"] = base - result["detail"]["size"]
        result["saved_pct"] = 100 * result["saved_bytes"] / base
        runs.append(result)
    print(json.dumps(dict(n=len(files), source=sum((root / f).stat().st_size for f in files),
                          input=fingerprint(files), runs=runs), indent=2))


if __name__ == "__main__":
    main()
