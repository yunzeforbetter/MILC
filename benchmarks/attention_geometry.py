"""Reproduce the derived scale/rotation test and compare byte-exact archives."""
import argparse
import json
import re
import tempfile
from pathlib import Path

from PIL import Image

from compare import sha
from delta import measure


def generate(source, dest):
    paths = sorted(source.glob("*.png"))[:48]
    if len(paths) < 48:
        raise ValueError("Provide at least 48 PNGs in a single directory")
    variants = [(None, 56), (Image.Transpose.ROTATE_90, 84),
                (Image.Transpose.ROTATE_180, 56), (Image.Transpose.ROTATE_270, 84)]
    for i, path in enumerate(paths):
        with Image.open(path) as src:
            rgba = src.convert("RGBA")
        for j, (rotation, size) in enumerate(variants):
            turn = rgba if rotation is None else rgba.transpose(rotation)
            out = turn.resize((size, size), Image.Resampling.NEAREST)
            out.save(dest / f"{i:03}-{j}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--gpu", action="store_true",
                        help="Require an actual device batch and the same archive as CPU")
    args = parser.parse_args()
    cases = [("previous", args.previous, False), ("current", args.current, False)]
    if args.gpu:
        cases.append(("device", args.current, True))
    data = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src = root / "input"
        src.mkdir()
        generate(args.source, src)
        for label, exe, device in cases:
            work = root / label
            work.mkdir()
            row = measure(exe.resolve(), "geometry", src, {}, work, device)
            row["archive_sha256"] = sha(work / "geometry.imgp")
            data[label] = dict(executable_sha256=sha(exe), groups=[row])
            if device:
                if not any(re.search(r"设备 [1-9]\d* 批", s) for s in row["diagnostics"]):
                    raise RuntimeError("No GPU batch completed. Check driver and encoder options.")
                if data["current"]["groups"][0]["archive_sha256"] != row["archive_sha256"]:
                    raise ValueError("CPU and GPU archive bytes differ")
    print(json.dumps(data, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
