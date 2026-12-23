"""Prepare the extra variant and derived TGA groups in a new directory."""
import argparse
from pathlib import Path
import re
import shutil
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("icons", type=Path)
ap.add_argument("twemoji", type=Path)
ap.add_argument("destination", type=Path)
args = ap.parse_args()
root = args.destination
root.mkdir(parents=True, exist_ok=False)
for name in ["tga", "tones"]:
    (root / name).mkdir()
for path in args.twemoji.glob("*.png"):
    if re.search(r"(?:^|-)1f3f[b-f](?:-|\.)", path.name, flags=re.IGNORECASE):
        shutil.copyfile(path, root / "tones" / path.name)
icons = sorted(args.icons.rglob("*.png"), key=lambda p: p.relative_to(args.icons).as_posix())
for i, path in enumerate(icons[:64]):
    with Image.open(path) as img:
        img.convert("RGBA" if i % 4 < 2 else "RGB").save(
            root / "tga" / f"{i:02}.tga", compression="tga_rle" if i % 2 else None
        )
