"""Deterministic positive and negative controls for shared_bases.py (Pillow)."""
import argparse
import json
from pathlib import Path
import random
import tempfile

from PIL import Image
from shared_bases import compare


def generate(source, dest, noise):
    rand = random.Random(3449)
    with Image.open(source) as icon:
        base = icon.convert("RGBA")
    w, h = base.size
    for i in range(32):
        if noise:
            image = Image.frombytes("RGBA", (w, h), rand.randbytes(w*h*4))
        else:
            image = base.copy()
            if i & 1:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if i & 2:
                image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            lut = [(v + k*i) % 256 for k in (1, 3, -2, 0) for v in range(256)]
            image = image.point(lut)
            for p in rand.sample(range(w*h), w*h//100):
                image.putpixel((p % w, p // w), tuple(rand.randbytes(4)))
        image.save(dest/f"{i:02}.png", compress_level=6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    parser.add_argument("icons", type=Path)
    args = parser.parse_args()
    source = sorted(args.icons.glob("*.png"))[0]
    for noise, name in [(False, "variants"), (True, "noise")]:
        with tempfile.TemporaryDirectory() as td:
            generate(source, Path(td), noise)
            result = compare(args.exe.resolve(), Path(td))
            print(json.dumps(dict(group=name, **result)), flush=True)
