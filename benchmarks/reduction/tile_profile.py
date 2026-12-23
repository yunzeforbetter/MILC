"""Measure aligned non-flat tile overlap. Hash matches are diagnostic only."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from PIL import Image
import json
import numpy as np
import sys
import zipfile


def profile(source, side=32):
    shared = set()
    result = defaultdict(Counter)
    with zipfile.ZipFile(source) as z:
        for item in z.infolist():
            fmt = Path(item.filename).suffix.lower()[1:]
            if fmt not in ("tga","png") or item.is_dir():
                continue
            stats = result[fmt]
            with z.open(item) as stream, Image.open(stream) as image:
                w, h = image.size
                if image.mode not in ("RGBA","RGB"):
                    stats["excluded_mode"] += 1
                    continue
                if h < side or w < side:
                    stats["excluded_small"] += 1
                    continue
                pixels = np.asarray(image)
            stats.update(images=1, raw=pixels.size)
            new = set()
            for name, layer in [("rgb",pixels[:,:,:3]), ("alpha",pixels[:,:,3:])]:
                channels = layer.shape[2]
                if not channels:
                    continue
                cols = w//side
                for y in range(0,h-side+1,side):
                    stripe = layer[y:y+side,:cols*side].reshape(
                        side,cols,side,channels).transpose(1,0,2,3).reshape(cols,side*side,channels)
                    flat = (stripe == stripe[:,:1,:]).all(axis=(1,2))
                    stats[name+"_covered"] += stripe.size
                    stats[name+"_flat"] += int(flat.sum())*side*side*channels
                    for tile in stripe[~flat]:
                        key = (channels,sha256(tile.tobytes()).digest()[:16])
                        if key in shared:
                            stats[name+"_cross"] += tile.size
                        new.add(key)
            shared.update(new)
    return dict(result)


if __name__ == "__main__":
    print(json.dumps(profile(Path(sys.argv[1]))))
