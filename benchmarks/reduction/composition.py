"""Aggregate ZIP member counts by common format without exporting paths."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile


def inspect(path):
    groups = {str(p): {} for p in (1, 5, 100)}
    with zipfile.ZipFile(path) as z:
        for item in z.infolist():
            if item.is_dir():
                continue
            slot = int.from_bytes(hashlib.sha256(item.filename.encode("utf-8")).digest()[:4], "big") % 100
            ext = Path(item.filename).suffix.lower()[1:]
            if ext not in ("png", "tga", "jpg", "jpeg", "gif", "tif", "tiff", "webp", "bmp", "psd"):
                ext = "other"
            for p, labels in groups.items():
                if slot < int(p):
                    counts = labels.setdefault(ext, dict(files=0, size=0))
                    counts["files"] += 1
                    counts["size"] += item.file_size
    return groups


if __name__ == "__main__":
    print(json.dumps(inspect(Path(sys.argv[1]))))
