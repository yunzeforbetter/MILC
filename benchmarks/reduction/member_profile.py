"""Read-only ZIP profile. Do not emit member paths, digests or raw data."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import zipfile

KNOWN = set("png jpg jpeg webp tga gif svg psd xml json txt csv lua py cpp h cs js ts css "
            "html md pdf wav mp3 ogg mp4 avi bin dat fbx obj anim atlas asset prefab "
            "exe dll zip gz 7z rar pdb unity mat shader db sqlite ttf otf dds ktx bmp "
            "wem bank bytes pak wav wwise res plist scn meta raw bundle cache".split())


def identify(item, head):
    ext = Path(item.filename).suffix[1:].lower()
    if ext in KNOWN:
        return ext
    for sig, family in [(b"\x89PNG", "png"), (b"PK\x03\x04", "zip"), (b"\x1f\x8b", "gz"),
                        (b"RIFF", "riff"), (b"OggS", "ogg"), (b"\xff\xd8\xff", "jpeg"),
                        (b"\x7fELF", "elf"), (b"UnityFS", "unityfs"), (b"DDS ", "dds")]:
        if head.startswith(sig):
            return family
    if head and sum(x in (9, 10, 13) or 32 <= x <= 126 for x in head) > 0.95*len(head):
        return "other_ascii"
    return "other_binary"


def profile(path):
    table = defaultdict(Counter)
    seen = set()
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            if item.is_dir():
                continue
            digest = hashlib.sha256()
            with archive.open(item) as f:
                head = f.read(1024)
                digest.update(head)
                while block := f.read(1 << 20):
                    digest.update(block)
            row = table[identify(item,head)]
            row.update(files=1, size=item.file_size, stored=item.compress_size)
            key = item.file_size, digest.digest()
            if key in seen:
                row.update(duplicate_files=1, duplicate_bytes=item.file_size)
            else:
                seen.add(key)
    return dict(sorted(table.items(), key=lambda p: -p[1]["size"]))


if __name__ == "__main__":
    print(json.dumps(profile(Path(sys.argv[1]))))
