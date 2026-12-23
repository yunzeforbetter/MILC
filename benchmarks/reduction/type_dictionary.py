"""Compare same-type solid groups to an in-package trained dictionary."""
from compression import zstd
import json
from pathlib import Path
import sys
import zipfile

GROUP = 8 << 20
CAP = 64 << 10


def groups(z, rows):
    buf = bytearray()
    for item in rows:
        with z.open(item) as f:
            while part := f.read(GROUP-len(buf)):
                buf.extend(part)
                if len(buf) == GROUP:
                    yield bytes(buf)
                    buf.clear()
    if buf:
        yield bytes(buf)


def train(z, rows):
    samples = []
    used = 0
    for item in rows[::max(1,len(rows)//2048)]:
        with z.open(item) as f:
            if item.file_size < 8192:
                parts = [f.read()]
            else:
                parts = [f.read(4096)]
                f.seek(item.file_size//2)
                parts.append(f.read(4096))
        for raw in parts:
            if raw:
                used += len(raw)
                samples.append(raw)
        if used >= 8 << 20:
            break
    if used < 2*CAP or len(samples) < 16:
        raise ValueError("too few samples for dictionary")
    return zstd.train_dict(samples, CAP).dict_content


def measure(z, rows):
    raw_dict = train(z, rows)
    trained = zstd.ZstdDict(raw_dict)
    # Same group lengths, plus a dictionary field and one selector per group.
    base = 0
    selected = 4 + len(raw_dict)
    used = count = 0
    for block in groups(z, rows):
        count += 1
        a = zstd.compress(block, level=9)
        b = zstd.compress(block, level=9, zstd_dict=trained)
        if zstd.decompress(b, zstd_dict=trained) != block or zstd.decompress(a) != block:
            raise ValueError("group mismatch")
        base += 4+len(a)
        used += int(len(b) < len(a))
        selected += 5+min(len(a),len(b))
    return dict(files=len(rows), source=sum(x.file_size for x in rows), groups=count,
                baseline=base, dictionary=len(raw_dict), used=used, trial=selected,
                saved=max(0,base-selected), verified=True)


if __name__ == "__main__":
    with zipfile.ZipFile(Path(sys.argv[1])) as z:
        for kind in ("prefab","anim","unity","asset","meta"):
            rows = [x for x in z.infolist() if x.filename.lower().endswith("."+kind)]
            if rows:
                print(json.dumps(dict(kind=kind, **measure(z,rows))),flush=True)
