"""Verify one benchmark run against sources using both SHA-256 and a byte scan."""
import argparse
import json
import tempfile
from pathlib import Path

from compare import fingerprint, manifest, sha
from shared_bases import run


def equal_bytes(a, b):
    with a.open("rb") as x, b.open("rb") as y:
        while True:
            data = x.read(1 << 20)
            if data != y.read(1 << 20):
                return False
            if not data:
                return True


def check(exe, archive, source):
    originals = manifest(source)
    with tempfile.TemporaryDirectory() as temp:
        restored = Path(temp) / "out"
        run(exe, "decompress", archive, restored)
        if manifest(restored) != originals:
            raise ValueError(f"Manifest mismatch for {archive.name}")
        for rel in originals:
            if not equal_bytes(source / rel, restored / rel):
                raise ValueError(f"Bytes differ in {archive.name}, {rel}")
    return dict(dataset=archive.stem, archive_sha256=sha(archive),
                files=len(originals), manifest_sha256=fingerprint(originals),
                source_bytes=sum(n for n, _ in originals.values()), byte_equal=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("exe", type=Path)
    ap.add_argument("archives", type=Path, help="Directory created by delta.py --keep")
    ap.add_argument("groups", nargs="+", help="name=directory")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    report = dict(executable_sha256=sha(args.exe), groups=[])
    seen = set()
    for spec in args.groups:
        name, directory = spec.split("=", 1)
        if not name.replace("-", "").isalnum() or name in seen or not directory:
            ap.error(f"Invalid or duplicate group {name}")
        seen.add(name)
        row = check(args.exe.resolve(), args.archives / f"{name}.imgp", Path(directory))
        report["groups"].append(row)
        print(name, row["files"], "identical", flush=True)
    if args.json:
        with args.json.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
