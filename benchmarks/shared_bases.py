"""Compare two complete bytes archives, then independently unpack and hash each."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import time


def hashes(folder):
    result = {}
    for path in folder.rglob("*"):
        if path.is_file():
            with path.open("rb") as f:
                result[path.relative_to(folder)] = (path.stat().st_size, hashlib.file_digest(f, "sha256").digest())
    return result


def run(*cmd):
    start = time.monotonic()
    result = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(result.stderr[-1500:])
    return round(time.monotonic()-start, 3), result.stderr


def compare(exe, folder):
    files = hashes(folder)
    if not files:
        raise ValueError("empty group")
    stats = dict(files=len(files), source=sum(x[0] for x in files.values()))
    for enabled, name in [(False, "balanced"), (True, "dictionary")]:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            archive, output = tmp/"trial.imgp", tmp/"restored"
            flags = ["--shared-bases"] if enabled else []
            enc, log = run(exe, "compress", folder, archive, "--level", "bytes",
                           "--speed", "balanced", "--threads", "1", "--memory-mib", "2048",
                           "--no-verify", "--no-resume", *flags)
            dec, _ = run(exe, "decompress", archive, output)
            if hashes(output) != files:
                raise RuntimeError("roundtrip mismatch")
            stats[name] = dict(size=archive.stat().st_size, encode=enc, decode=dec, verified=True)
            if enabled:
                hits = re.findall(r"共享基础图 (\d+)，引用 (\d+)，指令 (\d+) B，候选 (\d+) B，原像素流 (\d+) B", log)
                stats["trials"] = [list(map(int, h)) for h in hits]
    stats["saved"] = stats["balanced"]["size"] - stats["dictionary"]["size"]
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    for folder in args.folders:
        print(json.dumps(dict(group=folder.name, **compare(args.exe.resolve(),folder))), flush=True)
