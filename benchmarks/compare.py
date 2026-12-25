"""Run byte-exact archive comparisons. Requires Python 3.14 for tar-zstd."""
import argparse
import hashlib
import json
import lzma
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
import zlib


SPEEDS = ("fast", "balanced", "high", "max")
SEVEN = {"7z-lzma2": "LZMA2:d=64m:fb=273", "7z-ppmd": "PPMd:mem=256m:o=16"}
METHODS = (*SPEEDS, "zip", "tar-xz", "tar-zstd", *SEVEN)


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def manifest(root):
    entries = {}
    for path in root.rglob("*"):
        if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
            raise ValueError("Links are outside the benchmark contract")
        if path.is_file():
            entries[path.relative_to(root).as_posix()] = (path.stat().st_size, sha(path))
    if not entries:
        raise ValueError("No files")
    return entries


def fingerprint(entries):
    data = json.dumps(entries, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def run(*args, cwd):
    result = subprocess.run(args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(result.stdout[-2000:].decode(errors="replace"))


def measure(root, entries, method, opts, stage):
    dest = stage / "restore"
    dest.mkdir()
    arc = stage / ("archive.7z" if method in SEVEN else "archive.imgp")
    names = sorted(entries)
    if method == "tar-zstd":
        from compression import zstd
    start = time.perf_counter()
    if method in SPEEDS:
        preset = ["--auto", "--no-resume"] if opts.auto else []
        run(opts.milc, "compress", root, arc, "--level", "bytes", "--speed", method,
            "--threads", str(opts.threads), "--memory-mib", "2048", "--no-verify", *preset, cwd=stage)
    elif method in SEVEN:
        run(opts.seven, "a", "-t7z", "-mx=9", "-ms=on", "-mmt=1",
            "-m0=" + SEVEN[method], "-mtm=off", "-mta=off", "-mtc=off",
            arc, ".", cwd=root)
    elif method == "zip":
        with zipfile.ZipFile(arc, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as out:
            for name in names:
                out.write(root / name, name)
    else:
        writer = (lzma.open(arc, "wb", preset=9 | lzma.PRESET_EXTREME)
                  if method == "tar-xz" else zstd.open(arc, "wb", level=22))
        with writer, tarfile.open(fileobj=writer, mode="w|") as out:
            for name in names:
                info = tarfile.TarInfo(name)
                info.size = entries[name][0]
                with (root / name).open("rb") as src:
                    out.addfile(info, src)
    mid = time.perf_counter()
    if method in SPEEDS:
        run(opts.milc, "decompress", arc, dest, "--memory-mib", "2048", cwd=stage)
    elif method in SEVEN:
        run(opts.seven, "x", "-y", arc, cwd=dest)
    elif method == "zip":
        with zipfile.ZipFile(arc) as src:
            src.extractall(dest)
    else:
        reader = lzma.open if method == "tar-xz" else zstd.open
        with reader(arc, "rb") as src, tarfile.open(fileobj=src, mode="r|") as inp:
            inp.extractall(dest, filter="data")
    end = time.perf_counter()
    if manifest(dest) != entries:
        raise RuntimeError(f"Round trip failed for {method}")
    return dict(method=method, archive_bytes=arc.stat().st_size, encode_s=round(mid-start, 4),
                decode_s=round(end-mid, 4), verified=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--milc", type=Path, default=Path("target/release/milc-cli" +
                        (".exe" if sys.platform == "win32" else "")))
    parser.add_argument("--seven", default=shutil.which("7z") or shutil.which("7zz"))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--auto", action="store_true",
                        help="Use MILC's GUI presets. The default keeps the historical manual CLI settings.")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["balanced", "zip"])
    opts = parser.parse_args()
    root = opts.source.resolve(strict=True)
    opts.milc = opts.milc.resolve(strict=True)
    if not root.is_dir() or opts.threads < 1:
        parser.error("A directory and positive thread count are required")
    if opts.output.resolve().is_relative_to(root) or Path(tempfile.gettempdir()).resolve().is_relative_to(root):
        parser.error("Report and temporary files must be outside the source")
    if opts.output.exists():
        parser.error("Report already exists")
    entries = manifest(root)
    meta = dict(python=platform.python_version(), os=platform.system(), arch=platform.machine(),
                zlib=zlib.ZLIB_RUNTIME_VERSION, milc_sha256=sha(opts.milc), threads=opts.threads)
    if opts.auto:
        meta["milc_auto"] = True
    if "tar-zstd" in opts.methods:
        from compression import zstd
        meta["zstd"] = zstd.zstd_version
    if set(opts.methods).intersection(SEVEN):
        if not opts.seven:
            parser.error("Provide --seven with the path to 7z or 7zz")
        opts.seven = str(Path(opts.seven).resolve(strict=True))
        meta["seven"] = subprocess.check_output([opts.seven]).decode(errors="replace").strip().splitlines()[0]
    report = dict(dataset=opts.label, files=len(entries), source_bytes=sum(n for n, _ in entries.values()),
                  manifest_sha256=fingerprint(entries), environment=meta, results=[])
    for name in opts.methods:
        with tempfile.TemporaryDirectory(prefix="milc-check-") as stage:
            row = measure(root, entries, name, opts, Path(stage))
        report["results"].append(row)
        print(opts.label, row, flush=True)
    if manifest(root) != entries:
        raise RuntimeError("Source changed during measurement")
    with opts.output.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(report, out, indent=2, ensure_ascii=False)
        out.write("\n")


if __name__ == "__main__":
    main()
