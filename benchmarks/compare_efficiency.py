"""Alternating pairs of byte-exact MILC runs. One process at a time, no resume."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

from check_archives import equal_bytes
from compare import fingerprint, manifest, sha


def peak_bytes(proc):
    """Windows peak working set (not total allocations). None on other runtimes."""
    if os.name != "nt" or not hasattr(proc, "_handle"):
        return None

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32),
                    ("peak", ctypes.c_size_t), ("rest", ctypes.c_size_t * 7)]

    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    ok = ctypes.WinDLL("psapi").GetProcessMemoryInfo(
        ctypes.c_void_p(int(proc._handle)), ctypes.byref(counters), counters.cb)
    return counters.peak if ok and counters.peak else None


def measure(*cmd):
    env = {k: v for k, v in os.environ.items() if not k.startswith("MILC_")}
    start = time.perf_counter()
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env) as process:
        _, err = process.communicate()
        elapsed = time.perf_counter() - start
        if process.returncode:
            raise RuntimeError(err[-1500:].decode(errors="replace"))
        return dict(seconds=round(elapsed, 4), peak_working_set_bytes=peak_bytes(process))


def compare(previous, current, source, repeat, shared):
    original = manifest(source)
    results = []
    builds = [("previous", previous), ("current", current)]
    reference = None
    for index in range(repeat):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pair = {}
            for name, exe in builds:
                archive, output = root / f"{name}.imgp", root / name
                enc = measure(exe, "compress", source, archive, "--level", "bytes", "--speed", "balanced",
                              *(["--shared-bases"] if shared else []), "--threads", "1", "--memory-mib", "2048",
                              "--no-resume", "--no-verify")
                dec = measure(exe, "decompress", archive, output)
                if manifest(output) != original or not all(
                        equal_bytes(source / path, output / path) for path in original):
                    raise ValueError(f"File verification failed in {name}")
                digest = sha(archive)
                if reference is not None and digest != reference:
                    raise ValueError(f"Archive changed in {name}")
                reference = digest
                pair[name] = dict(encode=enc, decode=dec)
            if not equal_bytes(root / "previous.imgp", root / "current.imgp"):
                raise ValueError("Archive mismatch")
            results.append(pair)
            print(index + 1, pair, flush=True)
        builds.reverse()
    return dict(shared_bases=shared, files=len(original), manifest_sha256=fingerprint(original), archive_sha256=reference,
                byte_equal=True, pairs=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--no-shared", action="store_true", help="Benchmark the ordinary balanced path")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("Need at least one pair.")
    report = compare(args.previous.resolve(), args.current.resolve(), args.source.resolve(), args.repeat, not args.no_shared)
    report.update(previous_sha256=sha(args.previous), current_sha256=sha(args.current))
    if args.json:
        with args.json.open("x", encoding="utf-8") as fp:
            json.dump(report, fp, indent=2)
            fp.write("\n")


if __name__ == "__main__":
    main()
