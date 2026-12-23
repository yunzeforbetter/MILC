"""Time two MILC builds in ABBA order. Fail on any byte or input drift."""
import argparse
import json
import os
import tempfile
from pathlib import Path
from statistics import mean

from check_archives import equal_bytes
from compare import sha
from delta import measure


def pair(exes, name, folder, speed, shared, *, threads=1, verify=False):
    first = None
    trials = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for i, build in enumerate(("before", "after", "after", "before")):
            dest = root / str(i)
            dest.mkdir()
            row = measure(exes[build], name, folder, {}, dest, speed=speed, shared=shared,
                          threads=threads, verify=verify)
            if not row["files"]:
                raise ValueError("No files")
            if first is None:
                first = row
            elif (row["manifest_sha256"] != first["manifest_sha256"]
                  or not equal_bytes(root / "0" / f"{name}.imgp", dest / f"{name}.imgp")):
                raise ValueError(f"{speed} {name} input or archive changed at run {i + 1}")
            trials.append(dict(build=build, encode_s=row["encode_s"], decode_s=row["decode_s"]))
            print(speed, name, i + 1, build, row["encode_s"], row["decode_s"], flush=True)
    result = {key: first[key] for key in ("dataset", "files", "manifest_sha256", "source_bytes",
                                         "archive_bytes", "archive_sha256", "byte_equal")}
    result.update(speed=speed, shared_bases=shared, archives_identical=True, trials=trials)
    for phase in ("encode", "decode"):
        key = phase + "_s"
        times = {build: mean(r[key] for r in trials if r["build"] == build) for build in exes}
        result["before_" + key] = times["before"]
        result["after_" + key] = times["after"]
        if times["before"]:
            result[phase + "_time_saved_pct"] = round((1 - times["after"] / times["before"]) * 100, 2)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("before", type=Path)
    ap.add_argument("after", type=Path)
    ap.add_argument("groups", nargs="+", help="name=directory")
    ap.add_argument("--speed", choices=("balanced", "max"), required=True)
    ap.add_argument("--shared-bases", action="store_true")
    ap.add_argument("--verify", action="store_true",
                    help="Include built-in readback in compression time. Always unpack and byte-check separately.")
    ap.add_argument("--threads", type=int, default=1, help="Requested stream limit for both encoders")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    if not 1 <= args.threads <= 64:
        ap.error("--threads must be in 1..64")
    if args.json and args.json.exists():
        ap.error("output already exists")
    folders = {}
    for spec in args.groups:
        name, _, src = spec.partition("=")
        if not name.replace("-", "").isalnum() or name in folders or not src or not Path(src).is_dir():
            ap.error(f"invalid or duplicate group {spec}")
        folders[name] = Path(src).resolve()
    # Use the default codec settings even when the parent shell is set up
    # for an ablation. Only this benchmark process and its children change.
    for key in tuple(os.environ):
        if key.startswith("MILC_"):
            del os.environ[key]
    exes = dict(before=args.before.resolve(), after=args.after.resolve())
    report = dict(previous_sha256=sha(exes["before"]), current_sha256=sha(exes["after"]),
                  threads=args.threads, built_in_verify=args.verify, level="bytes", memory_mib=2048, order="ABBA", groups=[])
    for name, source in folders.items():
        result = pair(exes, name, source, args.speed, args.shared_bases,
                      threads=args.threads, verify=args.verify)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        report["groups"].append(result)
    if args.json:
        with args.json.open("x", encoding="utf-8") as fp:
            json.dump(report, fp, indent=2, ensure_ascii=False)
            fp.write("\n")


if __name__ == "__main__":
    main()
