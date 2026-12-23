"""Ablate the shared latent and entropy inputs on a directory of images."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from compare import sha
from delta import measure

MODES = ("off", "entropy", "no-vq", "codes", "full")


def compare(exe, folder, previous=None):
    # Keep environmental switches local to this process and restore them
    # even when a manifest mismatch or a CLI error interrupts the trial.
    switches = ("MILC_LATENT", "MILC_ATTENTION", "MILC_NEURAL", "MILC_ATLAS", "MILC_REGION_SEARCH")
    original = {k: os.environ.pop(k) for k in switches if k in os.environ}
    records = {}
    expected = {}
    try:
        cases = (["previous"] if previous else []) + list(MODES)
        for mode in cases:
            binary = previous if mode == "previous" else exe
            if mode != "previous":
                os.environ["MILC_LATENT"] = mode
            with TemporaryDirectory() as tmp:
                store = Path(tmp)
                row = measure(binary, "images", folder, expected, store)
                row["archive_sha256"] = sha(store / "images.imgp")
                if not row["files"]:
                    raise ValueError("No input files")
                expected["images"] = row["manifest_sha256"]
                records[mode] = row
                print(f'{mode:>9} {row["archive_bytes"]:>12} B  '
                      f'encode {row["encode_s"]:8.3f} s  decode {row["decode_s"]:8.3f} s  verified')
    finally:
        for name in switches:
            os.environ.pop(name, None)
        os.environ.update(original)
    if previous and records["previous"]["archive_sha256"] != records["off"]["archive_sha256"]:
        raise ValueError("Previous binary and disabled mode produced different archives")
    if any(records[k]["archive_bytes"] > records["off"]["archive_bytes"] for k in MODES):
        raise ValueError("A candidate exceeded the disabled baseline")
    if not any("共享隐码" in s for s in records["full"]["diagnostics"]):
        print("No latent candidate reported. Check executable and image eligibility.")
    else:
        for mode in ("off", "no-vq", "codes"):
            saved = records[mode]["archive_bytes"] - records["full"]["archive_bytes"]
            print(f"full vs {mode}: {saved:+d} B saved")
    return dict(executable_sha256=sha(exe), previous_sha256=sha(previous) if previous else None,
                results=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--previous", type=Path, help="Optional preceding attention release")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if not args.folder.is_dir():
        parser.error("Provide an input directory")
    if args.json and args.json.exists():
        parser.error("Choose a new output path")
    data = compare(args.exe.resolve(), args.folder.resolve(), args.previous.resolve() if args.previous else None)
    if args.json:
        with args.json.open("x", encoding="utf-8") as output:
            json.dump(data, output, ensure_ascii=False, indent=2)
            output.write("\n")
