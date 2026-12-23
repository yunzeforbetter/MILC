"""Temporary authenticated delta, including a complete PixPack reconstruction recipe."""
from contextlib import closing
from pathlib import Path
import json
import shutil
import tempfile
import time

import decisions
import member_delta
import updates
from fusion import volumes
from delta_trial import BLOCK, base_from_target


def verify(target, info, key, gear, exe, percent, folder, report, workers=5, base_zip=None, shared=False):
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=folder) as td:
        tmp = Path(td)
        patch = tmp/"patch"
        if base_zip is None:
            base = tmp/"base.zip"
            omitted, size = base_from_target(target, base, percent)
            base_info = dict(omitted=omitted, omitted_bytes=size, percent=percent)
            print("member delta", percent, omitted, size, flush=True)
        else:
            base = base_zip
            base_info = dict(existing_base=True)
        with closing(decisions.Workers(exe)) as worker:
            stats = member_delta.make(base, target, patch, tmp, gear, workers, worker, shared=shared)
        recipe = tmp/"recipe"
        with recipe.open("xb") as f, patch.open("rb") as source:
            header = volumes.header(b"DZIPRECP", info)
            f.write(header)
            shutil.copyfileobj(source, f, BLOCK)
        patch.unlink()
        sealed = tmp/"sealed"
        volumes.pp._encrypt_file(recipe, sealed, key, None, None)
        recipe.unlink()
        stats.update(base_info, base=base.stat().st_size, header=len(header), workers=workers,
                     sealed=sealed.stat().st_size, encode=round(time.perf_counter()-started, 3))
        report(stats)
        volumes.pp._decrypt_file(sealed, recipe, key, None, None)
        with recipe.open("rb") as f, patch.open("xb") as out:
            saved = volumes.read_header(f, b"DZIPRECP")
            volumes.check(saved == info, "metadata mismatch")
            shutil.copyfileobj(f, out, BLOCK)
        with closing(decisions.Workers(exe)) as worker:
            member_delta.replay(base, patch, tmp, worker)
        rebuilt = tmp/"target.zip"
        volumes.check(volumes.sha(rebuilt) == saved["zip_sha"], "ZIP mismatch")
        stats.update(verified_zip=True, through_zip=round(time.perf_counter()-started, 3))
        report(stats)
        t = time.perf_counter()
        raw = updates.recompress(rebuilt, saved, tmp)
        volumes.check(volumes.sha(raw) == saved["raw"], "XZ mismatch")
        stats.update(verified_stream=True, recompress=round(time.perf_counter()-t, 3))
        report(stats)
        encrypted = tmp/"replay"
        updates.replay_original(saved, raw, key, encrypted)
        with encrypted.open("rb") as f:
            volumes.render(saved["envelope"], f, tmp/"render", verify_only=True)
        stats.update(verified_volumes=len(saved["envelope"]["parts"]),
                     elapsed=round(time.perf_counter()-started, 3))
        report(stats)


def main():
    import argparse
    import getpass
    import warnings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, help="Trusted PixPack parts directory or full package")
    parser.add_argument("gear", type=Path)
    parser.add_argument("worker", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--shared", action="store_true", help="try cross-group dictionaries before encryption")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--percent", type=int, default=5, choices=range(101), metavar="0..100")
    mode.add_argument("--base-zip", type=Path, help="Use an existing local ZIP instead of simulating")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    for binary in (args.gear, args.worker):
        if not binary.is_file():
            parser.error(f"Missing executable: {binary}")
    if args.base_zip is not None and not args.base_zip.is_file():
        parser.error("Missing base ZIP")
    if not args.package.exists():
        parser.error("Missing package")
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        key = getpass.getpass("Local PixPack password: ")
    if not key:
        parser.error("Empty password")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        info, target = updates.unpack(args.package, root/"source", key)
        verify(target, info, key, args.gear, args.worker, args.percent, root,
               lambda row: print(json.dumps(row), flush=True), workers=args.workers,
               base_zip=args.base_zip, shared=args.shared)


if __name__ == "__main__":
    main()
