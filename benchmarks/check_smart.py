"""Measure complete archives and check extracted bytes on a user-supplied directory.

Usage: python benchmarks/check_smart.py path/to/milc-cli.exe path/to/images
Optionally add --jpeg for the native build, --models or --repeat 3.
Use --bands for a paired maximum-preset comparison, with optional --shared-bases.
Use --packets to compare local subbands with shared, tree, joint and automatic selection.
Use --deflate-replay for paired packet-auto runs with and without PNG replay.
Use --textures for cumulative texture models over the PNG replay baseline.
Use --pretrained to compare auto, the frozen prior and optional --gpu.
Use --atlas to compare pretrained, distribution and atlas. Add --gpu for a fourth run.
No files are written inside the input tree.
"""
import argparse
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path


def digest(path):
    with path.open("rb") as src:
        h = hashlib.sha256()
        for block in iter(lambda: src.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def manifest(root):
    return {p.relative_to(root).as_posix(): (p.stat().st_size, digest(p))
            for p in sorted(root.rglob("*")) if p.is_file()}


def call(args, logs=None):
    start = time.perf_counter()
    proc = subprocess.run(args, capture_output=True)
    if proc.returncode:
        raise RuntimeError((proc.stdout + proc.stderr).decode("utf-8", "replace")[-2000:])
    duration = round(time.perf_counter() - start, 6)
    if logs is not None:
        logs.extend((proc.stdout + proc.stderr).decode("utf-8", "replace").splitlines())
    return duration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--jpeg", action="store_true")
    parser.add_argument("--models", action="store_true")
    parser.add_argument("--bands", action="store_true",
                        help="Compare maximum preset with and without local subbands")
    parser.add_argument("--packets", action="store_true",
                        help="Measure subbands, cross-image coefficients, packet trees, joint and automatic selection")
    parser.add_argument("--textures", action="store_true",
                        help="Compare packet auto + replay with four cumulative texture modes")
    parser.add_argument("--deflate-replay", action="store_true",
                        help="Compare automatic packets with and without additional PNG profiles")
    parser.add_argument("--shared-bases", action="store_true",
                        help="Include shared bases in both sides of a paired comparison")
    parser.add_argument("--pretrained", action="store_true",
                        help="Compare texture auto against the embedded integer prior")
    parser.add_argument("--atlas", action="store_true",
                        help="Compare pretrained, direct categorical and atlas generation")
    parser.add_argument("--gpu", action="store_true",
                        help="Also encode with CUDA and check identical archives (with --pretrained or --atlas)")
    args = parser.parse_args()
    if args.gpu and not (args.pretrained or args.atlas):
        parser.error("--gpu requires --pretrained or --atlas")
    paired = sum([args.bands, args.packets, args.deflate_replay, args.textures, args.pretrained, args.atlas])
    if args.shared_bases and not paired:
        parser.error("--shared-bases requires --bands, --packets, --textures, --atlas, --pretrained or --deflate-replay")
    if paired > 1 or (paired and (args.jpeg or args.models)):
        parser.error("Use --bands, --packets, --textures, --atlas, --pretrained or --deflate-replay separately from other comparisons")
    src, exe = args.images.resolve(), args.exe.resolve()
    if not src.is_dir() or not exe.is_file() or min(args.threads, args.repeat) < 1:
        parser.error("Supply a directory, executable and positive settings")
    if Path(tempfile.gettempdir()).resolve().is_relative_to(src):
        parser.error("Use an input directory outside the temporary workspace")
    inputs = manifest(src)
    if not inputs:
        parser.error("The source directory is empty")
    modes = [["max", "--shared-bases"], ["max", "--adaptive"]]
    if paired:
        common = ["max"] + (["--shared-bases"] if args.shared_bases else [])
        local = [*common, "--local-bands"]
        modes = [common, local]
        if args.packets:
            modes = [local] + [[*local, "--packet-mode", m] for m in ("shared", "tree", "joint", "auto")]
        if args.deflate_replay:
            baseline = [*local, "--packet-mode", "auto"]
            modes = [baseline, [*baseline, "--deflate-replay"]]
        if args.textures:
            baseline = [*local, "--packet-mode", "auto", "--deflate-replay"]
            depths = ("dictionary", "nonlocal", "deep", "auto")
            modes = [baseline] + [[*baseline, "--texture-mode", m] for m in depths]
        if args.pretrained:
            baseline = [*local, "--packet-mode", "auto", "--deflate-replay", "--texture-mode"]
            modes = [[*baseline, "auto"], [*baseline, "pretrained"]]
            if args.gpu:
                modes.append([*baseline, "pretrained", "--gpu"])
        if args.atlas:
            baseline = [*local, "--packet-mode", "auto", "--deflate-replay", "--texture-mode"]
            depths = ("pretrained", "distribution", "atlas")
            modes = [[*baseline, m] for m in depths]
            if args.gpu:
                modes.append([*baseline, "atlas", "--gpu"])
    if args.jpeg:
        modes.extend([["max"], ["max", "--jpeg-xl"]])
    if args.models:
        modes.extend([["high"], ["high", "--context-mix", "--wavelet"]])
    for run in range(args.repeat):
        pair, hashes = {}, {}
        for options in (reversed(modes) if run % 2 else modes):
            with tempfile.TemporaryDirectory() as folder:
                archive, out = Path(folder) / "test.imgp", Path(folder) / "out"
                flag = ["--level", "bytes", "--threads", str(args.threads),
                        "--memory-mib", "2048", "--no-resume", "--no-verify", "--speed", *options]
                log = []
                enc = call([exe, "compress", src, archive, *flag], log)
                dec = call([exe, "decompress", archive, out, "--memory-mib", "2048"])
                if manifest(out) != inputs:
                    raise RuntimeError("Extracted file list, size or SHA-256 mismatch")
                archive_hash = digest(archive)
                if args.pretrained or args.atlas:
                    key = "gpu" if "--gpu" in options else options[-1]
                    hashes[key] = archive_hash
                    pair[key] = archive.stat().st_size
                elif args.textures:
                    key = options[-1] if "--texture-mode" in options else "baseline"
                    pair[key] = archive.stat().st_size
                elif args.deflate_replay:
                    pair["--deflate-replay" in options] = archive.stat().st_size
                elif args.bands:
                    pair["--local-bands" in options] = archive.stat().st_size
                elif args.packets:
                    pair[options[-1] if "--packet-mode" in options else "local"] = archive.stat().st_size
                print(json.dumps(dict(run=run+1, flags=flag, count=len(inputs),
                                      source_bytes=sum(row[0] for row in inputs.values()),
                                      archive_bytes=archive.stat().st_size,
                                      archive_sha256=archive_hash, encoder_sha256=digest(exe),
                                      cuda_prior_calls=sum("CUDA 离线推理" in s for s in log),
                                      cuda_prior_fallbacks=sum("离线预测回退 CPU" in s for s in log),
                                      encode_s=enc, decode_s=dec, verified=True)), flush=True)
        if manifest(src) != inputs:
            raise RuntimeError("Input changed during measurement")
        if args.atlas:
            if args.gpu and hashes["gpu"] != hashes["atlas"]:
                raise RuntimeError("CPU and GPU archives differ")
            last = pair["pretrained"]
            for key in depths[1:]:
                saved = pair["pretrained"] - pair[key]
                print(json.dumps(dict(run=run+1, texture_mode=key, saved_bytes=saved,
                                      step_bytes=last-pair[key],
                                      identical_gpu=True if args.gpu and key == "atlas" else None,
                                      saved_percent=round(100 * saved / pair["pretrained"], 6))), flush=True)
                last = pair[key]
        elif args.pretrained:
            if args.gpu and hashes["gpu"] != hashes["pretrained"]:
                raise RuntimeError("CPU and GPU archives differ")
            saved = pair["auto"] - pair["pretrained"]
            print(json.dumps(dict(run=run+1, saved_bytes=saved,
                                  identical_gpu=True if args.gpu else None,
                                  saved_percent=round(100 * saved / pair["auto"], 6))), flush=True)
        elif args.textures:
            last = pair["baseline"]
            for key in depths:
                saved = pair["baseline"] - pair[key]
                print(json.dumps(dict(run=run+1, texture_mode=key, saved_bytes=saved,
                                      step_bytes=last-pair[key],
                                      saved_percent=round(100 * saved / pair["baseline"], 6))), flush=True)
                last = pair[key]
        elif args.packets:
            for key in ("shared", "tree", "joint", "auto"):
                saved = pair["local"] - pair[key]
                print(json.dumps(dict(run=run+1, packet_mode=key, saved_bytes=saved,
                                      saved_percent=round(100 * saved / pair["local"], 6))), flush=True)
        elif args.bands or args.deflate_replay:
            saved = pair[False] - pair[True]
            if args.deflate_replay and saved < 0:
                raise RuntimeError("PNG replay increased the archive size")
            print(json.dumps(dict(run=run+1, saved_bytes=saved,
                                  saved_percent=round(100 * saved / pair[False], 6))), flush=True)


if __name__ == "__main__":
    main()
