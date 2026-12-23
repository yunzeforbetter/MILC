# SPDX-License-Identifier: Apache-2.0
"""Measure complete MILC archives on a local image collection without exporting images."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest(root):
    return {p.relative_to(root): digest(p) for p in sorted(root.rglob("*")) if p.is_file()}


def windows_peak(process):
    """Peak working set in bytes, available on the retained process handle."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD),
                    ("peak", ctypes.c_size_t), ("rest", ctypes.c_size_t * 7)]

    info = Counters()
    info.cb = ctypes.sizeof(info)
    read = ctypes.windll.psapi.GetProcessMemoryInfo
    if not read(wintypes.HANDLE(process._handle), ctypes.byref(info), info.cb):
        raise ctypes.WinError()
    return info.peak


def timed(args):
    start = time.perf_counter()
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as child:
        stdout, stderr = child.communicate()
        elapsed = time.perf_counter() - start
        if child.returncode:
            raise RuntimeError(stderr.decode("utf-8", "replace"))
        return elapsed, stdout, windows_peak(child)


def measure_s2(tool, original, output):
    """Prefer file scores. Report a separate sample comparison on decode errors."""
    if digest(original) == digest(output):
        return 100.0, "identical"
    try:
        return float(subprocess.check_output([tool, original, output], stderr=subprocess.PIPE)), "file"
    except subprocess.CalledProcessError as exc:
        if b"Could not decode original image" not in exc.stderr:
            raise
        # Some otherwise readable PNGs contain an invalid ICC rendering intent.
        # Remove all metadata in a temporary copy of both sides, never in place.
        from PIL import Image
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for idx, src in enumerate((original, output)):
                path = Path(folder) / f"{idx}.png"
                with Image.open(src) as im:
                    rgba = im.convert("RGBA")
                    rgba.info.clear()
                    rgba.save(path)
                paths.append(path)
            return float(subprocess.check_output([tool, *paths])), "decoded RGBA, metadata excluded"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images", type=Path)
    p.add_argument("--cli", required=True, type=Path)
    p.add_argument("--previous", type=Path, help="Previous CLI supporting --local-quality")
    p.add_argument("--quality", type=int, choices=range(101), metavar="Q", default=80)
    p.add_argument("--min-s2", type=int, choices=range(101), metavar="S")
    p.add_argument("--repeat", type=int, default=1)
    study = p.add_mutually_exclusive_group()
    study.add_argument("--atlas", action="store_true",
                   help="Compare shared textures and joint R/D separately and together on top of --local-quality")
    study.add_argument("--rgb-textures", action="store_true",
                       help="Compare RGB patches with shared textures, checking exact decoded PNGs")
    study.add_argument("--compare-rgb", action="store_true",
                       help="Run --rgb-textures on both --previous and --cli, checking decoded PNGs")
    study.add_argument("--source-textures", action="store_true",
                       help="Compare fixed-quality RGB with original RGBA candidates, requires Pillow")
    study.add_argument("--pixel-source", action="store_true",
                       help="Compare balanced pixel archives and verify original RGBA, requires Pillow")
    study.add_argument("--photo-rd", action="store_true",
                       help="Compare Q-matched WebP and photo search, including reversible JPEGs")
    study.add_argument("--photo-max", action="store_true",
                       help="Compare full photo search with additional slow AVIF and gated JPEG XL")
    study.add_argument("--photo-fast", action="store_true",
                       help="Compare full photo search (previous CLI if supplied) with the new short search")
    p.add_argument("--s2-tool", type=Path, help="Standalone ssimulacra2 executable for photo comparisons")
    p.add_argument("--block-mib", type=int, choices=range(1, 257), metavar="MiB")
    args = p.parse_args()
    root = args.images.resolve(strict=True)
    if not root.is_dir() or args.repeat < 1:
        p.error("Expected a directory and a positive repeat count")
    cli = args.cli.resolve(strict=True)
    methods = {"off": (cli, []), "quick": (cli, ["--local-fast"]),
               "full": (cli, ["--local-quality"])}
    if args.atlas:
        methods = {name: (cli, ["--local-quality", *extra]) for name, extra in (
            ("control", []), ("shared", ["--shared-textures"]),
            ("joint", ["--joint-rd"]), ("both", ["--shared-textures", "--joint-rd"]))}
    if args.rgb_textures:
        methods = {"shared": (cli, ["--local-quality", "--shared-textures"]),
                   "rgb": (cli, ["--local-quality", "--rgb-textures"])}
    photo_test = args.photo_rd or args.photo_fast or args.photo_max
    if args.s2_tool and not photo_test:
        p.error("--s2-tool needs --photo-rd, --photo-fast or --photo-max")
    source_test = args.source_textures or args.pixel_source
    if source_test:
        from PIL import Image, ImageChops
        if args.pixel_source and args.min_s2 is not None:
            p.error("--pixel-source does not use --min-s2")
        flags = [] if args.pixel_source else ["--local-quality", "--rgb-textures"]
        methods = {"control": ((args.previous or cli).resolve(strict=True), flags),
                   "source": (cli, [*flags, "--source-textures"])}
    elif photo_test:
        flags = ["--local-quality", "--rgb-textures"]
        control_flags = [*flags, "--photo-rd"] if args.photo_fast or args.photo_max else flags
        photo_flag = "--photo-max" if args.photo_max else ("--photo-fast" if args.photo_fast else "--photo-rd")
        methods = {"control": ((args.previous or cli).resolve(strict=True), control_flags),
                   "photo": (cli, [*flags, photo_flag])}
        s2 = args.s2_tool.resolve(strict=True) if args.s2_tool else None
    elif args.compare_rgb:
        if not args.previous:
            p.error("--compare-rgb requires --previous")
        flags = ["--local-quality", "--rgb-textures"]
        methods = {"previous": (args.previous.resolve(strict=True), flags), "rgb": (cli, flags)}
    elif args.previous:
        flags = ["--local-quality"]
        if args.rgb_textures:
            flags.append("--shared-textures")
        methods["previous"] = args.previous.resolve(strict=True), flags
    files = manifest(root)
    allowed = {".png", ".jpg", ".jpeg", ".jfif"} if photo_test else {".png"}
    if not files or any(path.suffix.lower() not in allowed for path in files):
        p.error("Use a non-empty directory of " + ", ".join(sorted(allowed)) + " files")
    fingerprint = hashlib.sha256()
    for path, value in files.items():
        fingerprint.update(path.as_posix().encode("utf-8") + b"\0" + bytes.fromhex(value))
    result = {"input_sha256": fingerprint.hexdigest(), "files": len(files),
              "source_bytes": sum((root / f).stat().st_size for f in files),
              "quality": args.quality, "min_s2": args.min_s2, "methods": {}}
    options = ["--level", "lossy", "--quality", str(args.quality), "--threads", "2",
               "--memory-mib", "4096", "--no-resume"]
    if args.pixel_source:
        result.update(quality=None, level="pixel")
        options[:4] = ["--level", "pixel", "--speed", "balanced"]
    if args.min_s2 is not None:
        options.extend(["--min-s2", str(args.min_s2)])
    if args.block_mib:
        options.extend(["--block-mib", str(args.block_mib)])
        result["block_mib"] = args.block_mib
    for i in range(args.repeat):
        order = list(methods)
        for name in order[i % len(order):] + order[:i % len(order)]:
            exe, extra = methods[name]
            with tempfile.TemporaryDirectory() as td:
                folder = Path(td).resolve()
                if folder == root or root in folder.parents:
                    p.error("Temporary directory must be outside the input")
                arc, dest = folder / "test.imgp", folder / "restored"
                seconds, log, peak = timed([exe, "compress", root, arc, *options, *extra])
                if b"verify=ok" not in log:
                    raise RuntimeError("Missing archive verification")
                decode, _, decode_peak = timed([exe, "decompress", arc, dest])
                restored = manifest(dest)
                if files.keys() != restored.keys():
                    raise RuntimeError("Output path set mismatch")
                if source_test and i == 0:
                    if name == "control":
                        control = restored
                    exact = 0
                    for path in files:
                        with Image.open(root / path) as a, Image.open(dest / path) as b:
                            if getattr(a, "is_animated", False) or a.mode.startswith("I"):
                                if files[path] != restored[path]:
                                    raise RuntimeError(f"Expected original passthrough for {path}")
                                exact += 1
                                continue
                            if a.size != b.size:
                                raise RuntimeError(f"Dimension mismatch for {path}")
                            diff = ImageChops.difference(a.convert("RGBA"), b.convert("RGBA")).getextrema()
                            same = all(hi == 0 for _, hi in diff)
                            exact += int(same)
                            if diff[3][1] or (not same and (args.pixel_source or restored[path] != control[path])):
                                raise RuntimeError(f"Unexpected pixel change for {path}")
                    result.setdefault("rgba_exact", {})[name] = exact
                if photo_test and i == 0:
                    if name == "control":
                        control = restored
                    else:
                        changed = [k for k in files if restored[k] != control[k]]
                        result["changed_images"] = [k.as_posix() for k in changed]
                    for path in files:
                        if path.suffix.lower() != ".png" and files[path] != restored[path]:
                            raise RuntimeError(f"JPEG reconstruction mismatch for {path}")
                    if s2:
                        scores = {}
                        for path in files:
                            if path.suffix.lower() != ".png":
                                continue
                            score, method = measure_s2(s2, root / path, dest / path)
                            result.setdefault("s2_method", {}).setdefault(name, {})[path.as_posix()] = method
                            if not math.isfinite(score):
                                raise RuntimeError(f"Non-finite file score for {path}")
                            scores[path.as_posix()] = score
                        result.setdefault("s2", {})[name] = scores
                output_digest = hashlib.sha256()
                for path, value in restored.items():
                    output_digest.update(path.as_posix().encode("utf-8") + b"\0" + bytes.fromhex(value))
                entry = result["methods"].setdefault(name, {
                    "cli_sha256": digest(exe), "archive_bytes": arc.stat().st_size,
                    "decoded_sha256": output_digest.hexdigest(),
                    "archive_sha256": digest(arc), "encode_s": [], "decode_s": []})
                if entry["archive_sha256"] != digest(arc):
                    raise RuntimeError(f"Non-deterministic archive for {name}")
                if entry["decoded_sha256"] != output_digest.hexdigest():
                    raise RuntimeError(f"Non-deterministic decode for {name}")
                entry["encode_s"].append(round(seconds, 5))
                entry["decode_s"].append(round(decode, 5))
                if peak is not None:
                    entry.setdefault("encode_peak_bytes", []).append(peak)
                    entry.setdefault("decode_peak_bytes", []).append(decode_peak)
    if files != manifest(root):
        raise RuntimeError("Input changed during benchmark")
    for entry in result["methods"].values():
        for key in ("encode_s", "decode_s", "encode_peak_bytes", "decode_peak_bytes"):
            if key in entry:
                entry["median_" + key] = statistics.median(entry[key])
    if source_test:
        base, new = (result["methods"][k] for k in ("control", "source"))
        new["saved_bytes"] = base["archive_bytes"] - new["archive_bytes"]
        new["saved_percent"] = 100 * new["saved_bytes"] / base["archive_bytes"]
        if not args.previous and new["saved_bytes"] < 0:
            raise RuntimeError("Source trial increased archive size")
    if photo_test:
        result["photo_options"] = {key: methods[key][1] for key in methods}
        base, photo = (result["methods"][k] for k in ("control", "photo"))
        photo["saved_bytes"] = base["archive_bytes"] - photo["archive_bytes"]
        photo["saved_percent"] = 100 * photo["saved_bytes"] / base["archive_bytes"]
        if s2:
            result["s2_tool_sha256"] = digest(s2)
            scores = result["s2"]
            result["s2_regressions"] = [k for k in scores["control"]
                                        if scores["photo"][k] < scores["control"][k]]
    if args.atlas:
        runs = result["methods"]
        for key, ref in (("shared", "control"), ("joint", "control"), ("both", "shared")):
            runs[key]["saved_bytes"] = runs[ref]["archive_bytes"] - runs[key]["archive_bytes"]
            runs[key]["compared_with"] = ref
            runs[key]["same_decoded_pngs"] = runs[ref]["decoded_sha256"] == runs[key]["decoded_sha256"]
        if "previous" in runs:
            result["unchanged_control"] = runs["previous"]["archive_sha256"] == runs["control"]["archive_sha256"]
    if args.rgb_textures or args.compare_rgb:
        runs = result["methods"]
        ref = "previous" if args.compare_rgb else "shared"
        base, rgb = runs[ref], runs["rgb"]
        rgb["compared_with"] = ref
        if not args.compare_rgb and "previous" in runs:
            result["unchanged_control"] = runs["previous"]["archive_sha256"] == base["archive_sha256"]
        rgb["saved_bytes"] = base["archive_bytes"] - rgb["archive_bytes"]
        rgb["saved_percent"] = 100 * rgb["saved_bytes"] / base["archive_bytes"]
        rgb["encode_time_percent_change"] = 100 * (rgb["median_encode_s"] / base["median_encode_s"] - 1)
        rgb["same_decoded_pngs"] = base["decoded_sha256"] == rgb["decoded_sha256"]
        if "median_encode_peak_bytes" in base:
            rgb["peak_bytes_saved"] = base["median_encode_peak_bytes"] - rgb["median_encode_peak_bytes"]
        if (rgb["saved_bytes"] < 0 and not args.compare_rgb) or not rgb["same_decoded_pngs"]:
            raise RuntimeError("RGB trial increased archive size or changed a decoded PNG")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
