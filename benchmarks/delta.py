"""Benchmark a MILC binary against the fixed real-image manifests."""
import argparse
import json
import os
import tempfile
from pathlib import Path
from compare import manifest, fingerprint, sha
from check_archives import equal_bytes
from shared_bases import run


def measure(exe, name, folder, expected, store, gpu=False, speed="balanced", shared=True,
            *, threads=1, verify=False):
    files = manifest(folder)
    digest = fingerprint(files)
    if expected.get(name, digest) != digest:
        raise ValueError(f"unexpected input manifest for {name}")
    with tempfile.TemporaryDirectory() as tmp:
        arc = (store or Path(tmp)) / f"{name}.imgp"
        out = Path(tmp) / "out"
        if arc.exists():
            raise FileExistsError(arc)
        enc, log = run(exe, "compress", folder, arc, "--level", "bytes", "--speed", speed,
                       *(["--shared-bases"] if shared else []), "--threads", str(threads), "--memory-mib", "2048",
                       "--no-resume", *([] if verify else ["--no-verify"]), *(["--gpu"] if gpu else []))
        dec, _ = run(exe, "decompress", arc, out)
        if manifest(out) != files:
            raise ValueError(f"file mismatch in {name}")
        for rel in files:
            if not equal_bytes(folder / rel, out / rel):
                raise ValueError(f"Byte mismatch in {name}, {rel}")
        return dict(dataset=name, byte_equal=True, archive_sha256=sha(arc), files=len(files), source_bytes=sum(n for n, _ in files.values()),
                    manifest_sha256=digest, archive_bytes=arc.stat().st_size, encode_s=enc,
                    decode_s=dec, verified=True, diagnostics=[line.strip() for line in log.splitlines()
                    if any(word in line for word in ("共享基础图", "跨图增量", "图块差分", "TGA 分离", "结构共享", "设备匹配", "PNG 联合", "极限择优", "索引 PNG", "纹理预测", "门控网络", "多尺度网络"))])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exe", type=Path)
    ap.add_argument("groups", nargs="+", help="name=directory")
    ap.add_argument("--keep", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--speed", choices=("balanced", "max"), default="balanced")
    ap.add_argument("--without-sharing", action="store_true", help="Measure the ordinary profile")
    ap.add_argument("--gpu", action="store_true", help="Request CUDA feature distances")
    ap.add_argument("--multiscale", choices=("off", "local", "shared"),
                    help="Override the max-mode multiscale model for reproducible ablations")
    args = ap.parse_args()
    if args.multiscale:
        if args.speed != "max":
            ap.error("--multiscale requires --speed max")
        os.environ["MILC_MULTISCALE"] = args.multiscale
    expected = {r["dataset"]: r["manifest_sha256"] for r in
                json.loads(Path(__file__).with_name("results.json").read_text(encoding="utf-8"))}
    if args.keep:
        args.keep.mkdir(parents=True, exist_ok=False)
    rows = []
    for item in args.groups:
        name, folder = item.split("=", 1)
        if not name.replace("-", "").isalnum():
            ap.error("invalid group name")
        rows.append(measure(args.exe.resolve(), name, Path(folder), expected, args.keep, args.gpu, args.speed, not args.without_sharing))
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    if args.json:
        with args.json.open("x", encoding="utf-8") as f:
            json.dump(dict(executable_sha256=sha(args.exe), speed=args.speed, shared_bases=not args.without_sharing,
                           requested_multiscale=os.environ.get("MILC_MULTISCALE", "default"), groups=rows), f, indent=2, ensure_ascii=False)
            f.write("\n")
