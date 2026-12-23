"""Exercise the complete maximum + sharing path across physical block boundaries."""
import argparse
import json
import random
import subprocess
import tempfile
from pathlib import Path

from check_archives import check
from compare import sha
from shared_bases import run


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("exe", type=Path)
    ap.add_argument("source", type=Path, help="A directory with at least 48 distinct PNGs")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    exe = args.exe.resolve()
    sample = sorted(args.source.glob("*.png"))[:48]
    if len(sample) != 48:
        ap.error("need 48 PNGs")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src = root / "inputs"
        rng = random.Random(183)
        for block in range(3):
            folder = src / f"图集-{block}"
            folder.mkdir(parents=True)
            for i, path in enumerate(sample[16 * block:16 * (block + 1)]):
                (folder / f"{i:02}.png").write_bytes(path.read_bytes())
            (folder / "opaque.bin").write_bytes(rng.randbytes(710000))
            (folder / "copy.png").write_bytes(sample[0].read_bytes())
        (src / "empty").touch()
        arc = root / "blocks.imgp"
        _, log = run(exe, "compress", src, arc, "--level", "bytes", "--speed", "max",
                     "--threads", "2", "--block-mib", "1", "--memory-mib", "2048",
                     "--shared-bases", "--no-resume")
        data = arc.read_bytes()
        choices = [s for s in log.splitlines() if "极限择优" in s]
        if not data.startswith(b"MILC3") or len(choices) < 2:
            raise RuntimeError("multi-block candidate comparison did not run twice")
        report = check(exe, arc, src)
        report.update(executable_sha256=sha(exe), choices=choices,
                      archive_bytes=len(data), rejected=[])
        bad = bytearray(data)
        bad[100] ^= 1
        for name, content in [("changed", bad), ("truncated", data[:-1])]:
            broken = root / f"{name}.imgp"
            broken.write_bytes(content)
            proc = subprocess.run([exe, "decompress", broken, root / name], capture_output=True)
            if not proc.returncode or b"panicked" in proc.stderr:
                raise ValueError(f"unexpected result for {name}")
            report["rejected"].append(name)
        print(json.dumps(report, ensure_ascii=False))
        if args.json:
            with args.json.open("x", encoding="utf-8") as out:
                json.dump(report, out, ensure_ascii=False, indent=2)
                out.write("\n")


if __name__ == "__main__":
    main()
