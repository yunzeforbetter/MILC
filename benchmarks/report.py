"""Rebuild or validate the published byte-exact comparison from its raw observations."""
import argparse
from decimal import Decimal
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent / "docs" / "measurements.md"
REAL = ("icons", "game", "silk", "emoji512", "open512")
LABELS = {"zip": "ZIP Deflate 9", "tar-xz": "tar + XZ 9 extreme", "tar-zstd": "tar + Zstd 22",
          "7z-lzma2": "7z LZMA2 固实", "7z-ppmd": "7z PPMd 固实", "fast": "MILC 极速",
          "balanced": "MILC 均衡", "high": "MILC 高压缩", "max": "MILC 极限"}


def render():
    datasets = json.loads((HERE / "results.json").read_text(encoding="utf-8"), parse_float=Decimal)
    data = {d["dataset"]: d for d in datasets}
    if len(data) != len(datasets) or set(data) != {*REAL, "noise"}:
        raise ValueError("Unexpected dataset list")
    methods = {}
    for key, d in data.items():
        rows = {row["method"]: row for row in d["results"]}
        if len(rows) != len(d["results"]) or set(rows) - LABELS.keys():
            raise ValueError("Duplicate or unknown method")
        if not set(list(LABELS)[:7]).issubset(rows) or d["environment"] != data["icons"]["environment"]:
            raise ValueError("Incomplete baseline or mismatched environment")
        if len(bytes.fromhex(d["manifest_sha256"])) != 32 or min(d["files"], d["source_bytes"]) <= 0:
            raise ValueError("Invalid input fingerprint")
        for row in rows.values():
            if row["verified"] is not True or row["archive_bytes"] < 1 or min(row["encode_s"], row["decode_s"]) < 0:
                raise ValueError("Invalid or unverified measurement")
        methods[key] = rows

    lines = ["# 文件字节无损实测明细", "",
             "[测试条件与复现步骤](benchmarks.md) · [原始观测](../benchmarks/results.json)", "",
             "五组分别打包，按字节求和。每行均已独立解包并核对相对路径、长度和 SHA-256。"
             "负值表示归档增大。耗时为单次墙钟秒数。", ""]

    def table(keys):
        source = sum(data[k]["source_bytes"] for k in keys)
        lines.extend(["| 方案 | 归档 B | 节省 | 原始 ÷ 归档 | 压缩 s | 解压 s |",
                      "|---|---:|---:|---:|---:|---:|"])
        for name, label in LABELS.items():
            if not all(name in methods[k] for k in keys):
                continue
            rows = [methods[k][name] for k in keys]
            size = sum(r["archive_bytes"] for r in rows)
            enc = sum(r["encode_s"] for r in rows)
            dec = sum(r["decode_s"] for r in rows)
            lines.append(f"| {label} | {size:,} | {1-size/source:.2%} | {source/size:.3f}× | {enc:.4f} | {dec:.4f} |")
        lines.append("")

    lines.extend([f"## 五组实图合计 · {sum(data[k]['files'] for k in REAL):,} 个文件 · "
                  f"{sum(data[k]['source_bytes'] for k in REAL):,} B", "",
                  "仅汇总完成全部五组的方案。高压缩与极限档见下方已测的单组表。", ""])
    table(REAL)
    for key in (*REAL, "noise"):
        d = data[key]
        lines.extend([f"## {key} · {d['files']:,} 个文件 · {d['source_bytes']:,} B", "",
                      f"输入清单 SHA-256 `{d['manifest_sha256']}`", ""])
        table([key])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        if REPORT.read_text(encoding="utf-8") != render():
            raise SystemExit("Outdated measurements. Run python benchmarks/report.py")
    else:
        REPORT.write_text(render(), encoding="utf-8", newline="\n")
