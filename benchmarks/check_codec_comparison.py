# SPDX-License-Identifier: Apache-2.0
"""Recompute the published comparison from group records without the private images."""
from pathlib import Path
import json
import math
import re

ROOT = Path(__file__).resolve().parents[1]


def check(ok, label):
    if not ok:
        raise ValueError(label)


def main():
    data = json.loads((ROOT / "benchmarks/codec-comparison.json").read_text("utf-8"))
    detail = json.loads((ROOT / "benchmarks/smart-detail.json").read_text("utf-8"))
    values = {}
    for batch in ("historical", "current"):
        for result in data[batch]:
            level, rows = result["level"], result["rows"]
            names = ["kodak", "heldout"] if level == "lossy" else ["dense", "kodak", "game", "tone"]
            tag = (batch, level, result["codec"], result["quality"])
            check([r["ds"] for r in rows] == names, tag)
            for r in rows:
                item = data["inputs"][r["ds"]]
                check(all(r[key] == item[key] for key in ("src", "n", "manifest")), tag)
                check(r["kind"] == level and r["codec"] == result["codec"], tag)
                if batch == "current" and r["codec"].startswith("MILC"):
                    check(r["cli"] == detail["new_cli"], tag)
                metric = dict(bytes="exact", pixel="rgba", visual="visible", lossy="alpha")[level]
                check(r[metric] == r["n"], tag)
                check(r["size"] > 0 and r["enc"] > 0 and r["dec"] > 0, tag)
            source = sum(r["src"] for r in rows)
            size = sum(r["size"] for r in rows)
            check(source == result["source"] and size == result["size"], tag)
            check(source == (15394305 if level == "lossy" else 6217954), tag)
            check(sum(r["n"] for r in rows) == (24 if level == "lossy" else 635), tag)
            saved = 100 * (1 - size / source)
            check(math.isclose(saved, result["saved_pct"], abs_tol=0.0000051), tag)
            for key in ("enc", "dec"):
                check(math.isclose(sum(r[key] for r in rows), result[key], abs_tol=1e-6), tag)
            fields = [f"{size:,}", f"{result['saved_pct']:.2f}%",
                      f"{result['enc']:.3f}", f"{result['dec']:.3f}"]
            if level == "lossy":
                s2 = sum(r["per"] * r["n"] for r in rows) / sum(r["n"] for r in rows)
                check(math.isclose(s2, result["s2"], abs_tol=0.0000051), tag)
                fields.append(f"{result['s2']:.2f}")
            values[tuple(fields)] = tag
    tables = []
    for name in ("README.md", "README-zh.md"):
        doc = (ROOT / name).read_text("utf-8")
        found = []
        for line in doc.splitlines():
            cols = [v.strip() for v in line.strip("|").split("|")]
            if not (line.startswith("| ") and len(cols) in (5, 6)
                    and re.fullmatch(r"[\d,]+", cols[1]) and cols[2].endswith("%")):
                continue
            tag = values.get(tuple(cols[1:]))
            check(tag, (name, line))
            check((" · current" in cols[0] or " · 本轮" in cols[0]) == (tag[0] == "current"), line)
            found.append((cols[0].split(" · current")[0].split(" · 本轮")[0], tag))
        check(len(found) == 42 and len(set(found)) == 42, name)
        tables.append(found)
        for pair in detail["serial_summary"].values():
            row = " | ".join(("{:,}", "{:.2f}", "{:.2f}")[i].format(pair["full"][key])
                             + " → " + ("{:,}", "{:.2f}", "{:.2f}")[i].format(pair["fast"][key])
                             for i, key in enumerate(("size", "enc", "peak_mib")))
            check(row in doc, (name, row))
    check(tables[0] == tables[1], "The README tables differ")
    print(f"{len(values)} comparisons checked. Both READMEs match all 42 rows and 4 detail trials.")


if __name__ == "__main__":
    main()
