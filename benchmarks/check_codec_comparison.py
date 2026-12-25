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
    archive = (ROOT / "docs/codec-comparison-history.md").read_text("utf-8")
    found = []
    for line in archive.splitlines():
        cells = [v.strip() for v in line.strip("|").split("|")]
        if not (line.startswith("| ") and len(cells) in (5, 6)
                and re.fullmatch(r"[\d,]+", cells[1]) and cells[2].endswith("%")):
            continue
        tag = values.get(tuple(cells[1:]))
        check(tag, line)
        check((" · 12-23" in cells[0]) == (tag[0] == "current"), line)
        found.append(tag)
    check(len(found) == len(set(found)) == 42, "Historical comparison rows")

    current = json.loads((ROOT / "benchmarks/auto-comparison.json").read_text("utf-8"))
    for group, old in data["inputs"].items():
        check(current["inputs"][group] == {k: v for k, v in old.items() if k != "ds"}, group)
    check(set(current["suites"]) == set(METRICS), "Missing or unexpected comparison suite")
    expected = {key: list(table_rows(current, key)) for key in METRICS}
    for name in ("README.md", "README-zh.md"):
        doc = (ROOT / name).read_text("utf-8")
        check(current["commit"][:7] in doc and current["date"] in doc, name)
        for key, rows in expected.items():
            marker = f"<!-- auto:{key} -->\n"
            check(doc.count(marker) == 1, (name, key))
            table = doc.split(marker)[1].lstrip().split("\n\n", 1)[0].splitlines()
            check(table[2:] == rows, (name, key, "README differs from group records"))
        for pair in detail["serial_summary"].values():
            row = " | ".join(("{:,}", "{:.2f}", "{:.2f}")[i].format(pair["full"][key])
                             + " → " + ("{:,}", "{:.2f}", "{:.2f}")[i].format(pair["fast"][key])
                             for i, key in enumerate(("size", "enc", "peak_mib")))
            check(row in doc, (name, row))
    count = sum(len(group) for group in expected.values())
    print(f"Both READMEs match {count} current rows and 4 detail trials. "
          f"Verified {len(found)} archived rows against {len(values)} historical comparisons.")


METRICS = dict(bytes="exact", pixel="rgba", visual="visible", lossy="alpha",
               rgba16="exact", assets="exact")


def table_rows(data, suite):
    """Derive output bytes, savings, total wall seconds and photo scores from group records."""
    table = data["suites"][suite]
    groups = table["groups"]
    if suite in ("bytes", "pixel", "visual"):
        check(groups == ["dense", "kodak", "game", "tone"], suite)
    else:
        check(groups == (["kodak", "heldout"] if suite == "lossy" else [suite]), suite)
    source = sum(data["inputs"][g]["src"] for g in groups)
    check(source > 0 and table["results"], suite)
    for label, rows in table["results"].items():
        tag = (suite, label)
        check([r["ds"] for r in rows] == groups, tag)
        scores = []
        for row in rows:
            n = data["inputs"][row["ds"]]["n"]
            check(row[METRICS[suite]] == n and n > 0, tag)
            check(row["size"] > 0 and all(math.isfinite(row[k]) and row[k] > 0
                                          for k in ("enc", "dec")), tag)
            if suite != "assets":
                check(re.fullmatch("[0-9a-f]{64}", row["archive"]), tag)
            if suite == "lossy":
                check(len(row["s2"]) == n and all(map(math.isfinite, row["s2"])), tag)
                scores.extend(row["s2"])
        size = sum(r["size"] for r in rows)
        savings = 1 - size / source
        fields = [label, f"{size:,}", f"{savings:.5%}" if suite == "rgba16" else f"{savings:.2%}"]
        digits = 4 if suite == "assets" else 3
        fields.extend(f"{sum(r[k] for r in rows):.{digits}f}" for k in ("enc", "dec"))
        if scores:
            fields.extend([f"{sum(scores) / len(scores):.2f}", f"{min(scores):.2f}"])
        yield "| " + " | ".join(fields) + " |"


if __name__ == "__main__":
    main()
