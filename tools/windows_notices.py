"""Collect notices for locked Windows binaries. Run from the repository after cargo build."""
from pathlib import Path
import json
import re
import subprocess

repo = Path(__file__).resolve().parents[1]
target = "x86_64-pc-windows-msvc"
flags = ["--offline", "--locked", "--features", "native-codecs"]
def cargo(*args):
    return subprocess.check_output(["cargo", *args, *flags], cwd=repo).decode("utf-8")

packages = json.loads(cargo("metadata", "--format-version", "1", "--filter-platform", target))["packages"]
index = {(p["name"],p["version"]):p for p in packages}
tree = cargo("tree", "--edges", "normal", "--target", target, "--prefix", "none", "--format", "{p}")
deps = set()
for line in tree.splitlines():
    name,version,*_ = line.split()
    if name!="milc":
        deps.add((name,version.removeprefix("v")))
texts = {}
rows = []
def read(path):
    return path.read_text(encoding="utf-8-sig").strip()
def add(text):
    return texts.setdefault(text,len(texts)+1)
apache=add(read(repo/"LICENSE"))
native=read(repo/"docs/NATIVE-LICENSES.txt")
def font_copyright(path):
    """Read name ID 0 directly from a bundled TrueType font."""
    data = path.read_bytes()
    def number(pos, size=2):
        return int.from_bytes(data[pos:pos+size], "big")
    offset = next(number(i+8,4) for i in range(12,12+16*number(4),16) if data[i:i+4]==b"name")
    strings = offset + number(offset+4)
    rights = set()
    for i in range(offset+6,offset+6+12*number(offset+2),12):
        if number(i+6)==0:
            start = strings + number(i+10)
            raw = data[start:start+number(i+8)]
            text = raw.decode("utf-16-be" if number(i) in (0,3) else "mac_roman")
            if text.strip():
                rights.add(text.strip())
    if not rights and path.name == "emoji-icon-font.ttf":
        return path.name+" — see emoji-icon-font-mit-license.txt below"
    if not rights:
        raise ValueError(f"Check copyright of {path.name}")
    return path.name+"\n"+"\n".join(sorted(rights))

def registry(name,version):
    return Path(index[name,version]["manifest_path"]).parent
for name in ("COPYING", "PATENTS"):
    if read(repo / "third_party" / "libwebp" / name) not in native:
        raise ValueError(f"Update libwebp {name} in NATIVE-LICENSES.txt")

for key in sorted(deps):
    name,version=key
    meta=index[key]
    lic=meta["license"]
    root=registry(*key)
    notices=[]
    if "Apache-2.0" in lic:
        notices.append(apache)
    for path in sorted(root.iterdir()):
        if path.is_file() and re.match(r"(?i)^(license|licence|copying|notice|copyright|unlicense|authors)",path.name):
            notices.append(add(read(path)))
    if name=="clipboard-win" and lic=="BSL-1.0":
        notices.append(add(read(registry("error-code","3.4.0")/"LICENSE")))
    if name=="epaint_default_fonts":
        for path in sorted((root/"fonts").glob("*.ttf")):
            notices.append(add(font_copyright(path)))
        fonts=sorted((root/"fonts").glob("*.txt"))
        assert len(fonts)==4
        for path in fonts:
            notices.append(add(path.name+"\n\n"+read(path)))
    if name=="lzma-sys":
        notices.append(add("XZ Utils (liblzma only)\n"+read(root/"xz-5.2/COPYING")))
    if not notices:
        raise ValueError(f"No notice for {name} {version}")
    rows.append(f"{name} {version} | {lic} | "+", ".join(map(str,sorted(set(notices)))))
out = ["MILC — Windows x64 Rust dependencies", "",
    "Cargo.lock, normal dependency graph including proc macros.",
    "Entries list the published license expression and the corresponding text numbers.",
    "For dual-licensed crates with no bundled license file, the Apache-2.0 option is used.",
    "See NATIVE-LICENSES.txt for native libraries, including libwebp and the optional photo codecs.",
    "","Crate | SPDX expression | Notices",*rows,""]
for text,n in texts.items():
    out.extend([f"==== {n} ====", "",text, ""])
(repo/"docs/WINDOWS-NOTICES.txt").write_text("\n".join(out),encoding="utf-8",newline="\n")
print(f"{len(deps)} dependencies, {len(texts)} notice texts")
