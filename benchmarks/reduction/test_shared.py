"""Synthetic checks for authenticated compression's cross-group component."""
from compression import zstd
import hashlib
import io
import struct
from pathlib import Path
import random
import sys
import tempfile

import fusion
import shared_groups as shared


def test_reference_archive(rng):
    # Build a pair that shares most of its bytes but cannot be deduplicated.
    first = rng.randbytes(16384)
    second = first[:-1] + bytes([first[-1]^0x73])
    src = first + second
    unique = [(0, len(first)), (len(first), len(second))]
    raw = fusion.compress_part(src, unique, [0])
    order = fusion.ITEM.pack(1, len(second))
    payload = fusion.compress_part(src, unique, [1])
    ref, stats = shared.choose([(payload,order,[0])], src, unique)
    assert stats["prefix_refs"] == 1
    layout = fusion.SPAN.pack(0,len(src),0,0)
    meta = zstd.compress(struct.pack("<I",len(layout)) + layout +
                         fusion.ITEM.pack(0,len(first)) + order)
    header = fusion.HEADER.pack(b"SHARECUT",len(src),hashlib.sha256(src).digest(),2,len(meta))
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        arc = root/"test"
        arc.write_bytes(header+meta+raw+ref)
        assert fusion.recover(arc,root).read_bytes() == src


def test_merged_archive(rng):
    block = rng.randbytes(5 << 20)
    next_block = block[:-1] + bytes([block[-1]^7])
    src = block + next_block
    unique = [(p,32768) for p in range(0,len(src),32768)]
    mid = len(unique)//2
    rows = []
    layout = fusion.SPAN.pack(0,len(src),0,0)
    meta = bytearray(struct.pack("<I",len(layout))+layout)
    for ids in (range(mid),range(mid,mid*2)):
        order = b"".join(fusion.ITEM.pack(i,32768) for i in ids)
        rows.append((fusion.compress_part(src,unique,ids),order,[]))
        meta.extend(order)
    payload, stats = shared.choose(rows,src,unique)
    assert stats["merge_savings"] > 0
    meta = zstd.compress(meta)
    header = fusion.HEADER.pack(b"SHARECUT",len(src),hashlib.sha256(src).digest(),len(unique),len(meta))
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        arc = root/"merged"
        arc.write_bytes(header+meta+payload)
        assert fusion.recover(arc,root).read_bytes() == src


def test(gear):
    rng = random.Random(781)
    test_reference_archive(rng)
    test_merged_archive(rng)
    data = rng.randbytes(16384)
    unique = [(0, len(data))]
    payload = shared.with_prefix(data, [0], data, unique)
    assert len(payload) < 100
    bank = io.BytesIO(data)
    bank.seek(len(data))
    assert shared.restore(payload, unique, bank) == data
    assert bank.tell() == len(data)
    for offsets in ([], [None], [(1, len(data))]):
        try:
            shared.restore(payload, offsets, bank)
        except ValueError:
            pass
        else:
            raise AssertionError("bad reference")
    # An isolated last group cannot merge, so a real dictionary must be used.
    frame = fusion.compress_part(data, unique, [0])
    buf, stats = shared.choose([(frame, fusion.ITEM.pack(0,len(data)), [0])], data, unique)
    assert stats["prefix_refs"] == 1 and len(buf) < len(frame)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        target = root / "source"
        a = rng.randbytes(9 << 20)
        b = bytearray(a)
        b[::4096] = rng.randbytes(len(b[::4096]))
        target.write_bytes(a+b)
        result, stats, _ = fusion.encode(target, root, gear, 2,
            [("",0,0,0,target.stat().st_size)], deep=True, shared=True)
        info = stats["shared"]["headers"]
        assert info["prefix_tried"] and info["selected"] <= info["baseline"]
        restored = fusion.recover(result,root)
        assert fusion.volumes.sha(target) == fusion.volumes.sha(restored)
        print("verified shared groups", info, flush=True)


if __name__ == "__main__":
    test(Path(sys.argv[1]))
