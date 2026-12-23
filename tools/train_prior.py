"""Fit a small conditional Laplace prior. Training only, never needed for decoding.

Use an independent RGB image directory. The fitted blob is part of the
bitstream definition. Never replace a shipped model under the same stream tag.
"""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, __version__ as pil_version


def digest(b):
    return hashlib.sha256(b).hexdigest()


def identity(path):
    with Image.open(path) as im:
        return digest(path.read_bytes()), digest(im.convert("RGB").tobytes())


def images(root):
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))


def samples(rgb, rng, count):
    g = rgb[:, :, 1]
    y = rng.integers(2, g.shape[0], count)
    x = rng.integers(2, g.shape[1] - 2, count)
    k = rng.integers(0, 3, count)
    chroma = k != 1

    def plane(dx, dy):
        return rgb[y + dy, x + dx, k] - chroma * g[y + dy, x + dx]

    w, n, nw = plane(-1, 0), plane(0, -1), plane(-1, -1)
    a = np.clip(w + n - nw, np.minimum(w, n), np.maximum(w, n))
    patch = [w, n, nw, plane(1, -1), plane(-2, 0), plane(0, -2),
             plane(-2, -1), plane(-1, -2), plane(1, -2), plane(2, -1)]
    activity = sum(abs(v - a) for v in patch[:6])
    scale = np.minimum(128, 2 + activity // 6)
    features = [(v - a) * 32 // scale for v in patch]
    for dx, dy in [(-1, 0), (0, -1), (-1, -1), (1, -1)]:
        features.append(chroma * (g[y + dy, x + dx] - g[y, x]) * 32 // scale)
    features.extend([np.floor(np.log2(scale)) * 12 - 36, (k - 1) * 32])
    inputs = np.clip(np.stack(features, axis=1), -127, 127)
    return np.column_stack((inputs / 32, (plane(0, 0) - a) / scale, 0.35 / scale)).astype("f")


def fit(data, rng, epochs):
    params = []
    for i, o in [(16, 32), (32, 32), (32, 2)]:
        params.extend([rng.normal(0, 0.18, size=(i, o)).astype("f"), np.zeros(o, "f")])
    m = [np.zeros_like(a) for a in params]
    v = [np.zeros_like(a) for a in params]
    step = 0
    for ep in range(epochs):
        rng.shuffle(data, axis=0)
        lr = 0.003 * (1 - 0.95 * ep / epochs)
        quantize = ep >= epochs - 3
        for start in range(0, len(data), 1024):
            batch = data[start:start + 1024]
            z = [batch[:, :16]]
            weights = []
            for j in (0, 2, 4):
                w, b = params[j:j + 2]
                if quantize:
                    w = np.rint(w * 64) / 64
                    b = np.rint(b * 2048) / 2048
                weights.append(w)
                u = z[-1] @ w + b
                if quantize:
                    u = np.floor(u * 32 + 0.5) / 32
                z.append(np.clip(u, 0, 127 / 32) if j < 4 else u)
            mean, log_scale = z[-1].T
            diff = mean - batch[:, 16]
            radius = np.hypot(diff, batch[:, 17])
            inv = np.exp(-np.clip(log_scale, -3, 3))
            # Smoothed Laplace negative log likelihood, straight-through rounding.
            grad = np.stack((diff * inv / radius, 1 - radius * inv), axis=1)
            grad = np.clip(grad, -16, 16) / len(batch)
            step += 1
            for layer in (2, 1, 0):
                x = z[layer]
                grads = [x.T @ grad, grad.sum(axis=0)]
                if layer:
                    grad = (grad @ weights[layer].T) * ((x > 0) & (x < 127 / 32))
                for j, delta in enumerate(grads, 2 * layer):
                    m[j] = 0.9 * m[j] + 0.1 * delta
                    v[j] = 0.999 * v[j] + 0.001 * delta ** 2
                    params[j] -= lr * (m[j] / (1 - 0.9 ** step)) / (
                        np.sqrt(v[j] / (1 - 0.999 ** step)) + 1e-7)
                    np.clip(params[j], -1.98, 1.98, out=params[j])
        print(f"epoch {ep+1}/{epochs}", flush=True)
    return b"".join(np.rint(a.T * (64 if j % 2 == 0 else 2048)).astype(
        "i1" if j % 2 == 0 else "<i4").tobytes() for j, a in enumerate(params))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--exclude", type=Path, action="append", default=[])
    args = p.parse_args()
    if args.output.exists():
        p.error("select a new output path to avoid changing an existing decoder")
    rng = np.random.default_rng(49157)
    blocked = {h for folder in args.exclude for path in images(folder) for h in identity(path)}
    seen, inputs, sources = set(), [], []
    for path in images(args.train):
        raw, rgb = identity(path)
        if {raw, rgb} & blocked:
            p.error("training/evaluation overlap: " + str(path))
        if rgb in seen:
            continue
        seen.add(rgb)
        with Image.open(path) as im:
            orig = im.convert("RGB")
        if min(orig.size) < 32:
            continue
        sources.append(dict(file_sha256=raw, rgb_sha256=rgb, size=orig.size))
        for factor in (1, 2, 3, 4):
            im = orig if factor == 1 else orig.resize(
                tuple(v // factor for v in orig.size), Image.Resampling.LANCZOS)
            a = np.array(im, dtype=np.int32)
            if factor == 3:
                a = np.clip(a + np.rint(rng.normal(0, 2, a.shape)).astype("i"), 0, 255)
            inputs.append(samples(a, rng, 16000))
    data = np.concatenate(inputs)
    blob = fit(data, rng, 12)
    assert len(blob) == 1864
    args.output.write_bytes(blob)
    meta = dict(numpy=np.__version__, pillow=pil_version, images=len(sources), samples=len(data),
                excluded_unique_digests=len(blocked), model_bytes=len(blob), sha256=digest(blob),
                sources=sources)
    args.output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    print(len(sources), len(data), digest(blob))


if __name__ == "__main__":
    main()
