"""Fixed convolutional / maxout network for 28x28 KMNIST. NumPy only."""
from __future__ import annotations

import argparse
import csv
import gzip
import math
import os
from pathlib import Path
import struct

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np

KANA = "おきすつなはまやれを"
PARAMS = Path(__file__).with_name("strokes.txt")
F = np.float32

# (x', y') = A (x, y) about the centre. One shared bank for every glyph.
AFFINE = np.array([
    [1, 0, 0, 1],
    [1, .19, 0, 1], [1, -.19, 0, 1],
    [1, 0, .17, 1], [1, 0, -.17, 1],
    [.98, -.16, .16, .98], [.98, .16, -.16, .98],
    [.81, 0, 0, 1.04], [1.10, 0, 0, .82],
    [1.17, .10, 0, .98], [1.17, -.10, 0, .98],
    [.91, .14, 0, .91], [.91, -.14, 0, .91],
], dtype=F).reshape(-1, 2, 2)
RADII = np.array([.78, 1.42, 2.15], dtype=F)
N_VIEWS = len(AFFINE) * len(RADII)
AXIS = np.arange(32, dtype=F) - 15.5


def glyphs():
    label = None
    for row in PARAMS.read_text(encoding="utf-8-sig").splitlines():
        row = row.strip()
        if not row or row.startswith("#"):
            continue
        if row.startswith("["):
            label = int(row[1])
            if row != f"[{label} {KANA[label]}]":
                raise ValueError(row)
            continue
        rare = row.startswith("~")
        paths = []
        for stroke in row.removeprefix("~").split("/"):
            points = []
            for token in stroke.split():
                if len(token) != 4 or not token.isdecimal():
                    raise ValueError(row)
                points.append((int(token[:2]), int(token[2:])))
            if len(points) < 2 or np.max(points) > 27 or label is None:
                raise ValueError(row)
            paths.append(np.array(points, dtype=F) - 13.5)
        yield label, paths, (-.016 if rare else 0.)


def draw(paths):
    """Analytic stroke masks. No external font, image or sample lookup."""
    u = np.concatenate([p[:-1] for p in paths])
    v = np.concatenate([p[1:] for p in paths])
    ends = np.stack((u, v), axis=0)
    # [transform, endpoint, segment, xy]
    ends = np.einsum("tij,esj->tesi", AFFINE, ends)
    lo = ends.min(axis=(1, 2), keepdims=True)
    hi = ends.max(axis=(1, 2), keepdims=True)
    ends -= .6 * (lo + hi) / 2
    # Keep large transforms within the frame, without expanding small ones.
    ends *= np.minimum(1., 13. / np.maximum(1., np.abs(ends).max(axis=(1, 2, 3), keepdims=True)))
    start = ends[:, 0]
    delta = ends[:, 1] - start
    axis = AXIS[2:-2]
    x = axis[None, None, None, :] - start[:, :, 0, None, None]
    y = axis[None, None, :, None] - start[:, :, 1, None, None]
    dx = delta[:, :, 0, None, None]
    dy = delta[:, :, 1, None, None]
    t = np.clip((x*dx + y*dy) / np.maximum(dx*dx + dy*dy, 1.e-6), 0., 1.)
    dist = np.sqrt(((x - dx*t)**2 + (y - dy*t)**2).min(axis=1))
    masks = np.clip(.5 + (RADII[None, :, None, None] - dist[:, None]) / 1.25, 0., 1.)
    return masks.reshape(-1, 28, 28)


def smooth(x):
    # Separable binomial convolution with zero boundary conditions.
    p = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    h = (p[:, :, :-2] + 2*p[:, :, 1:-1] + p[:, :, 2:]) * .25
    return (h[:, :-2] + 2*h[:, 1:-1] + h[:, 2:]) * .25


def channels(x):
    ink = smooth(np.pad(x, ((0, 0), (2, 2), (2, 2))))
    p = np.pad(ink, ((0, 0), (1, 1), (1, 1)))
    gx = p[:, 1:-1, 2:] - p[:, 1:-1, :-2]
    gy = p[:, 2:, 1:-1] - p[:, :-2, 1:-1]
    mag = np.sqrt(gx*gx + gy*gy + 1.e-8)
    # Steer the two derivative kernels, inhibit weakly aligned edges, then ReLU.
    maps = []
    for k in range(8):
        theta = k * math.pi / 4
        z = math.cos(theta)*gx + math.sin(theta)*gy
        a = np.maximum(z - .58*mag, 0.)
        maps.append(a * np.sqrt(a / mag))
    return ink, np.stack([*maps, ink], axis=1)


def positions(mass):
    # Per-image spatial pooling. The two grids retain different amounts of
    # absolute position, aspect ratio and spacing. No batch statistics.
    p = mass / np.maximum(mass.sum(axis=1, keepdims=True), 1.e-6)
    mu = (p * AXIS).sum(axis=1, keepdims=True)
    native = (AXIS - .60*mu) / 31.
    spread = np.sqrt((p * (AXIS - mu)**2).sum(axis=1, keepdims=True) + 1.)
    standard = (AXIS - mu) / np.clip(4.7*spread, 16., 38.)
    rank = np.cumsum(p, axis=1) - .5*p - .5
    return native, .18*native + .35*standard + .47*rank


def pooling_matrix(pos, n, width):
    centres = np.arange(n, dtype=F) - (n-1)*.5
    d = (pos[:, None, :]*n - centres[None, :, None]) / width
    return np.exp(-.5*d*d)


def unit(x):
    x = x.reshape(len(x), -1)
    return x / np.maximum(np.sqrt((x*x).sum(axis=1, keepdims=True)), 1.e-7)


def features(x):
    """Shared fixed CNN. Input floats in [0,1], output a unit vector per glyph."""
    ink, maps = channels(x)
    xs = positions(ink.sum(axis=1))
    ys = positions(ink.sum(axis=2))
    out = []
    for grid, n, width, weight in ((0, 6, .66, .40), (1, 6, .64, .43), (1, 4, .64, .17)):
        px = pooling_matrix(xs[grid], n, width)
        py = pooling_matrix(ys[grid], n, width)
        pooled = (py[:, None] @ maps) @ px[:, None].swapaxes(-1, -2)
        signed = pooled[:, :8]
        axial = signed[:, :4] + signed[:, 4:]
        for layer, mix in ((signed, .56), (axial, .30), (pooled[:, 8:], .14)):
            out.append(math.sqrt(weight*mix) * unit(layer ** .66))
    return np.ascontiguousarray(np.concatenate(out, axis=1), dtype=F)


class ManualNet:
    def __init__(self):
        # Analytic construction of the dense layer from handwritten parameters.
        labels, biases, weights, buf = [], [], [], []
        for label, paths, bias in glyphs():
            labels.append(label)
            biases.append(bias)
            buf.append(draw(paths))
            if len(buf) == 4:
                weights.append(features(np.concatenate(buf)))
                buf.clear()
        if buf:
            weights.append(features(np.concatenate(buf)))
        self.weights = np.concatenate(weights)
        self.bias = np.array(biases, dtype=F)
        self.groups = [np.flatnonzero(np.array(labels) == i) for i in range(10)]
        if any(len(group) < 3 for group in self.groups):
            raise ValueError("Incomplete glyph bank")
        self.weights.flags.writeable = False
        self.bias.flags.writeable = False

    def scores(self, images):
        """Input uint8 [N,28,28]. Return ten similarity scores, not probabilities."""
        images = np.asarray(images)
        if images.dtype != np.uint8 or images.ndim != 3 or images.shape[1:] != (28, 28):
            raise ValueError("Expected uint8 images with shape (N,28,28)")
        scores = np.empty((len(images), 10), dtype=F)
        for i in range(0, len(images), 128):
            x = images[i:i+128].astype(F) / 255.
            response = features(x) @ self.weights.T
            best = response.reshape(len(x), len(self.bias), N_VIEWS).max(axis=2) + self.bias
            for k, group in enumerate(self.groups):
                top = np.sort(best[:, group], axis=1)[:, -3:]
                scores[i:i+len(x), k] = .65*top[:, 2] + .23*top[:, 1] + .12*top[:, 0]
        return scores

    def predict(self, images):
        return self.scores(images).argmax(axis=1)


def read_idx(path, labels=False):
    path = Path(path)
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rb") as f:
        magic, size = struct.unpack(">II", f.read(8))
        if magic != (2049 if labels else 2051) or not size:
            raise ValueError(f"Invalid IDX header in {path}")
        if not labels and struct.unpack(">II", f.read(8)) != (28, 28):
            raise ValueError("Expected 28x28 pixels")
        data = np.frombuffer(f.read(), dtype=np.uint8)
    if labels and np.any(data > 9):
        raise ValueError("Invalid label")
    return data.reshape((size,) if labels else (size, 28, 28))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="IDX3 ubyte or gzip")
    parser.add_argument("--labels", type=Path, help="Optional IDX1 for scoring only")
    parser.add_argument("--out", type=Path, help="New CSV file for predictions")
    args = parser.parse_args()
    images = read_idx(args.images)
    pred = ManualNet().predict(images)
    print(f"Predictions: {len(pred)}")
    if args.out:
        with args.out.open("x", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["index", "prediction", "kana"])
            writer.writerows((i, int(k), KANA[k]) for i, k in enumerate(pred))
    elif args.labels is None:
        print(*pred)
    if args.labels:
        truth = read_idx(args.labels, labels=True)
        if truth.shape != pred.shape:
            raise ValueError("Image and label counts differ")
        correct = int((pred == truth).sum())
        print(f"Accuracy: {correct}/{len(pred)} = {correct/len(pred):.4%}")
        cm = np.bincount(10*truth.astype(np.int64) + pred, minlength=100).reshape(10, 10)
        print("Rows: true labels 0-9. Columns: predictions 0-9.")
        print(cm)


if __name__ == "__main__":
    main()
