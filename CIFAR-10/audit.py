"""Recompute validation metrics from saved predictions without model inference."""

import csv
import hashlib
import re
from pathlib import Path

import numpy as np

from evaluate import BatchReader, unpack


def read(path):
    with Path(path).open("rb") as stream:
        return BatchReader(stream, encoding="bytes").load()


def audit():
    for path, digest in {
        "model.py": "76815f9d56451ba3a3a0acc69ad51379087ae7c05b87871a0f2756e837ef2426",
        "evaluate.py": "bb39e22428ac3e624fc8fb8559cb38c3a666699962f1acb77cf51b14319e9f29",
        "CIFAR-10-test/test_batch": "f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831",
        "predictions.csv": "7f7df4bcedeb20b9789c81a34c70a174cd801006df4b3bc9f618aa9a6bec75a5",
    }.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {path}")
    batch = read("CIFAR-10-test/test_batch")
    names = [s.decode() for s in read("CIFAR-10/batches.meta")[b"label_names"]]
    y = np.asarray(batch[b"labels"])
    with open("predictions.csv", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    p = np.array([int(row["prediction"]) for row in rows])
    cm = np.zeros((10, 10), dtype=int)
    if len(rows) != len(y) or len(y) != 10000:
        raise ValueError("Unexpected row count")
    for i, row in enumerate(rows):
        if (int(row["index"]) != i or not 0 <= p[i] < 10 or not 0 <= y[i] < 10
                or row["class_name"] != names[p[i]]):
            raise ValueError(f"Invalid row {i}")
        cm[y[i], p[i]] += 1
    raw = Path("validation.log").read_bytes()
    log = raw.decode("utf-16" if raw.startswith(b"\xff\xfe") else "utf-8-sig")
    numbers = [int(x) for x in re.findall(r"\d+", log.split("[[")[1])]
    if not np.array_equal(cm.ravel(), numbers) or f"Accuracy {cm.trace()/cm.sum():.2%}" not in log:
        raise ValueError("Metrics disagree with original log")
    return names, cm, y, p, unpack(batch)


if __name__ == "__main__":
    names, cm, y, p, images = audit()
    t, n, h = cm.sum(1), cm.sum(0), cm.diagonal()
    scores = np.array([h/n, h/t, 2*h/(n+t)])
    print("class / true / predicted / correct / precision / recall / F1")
    for i, name in enumerate(names):
        print(name, t[i], n[i], h[i], *(f"{s:.2%}" for s in scores[:, i]))
    print("macro", *(f"{s:.2%}" for s in scores.mean(1)))
    print("correct", h.sum(), "errors", cm.sum()-h.sum())
    for g in ([0, 1, 8, 9], [2, 3, 4, 5, 6, 7]):
        print("group", g, "correct", h[g].sum(), "same group", cm[np.ix_(g, g)].sum())
    pairs = sorted([(int(cm[i, j]+cm[j, i]), names[i], names[j])
                    for i in range(10) for j in range(i)], reverse=True)
    print("top bidirectional errors", pairs[:5])
    print("top 3 share of errors", f"{sum(v for v, _, _ in pairs[:3])/(cm.sum()-h.sum()):.2%}")
    r, g, b = images.transpose(3, 0, 1, 2).astype(np.float32)
    v = .30*r + .60*g + .10*b
    level = v.mean((1, 2))
    center = v[:, 7:23, 9:23].mean((1, 2))
    sides = .5*(v[:, 7:23, :5].mean((1, 2)) + v[:, 7:23, -5:].mean((1, 2)))
    print("median brightness differences by true / predicted class")
    for i, j, signal in [(1, 9, v[:, :6].mean((1, 2))-level),
                         (0, 8, v[:, 28:].mean((1, 2))-level),
                         (3, 5, center-sides)]:
        for m, q in [(i, i), (i, j), (j, i), (j, j)]:
            print(names[m], names[q], f"{np.median(signal[(p == q) & (y == m)]):+.1f}")
