"""Offline test-only entry point. No changes to the frozen experiment."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import PIL
import torch

from evaluate import ROOT, RAW, check_freeze, read_idx, sha, metrics
from network import KannadaNet


@torch.inference_mode()
def run(dest):
    check_freeze()
    previous = json.loads((ROOT / "metrics.json").read_text(encoding="utf8"))
    torch.set_num_threads(6)
    t0 = perf_counter()
    model = KannadaNet().eval()
    init_seconds = perf_counter() - t0
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        digest.update(key.encode("ascii"))
        digest.update(value.contiguous().numpy().tobytes())
    if digest.hexdigest() != previous["fixed_state_sha256"]:
        raise RuntimeError("Different model state. Inference aborted.")
    xf = ROOT / "test" / "X_kannada_MNIST_test-idx3-ubyte"
    x = read_idx(xf, (2051, 10000, 28, 28))
    dest.mkdir(parents=True, exist_ok=False)
    print("Verified model", digest.hexdigest(), flush=True)
    batches = torch.from_numpy(x).split(250)
    t0 = perf_counter()
    scores = torch.cat([model(b) for b in batches]).numpy()
    seconds = perf_counter() - t0
    assert scores.shape == (10000, 10) and np.isfinite(scores).all()
    order = np.argsort(-scores, axis=1, kind="stable")
    csv_path = dest / "predictions.csv"
    with csv_path.open("w", newline="", encoding="ascii") as stream:
        w = csv.writer(stream)
        w.writerow(["index", "prediction", "second", "margin"] + [f"s{i}" for i in range(10)])
        for i, (row, ranks) in enumerate(zip(scores, order)):
            a, b = ranks[:2]
            w.writerow([i, a, b, float(row[a])-float(row[b]), *map(float, row)])
    csv_hash = sha(csv_path)
    print("Saved predictions", csv_hash, flush=True)

    # Only now read the test labels and the raw reference images.
    yf = ROOT / "test" / "y_kannada_MNIST_test-idx1-ubyte"
    y = read_idx(yf, (2049, 10000))
    assert y.max() <= 9
    pred = np.loadtxt(csv_path, skiprows=1, delimiter=",", dtype=int, usecols=1)
    assert np.array_equal(scores.argmax(1), pred)
    stats = metrics(y, pred)
    cm = np.array(stats["confusion"])
    tp, support, totals = cm.diagonal(), cm.sum(1), cm.sum(0)
    precision = tp / np.maximum(1, totals)
    recall = tp / support
    f1 = 2*tp / (support + totals)
    stats.update(precision=precision.tolist(), f1=f1.tolist(), support=support.tolist(),
                 predicted=totals.tolist(), macro_f1=float(f1.mean()),
                 macro_precision=float(precision.mean()), macro_recall=float(recall.mean()),
                 top2_correct=int(((order[:, :2] == y[:, None]).any(1)).sum()))
    raw_path = RAW / "X_kannada_MNIST_train-idx3-ubyte"
    assert sha(raw_path) == previous["images_sha256"]
    raw = read_idx(raw_path, (2051, 60000, 28, 28))
    raw_keys = {img.tobytes() for img in raw}
    keys = [img.tobytes() for img in x]
    overlap = [i for i, k in enumerate(keys) if k in raw_keys]
    with (dest / "errors.csv").open("w", newline="", encoding="ascii") as stream:
        w = csv.writer(stream)
        w.writerow(["index", "label", "prediction", "second", "true_rank", "margin"])
        for i in np.flatnonzero(pred != y):
            a, b = order[i, :2]
            rank = 1 + int(np.flatnonzero(order[i] == y[i])[0])
            w.writerow([i, y[i], a, b, rank, float(scores[i, a])-float(scores[i, b])])
    check_freeze()
    assert sha(csv_path) == csv_hash
    audit = dict(fixed_state_sha256=digest.hexdigest(), predictions_sha256=csv_hash,
                 images_sha256=sha(xf), labels_sha256=sha(yf), errors_sha256=sha(dest/"errors.csv"),
                 runner_sha256=sha(Path(__file__)), overlap_indices=overlap,
                 distinct_test=len(set(keys)), distinct_raw=len(raw_keys),
                 empty_images=int((x.max((1, 2)) == 0).sum()),
                 trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                 buffers={k:list(t.shape) for k,t in model.named_buffers()},
                 fixed_values=sum(t.numel() for t in model.buffers()),
                 state_bytes=sum(t.numel()*t.element_size() for t in model.buffers()),
                 init_seconds=init_seconds, forward_seconds=seconds, threads=torch.get_num_threads(),
                 batch_size=250, versions=[platform.python_version(),torch.__version__,
                                           np.__version__,PIL.__version__], test=stats)
    (dest / "metrics.json").write_text(json.dumps(audit, indent=2), encoding="utf8")
    print(cm)
    print({k:v for k,v in audit.items() if k not in ("test", "overlap_indices")})
    print("Exact matches in raw", len(overlap))
    print({k:v for k,v in stats.items() if k!="confusion"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "test_results")
    run(parser.parse_args().out)
