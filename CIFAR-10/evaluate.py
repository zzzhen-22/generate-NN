"""Offline evaluation of the frozen model on one CIFAR-10 Python batch."""

import argparse
import csv
import hashlib
import pickle
from pathlib import Path

import numpy as np


MODEL_SHA256 = "76815f9d56451ba3a3a0acc69ad51379087ae7c05b87871a0f2756e837ef2426"


class BatchReader(pickle.Unpickler):
    """Restrict global references to the three used in CIFAR Python batches."""

    def find_class(self, module, name):
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name == "_reconstruct":
            return np._core.multiarray._reconstruct
        raise pickle.UnpicklingError(f"Unexpected reference {module}.{name}")


def unpack(batch):
    data = np.asarray(batch.get(b"data", batch.get("data")))
    if data.dtype != np.uint8 or data.ndim != 2 or data.shape[1] != 3072 or not len(data):
        raise ValueError("Expected a nonempty CIFAR uint8 array with 3072 columns")
    return data.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"))
    args = parser.parse_args()
    source = Path(__file__).with_name("model.py")
    if hashlib.sha256(source.read_bytes()).hexdigest() != MODEL_SHA256:
        raise SystemExit("model.py SHA-256 mismatch")
    import model

    with args.batch.open("rb") as stream:
        batch = BatchReader(stream, encoding="bytes").load()
    images = unpack(batch)
    pred = np.concatenate([model.predict(images[i:i+256])
                           for i in range(0, len(images), 256)])
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("index", "prediction", "class_name"))
        writer.writerows((i, p, model.CLASSES[p]) for i, p in enumerate(pred))
    print(f"Saved {len(pred)} predictions to {args.output}")

    labels = batch.get(b"labels", batch.get("labels"))
    if labels is not None:
        target = np.asarray(labels)
        if target.shape != pred.shape or target.dtype.kind not in "iu" or not np.all((0 <= target) & (target < 10)):
            raise ValueError("Invalid labels for CIFAR-10")
        print(f"Accuracy {np.mean(target == pred):.2%}")
        print("Confusion matrix (rows = actual, columns = predicted)")
        print(np.bincount(10*target.astype(int) + pred, minlength=100).reshape(10, 10))


if __name__ == "__main__":
    main()
