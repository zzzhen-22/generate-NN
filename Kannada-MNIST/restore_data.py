"""Restore and verify the original training image IDX file using Python 3."""
import gzip
import hashlib
import json
from pathlib import Path


def restore():
    root = Path(__file__).resolve().parent
    target = root / "raw" / "X_kannada_MNIST_train-idx3-ubyte"
    expected = json.loads((root / "metrics.json").read_text(encoding="utf-8"))["images_sha256"]
    if not target.exists():
        with gzip.open(str(target) + ".gz", "rb") as stream:
            raw = stream.read()
        if len(raw) != 47040016 or hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Training image archive checksum mismatch")
        with target.open("xb") as output:
            output.write(raw)
    if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
        raise ValueError("Existing training image file differs. No files overwritten.")
    print("Verified", target.name, expected)


if __name__ == "__main__":
    restore()
