"""Run one frozen forward pass per image, save predictions, then score them."""

import hashlib
import json
from pathlib import Path
import platform
import struct
import time

import numpy as np
import PIL
import torch

from network import KannadaNet


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def check_freeze():
    for line in (ROOT / "freeze.sha256").read_text(encoding="ascii").splitlines():
        expected, name = line.split()
        if sha(ROOT / name) != expected:
            raise RuntimeError(f"Changed since freeze: {name}")


def read_idx(file, header):
    with file.open("rb") as stream:
        if stream.read(4*len(header)) != struct.pack(">" + "I"*len(header), *header):
            raise ValueError(f"Unexpected IDX header: {file.name}")
        return np.fromfile(stream, dtype=np.uint8).reshape(header[1:])


def metrics(y, pred):
    table = np.bincount(y.astype(int)*10 + pred, minlength=100).reshape(10, 10)
    return dict(n=len(y), correct=int(table.trace()), accuracy=float(table.trace()/len(y)),
                recall=(table.diagonal()/table.sum(1)).tolist(), confusion=table.tolist())


@torch.inference_mode()
def main():
    check_freeze()
    torch.set_num_threads(6)
    start = time.monotonic()
    model = KannadaNet().eval()
    state = hashlib.sha256()
    for key, value in model.state_dict().items():
        state.update(key.encode("ascii"))
        state.update(value.contiguous().numpy().tobytes())
    print("Fixed state SHA256", state.hexdigest(), flush=True)
    xfile = RAW / "X_kannada_MNIST_train-idx3-ubyte"
    x = torch.from_numpy(read_idx(xfile, (2051, 60000, 28, 28)))
    out = []
    for i, batch in enumerate(x.split(250), start=1):
        scores = model(batch)
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite scores")
        out.append(scores.argmax(1).numpy())
        if i % 40 == 0:
            print(f"{250*i}/{len(x)} images, {time.monotonic()-start:.1f}s", flush=True)
    result = ROOT / "predictions.csv"
    np.savetxt(result, np.column_stack((np.arange(len(x)), np.concatenate(out))),
               fmt="%d", delimiter=",", header="index,prediction", comments="")
    pred_hash = sha(result)
    print("Saved predictions SHA256", pred_hash, flush=True)

    # Label access starts here. The classifier never sees labels or row numbers.
    yfile = RAW / "y_kannada_MNIST_train-idx1-ubyte"
    y = read_idx(yfile, (2049, 60000))
    pred = np.loadtxt(result, skiprows=1, delimiter=",", dtype=int, usecols=1)
    check_freeze()
    report = dict(versions=[platform.python_version(), torch.__version__, np.__version__,
                            PIL.__version__], fixed_state_sha256=state.hexdigest(),
                  predictions_sha256=pred_hash, images_sha256=sha(xfile),
                  labels_sha256=sha(yfile), blind=metrics(y[10000:], pred[10000:]),
                  source_pool=metrics(y[:10000], pred[:10000]), full=metrics(y, pred))
    (ROOT / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for key in ("blind", "source_pool", "full"):
        m = report[key]
        print(key, m["correct"], m["n"], m["accuracy"], flush=True)
    print("Blind confusion (rows true, columns predicted)")
    print(np.array(report["blind"]["confusion"]))


if __name__ == "__main__":
    main()
