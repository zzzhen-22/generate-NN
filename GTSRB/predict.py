"""Offline inference for one image or a directory of images."""
import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

from PIL import Image
from signnet import SignNet


_net = None


def classify(path):
    global _net
    if _net is None:
        _net = SignNet()
    with Image.open(path) as im:
        return _net.predict(im)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="New CSV path (default stdout)")
    parser.add_argument("-j", "--jobs", type=int, default=1)
    args = parser.parse_args()
    root = args.input
    if root.is_file():
        files = [root]
        root = root.parent
    elif root.is_dir():
        suffixes = {".ppm",".png",".jpg",".jpeg",".bmp",".webp",".tif",".tiff"}
        files = sorted(p for p in root.rglob("*") if p.suffix.lower() in suffixes and p.is_file())
    else:
        parser.error("Input does not exist")
    if not files or args.jobs < 1:
        parser.error("Need at least one image and a positive worker count")
    if args.output and args.output.exists():
        parser.error("Choose an unused output path")
    if args.jobs == 1:
        labels = list(map(classify,files))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            labels = list(pool.map(classify,files,chunksize=24))

    def write(stream):
        writer = csv.writer(stream,delimiter=";",lineterminator="\n")
        writer.writerow(["Filename","ClassId"])
        for path,label in zip(files,labels,strict=True):
            writer.writerow([path.relative_to(root).as_posix(),label])

    if args.output:
        with args.output.open("x",encoding="utf-8",newline="") as f:
            write(f)
    else:
        write(sys.stdout)


if __name__ == "__main__":
    main()
