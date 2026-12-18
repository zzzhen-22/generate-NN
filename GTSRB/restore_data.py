"""Restore original PPM files from the local ZIPs, preserving existing data."""
import argparse
import csv
import hashlib
from pathlib import Path
import re
import zipfile


ROOT = Path(__file__).resolve().parent
PACKS = ROOT / 'data'
SPLITS = {
    'train': ('GTSRB', 39209, 24, r'[0-9]{5}/[0-9]{5}_[0-9]{5}\.ppm'),
    'test': ('GTSRB-test', 12630, 8, r'[0-9]{5}\.ppm'),
}


def restore(split, check):
    folder, count, parts, pattern = SPLITS[split]
    labels = set()
    for f in (ROOT / folder).rglob('*.csv'):
        with f.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream, delimiter=';'):
                labels.add((f.parent / row['Filename']).relative_to(ROOT).as_posix())
    if len(labels) != count:
        raise ValueError(f'Expected {count} annotated images, got {len(labels)}')
    sums = {}
    for line in (PACKS / 'SHA256SUMS').read_text(encoding='ascii').splitlines():
        digest, name = line.split()
        sums[name] = digest
    paths = [PACKS / f'{split}-{i:02d}.zip' for i in range(1, parts+1)]
    for p in paths:
        if hashlib.sha256(p.read_bytes()).hexdigest() != sums[p.name]:
            raise ValueError(f'Archive checksum mismatch for {p.name}')
    written = 0
    for p in paths:
        with zipfile.ZipFile(p) as z:
            for info in z.infolist():
                name = info.filename
                target = ROOT / name
                if (not re.fullmatch(folder+'/'+pattern, name) or name not in labels
                        or not target.resolve().is_relative_to(ROOT)):
                    raise ValueError(f'Invalid or duplicate entry {name}')
                labels.remove(name)
                data = z.read(info)
                if check:
                    continue
                if target.exists():
                    if target.read_bytes() != data:
                        raise ValueError(f'Existing image differs, left untouched: {name}')
                else:
                    with target.open('xb') as stream:
                        stream.write(data)
                    written += 1
    if labels:
        raise ValueError(f'Missing {len(labels)} images')
    print(f'{folder}: {count} images verified, {written} written')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=['train','test','all'], nargs='?', default='all')
    parser.add_argument('--check', action='store_true', help='Check archives and annotations without extracting')
    args = parser.parse_args()
    for split in SPLITS if args.split == 'all' else [args.split]:
        restore(split, args.check)
