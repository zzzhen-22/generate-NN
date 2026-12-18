"""Recompute the validation tables from saved predictions without calling the model."""
import base64
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import struct

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
KANA = 'おきすつなはまやれを'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def idx(stem, train=False):
    path = ROOT / ('KMNIST' if train else 'KMNIST-test') / stem
    raw = path.read_bytes()
    if not train:
        assert gzip.decompress(Path(str(path) + '.gz').read_bytes()) == raw
        print(stem, digest(path))
    magic, n = struct.unpack_from('>II', raw)
    assert n == (60000 if train else 10000)
    if 'images' in stem:
        assert magic == 2051 and struct.unpack_from('>II', raw, 8) == (28, 28)
        return np.frombuffer(raw, np.uint8, offset=16).reshape(n, 28, 28)
    assert magic == 2049
    return np.frombuffer(raw, np.uint8, offset=8).reshape(n)


def export(name, headers, rows):
    with (HERE / name).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def shape_group(images):
    ink = images >= 128
    assert ink.any((1, 2)).all()

    def span(mask):
        return 28 - mask.argmax(1) - mask[:, ::-1].argmax(1)

    return np.sign(span(ink.any(1)) - span(ink.any(2))).astype(int) + 1


def main():
    for line in (ROOT / 'SHA256SUMS').read_text().splitlines():
        expected, name = line.split()
        assert digest(ROOT / name) == expected
    x = idx('t10k-images-idx3-ubyte')
    y = idx('t10k-labels-idx1-ubyte').astype(int)
    with (HERE / 'predictions.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(y)
    pred = np.array([int(r['prediction']) for r in rows])
    assert ((pred >= 0) & (pred < 10)).all()
    assert all(int(r['index']) == i and r['kana'] == KANA[pred[i]] for i, r in enumerate(rows))
    cm = np.zeros((10, 10), dtype=int)
    np.add.at(cm, (y, pred), 1)
    log = (HERE / 'run.txt').read_text(encoding='utf-8-sig')
    recorded = np.array([int(i) for i in re.findall(r'\d+', log.split('[[')[1].split(']]')[0])])
    assert np.array_equal(recorded.reshape(10, 10), cm)
    assert np.all(cm.sum(1) == 1000)
    hits = cm.diagonal()
    precision = hits / cm.sum(0)
    recall = hits / cm.sum(1)
    f1 = 2 * hits / (cm.sum(0) + cm.sum(1))
    print('correct, accuracy, macro P/R/F1', hits.sum(), hits.sum()/len(y),
          precision.mean(), recall.mean(), f1.mean())
    export('metrics.csv', ['id','kana','support','predicted','correct','precision','recall','f1'],
           zip(range(10), KANA, cm.sum(1), cm.sum(0), hits, precision, recall, f1))
    export('confusion.csv', ['truth/prediction', *KANA], ([k, *r] for k,r in zip(KANA, cm)))
    export('errors.csv', ['index','truth','true_kana','prediction','predicted_kana'],
           ([i, y[i], KANA[y[i]], pred[i], KANA[pred[i]]] for i in np.flatnonzero(pred != y)))
    ty = idx('train-labels-idx1-ubyte', True)
    tx = idx('train-images-idx3-ubyte', True)
    tg = shape_group(tx[ty == 7])
    observed = np.r_[tg[:32], tg[1320:1404]]
    vg = shape_group(x[y == 7])
    vp = pred[y == 7]
    stats = []
    for i, name in enumerate(['高于宽','等宽高','宽于高']):
        pi = vp[vg == i]
        stats.append([name, int((tg==i).sum()), int((observed==i).sum()), len(pi),
                      int((pi==7).sum()), float((pi==7).mean()), int((pi==6).sum()), int((pi==1).sum())])
    print(stats)
    export('ya.csv', ['shape','train','observed','validation','correct','recall','as_ma','as_ki'], stats)
    # Lossless sprite sheet. The original zero-based index locates each tile.
    sheet = x.reshape(100,100,28,28).transpose(0,2,1,3).reshape(2800,2800)
    buf = io.BytesIO()
    Image.fromarray(sheet).save(buf, format='PNG')
    assert np.array_equal(sheet, np.asarray(Image.open(io.BytesIO(buf.getvalue()))))
    pairs = [[] for _ in range(100)]
    for i, pair in enumerate(y*10 + pred):
        pairs[pair].append(i)
    assert np.array_equal(np.array(list(map(len,pairs))).reshape(10,10), cm)
    html = (HERE / 'viewer.template').read_text(encoding='utf8')
    html = html.replace('@@PAIRS@@', json.dumps(pairs, separators=(',', ':')))
    html = html.replace('@@PNG@@', base64.b64encode(buf.getvalue()).decode('ascii'))
    (HERE / 'viewer.html').write_text(html, encoding='utf8')


if __name__ == '__main__':
    main()
