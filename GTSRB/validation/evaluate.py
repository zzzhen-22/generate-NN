"""Score a saved submission, without importing the classifier."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
DATA = ROOT / 'GTSRB-test'
NAMES = """限速20 限速30 限速50 限速60 限速70 限速80 解除限速80 限速100 限速120 禁止超车
货车禁止超车 下一路口优先 优先道路 让行 停车让行 禁止车辆通行 禁止货车通行 禁止驶入 一般危险 左急弯
右急弯 连续弯道 路面不平 路滑 右侧变窄 施工 信号灯 行人 儿童 自行车
冰雪 野生动物 解除全部限制 右转 左转 直行 直行或右转 直行或左转 靠右行驶 靠左行驶 环岛 解除禁止超车 解除货车禁止超车""".split()
GROUPS = [(0,1,2,3,4,5,7,8,9,10,16),(11,*range(18,32)),tuple(range(33,41)),
          (6,32,41,42),(12,),(13,),(14,17),(15,)]
GNAMES = ['红圈有图案','正三角警告','蓝底指示','解除限制','优先道路','让行','停车让行与禁止驶入','空白红圈']
G = {c:i for i,g in enumerate(GROUPS) for c in g}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    with p.open(encoding='utf-8-sig',newline='') as stream:
        rows = list(csv.DictReader(stream,delimiter=';'))
    data = {r['Filename']:r for r in rows}
    assert len(data) == len(rows) == 12630, (p,len(data),len(rows))
    assert all(0 <= int(r['ClassId']) < 43 for r in rows)
    return data


def save(name,header,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def evaluate():
    run = json.loads((OUT/'run.json').read_text(encoding='utf-8-sig'))
    assert sha(OUT/'predictions.csv') == run['sha256'].lower()
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        digest,path = line.split()
        assert sha(ROOT/path) == digest
    pred = read(OUT/'predictions.csv')
    gt = read(DATA/'GT-final_test.csv')
    assert gt.keys() == pred.keys() == {p.name for p in DATA.glob('*.ppm')}
    assert len(NAMES)==43 and set(G)==set(range(43))
    keys = sorted(gt)
    y,z = (np.array([int(d[k]['ClassId']) for k in keys]) for d in (gt,pred))
    cm = np.bincount(y*43+z,minlength=43*43).reshape(43,43)
    tp,n,m = cm.diagonal(),cm.sum(1),cm.sum(0)
    assert n.min()>0
    precision,recall,f1 = tp/m.clip(min=1),tp/n,2*tp/(m+n)
    ok = y==z
    same = np.array([G[a]==G[b] for a,b in zip(y,z)])
    assert int(tp.sum()) == int(ok.sum()) and np.all(~ok | same)
    save('classes.csv',['类别','名称','真值数','预测数','正确数','精确率','召回率','F1'],
         zip(range(43),NAMES,n,m,tp,precision,recall,f1))
    save('confusion.csv',['真实类别/预测类别',*range(43)],([i,*row] for i,row in enumerate(cm)))
    save('errors.csv',['文件名','真实类别','名称','预测类别','预测名称','错误类型','宽','高'],
         ([keys[i],y[i],NAMES[y[i]],z[i],NAMES[z[i]],'组内' if same[i] else '跨组',
           gt[keys[i]]['Width'],gt[keys[i]]['Height']] for i in np.flatnonzero(~ok)))
    sizes = np.array([min(int(gt[k]['Width']),int(gt[k]['Height'])) for k in keys])
    groups = {}
    for g,ids in zip(GNAMES,GROUPS):
        mask = np.isin(y,ids)
        groups[g] = [int(mask.sum()),int(same[mask].sum()),int(ok[mask].sum())]
    bins = {}
    for lo,hi in [(0,32),(32,48),(48,64),(64,10000)]:
        mask = (sizes>=lo)&(sizes<hi)
        bins[str(lo)] = [int(mask.sum()),int(ok[mask].sum())]
    metrics = dict(images=len(keys),correct=int(ok.sum()),accuracy=ok.mean(),
                   macro_precision=precision.mean(),macro_recall=recall.mean(),
                   macro_f1=f1.mean(),weighted_f1=np.average(f1,weights=n),
                   group_correct=int(same.sum()),groups=groups,short_edge=bins,
                   ground_truth_sha256=sha(DATA/'GT-final_test.csv'),run=run)
    s = json.dumps(metrics,ensure_ascii=False,indent=2)
    (OUT/'metrics.json').write_text(s,encoding='utf-8')
    print(s)
    print('ID   true  pred   hit    recall  precision')
    for i in range(43):
        print(f'{i:2} {n[i]:6} {m[i]:5} {tp[i]:5}  {recall[i]:8.2%} {precision[i]:8.2%}')
    print(sorted([(int(cm[i,j]),i,j) for i in range(43) for j in range(43) if i!=j], reverse=True)[:15])


if __name__ == '__main__':
    evaluate()
