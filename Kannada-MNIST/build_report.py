"""Verify saved predictions without loading the network. Build the offline report."""
import base64
import csv
import hashlib
import io
import json
import re
from pathlib import Path

import mistune
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "test_results"
m = json.loads((OUT / "metrics.json").read_text("utf8"))
prev = json.loads((ROOT / "metrics.json").read_text("utf8"))
doc = (OUT / "实验报告.md").read_text("utf8")


def verify(path, expected):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path


def data(folder, part, meta, size):
    xf = ROOT / folder / ("X_kannada_MNIST_" + part + "-idx3-ubyte")
    yf = ROOT / folder / ("y_kannada_MNIST_" + part + "-idx1-ubyte")
    verify(xf, meta["images_sha256"])
    verify(yf, meta["labels_sha256"])
    return (np.fromfile(xf, np.uint8, offset=16).reshape(size, 28, 28),
            np.fromfile(yf, np.uint8, offset=8).reshape(size))


for line in (ROOT / "freeze.sha256").read_text("ascii").splitlines():
    digest, name = line.split()
    verify(ROOT / name, digest)
for name, key in [("predictions.csv", "predictions"), ("errors.csv", "errors")]:
    verify(OUT / name, m[key + "_sha256"])
verify(ROOT / "run_test.py", m["runner_sha256"])
verify(ROOT / "predictions.csv", prev["predictions_sha256"])
assert m["fixed_state_sha256"] == prev["fixed_state_sha256"]
for key in ["fixed_state", "images", "labels", "predictions", "errors"]:
    assert m[key + "_sha256"] in doc
x, y = data("test", "test", m, 10000)
raw, original = data("raw", "train", prev, 60000)
assert len({a.tobytes() for a in raw} | {a.tobytes() for a in x}) == 70000
base = np.loadtxt(ROOT / "predictions.csv", skiprows=1, delimiter=",", dtype=int, usecols=1)
old = np.zeros((10, 10), dtype=int)
np.add.at(old, (original[10000:], base[10000:]), 1)
assert old.tolist() == prev["blind"]["confusion"]
assert (original == base).sum() == 58043
cm = np.zeros((10, 10), dtype=int)
errors = []
with (OUT / "predictions.csv").open(encoding="ascii") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == len(y)
for i, row in enumerate(rows):
    s = [float(row["s%d" % j]) for j in range(10)]
    ranking = sorted(range(10), key=lambda k: -s[k])
    a, b = ranking[:2]
    d = s[a] - s[b]
    assert d > 0 and d == float(row["margin"])
    assert [int(row[k]) for k in ["index", "prediction", "second"]] == [i, a, b]
    t = int(y[i])
    cm[t, a] += 1
    if a != t:
        errors.append([i, t, a, b, ranking.index(t)+1, d])
with (OUT / "errors.csv").open(encoding="ascii") as f:
    saved = list(csv.reader(f))[1:]
assert errors == [[*map(int, row[:5]), float(row[5])] for row in saved]
assert cm.tolist() == m["test"]["confusion"] and cm.trace() == 9113
assert len(errors) == 887 and sum(e[4] == 2 for e in errors) == 570
assert np.all(cm.sum(1) == 1000)
for i, row in enumerate(cm):
    assert "| %d | %s |" % (i, " | ".join(map(str, row))) in doc
    tp = row[i]
    total = cm[:, i].sum()
    r = tp / 1000
    ref = old[i, i] / 5000
    assert (f"| {i} | {total} | {tp} | {tp/total:.2%} | {r:.2%} | "
            f"{2*tp/(1000+total):.2%} | {ref:.2%} | {100*(r-ref):+.2f} |") in doc

z = np.array([int(row["prediction"]) for row in rows])
delta = np.array([float(row["margin"]) for row in rows])
for a, b in [(7, 6), (5, 4), (0, 1), (7, 3), (5, 3)]:
    group = [e for e in errors if e[1:3] == [a, b]]
    assert (f"| {a} → {b} | {len(group)} | {cm[b,a]} | {sum(e[4]==2 for e in group)} "
            f"| {np.median([e[5] for e in group]):.5f} |") in doc
assert np.all(np.array([np.bincount(t) for t in y.reshape(10, 1000)]) == 100)
assert "| 准确率 | " + " | ".join(f"{v:.1%}" for v in (z == y).reshape(10, 1000).mean(1)) + " |" in doc


def ratios(inputs):
    mask = inputs >= 128
    assert mask.any((1, 2)).all()
    def span(v):
        return 28 - v.argmax(1) - v[:, ::-1].argmax(1)
    return span(mask.any(1)) / span(mask.any(2))


rr, tr = ratios(raw[10000:]), ratios(x)
for i in (7, 5, 0):
    c = y == i
    assert (f"| {i} | {rr[original[10000:] == i].mean():.3f} | {tr[c].mean():.3f} | "
            f"{tr[c & (y == z)].mean():.3f} | {tr[c & (y != z)].mean():.3f} |") in doc
print("Verified all rows, hashes, class tables, error pairs, widths and segments.")


def uri(content):
    return "data:image/png;base64," + base64.b64encode(content).decode("ascii")


def thumb(i):
    buf = io.BytesIO()
    Image.fromarray(x[i]).save(buf, format="PNG")
    return uri(buf.getvalue())


def quantile_index(c, q):
    idx = np.flatnonzero(c)
    return idx[np.argsort(delta[idx])[round(q*(len(idx)-1))]]


strip = "".join(f'<div><img alt="数字 {i}" src="{thumb(quantile_index((y==i)&(z==i),0.5))}">'
                f'<small>{i}</small></div>' for i in range(10))
for row in errors:
    row.append(thumb(row[0]))
body = mistune.create_markdown(plugins=["table"])(doc)
body = body.replace('src="examples.png"', 'src="' + uri((OUT / "examples.png").read_bytes()) + '"')
body = body.replace("<table>", '<div class="scroll"><table>').replace("</table>", '</table></div>')
body = body.replace('<h2>', '<h2 tabindex="-1">')
names = ["数据", "网络", "评估", "结果", "误差", "复核", "结论"]
nav = ""
for j, name in enumerate(names, 1):
    body = body.replace('<h2 tabindex="-1">', f'<h2 id="s{j}">', 1)
    nav += f'<a href="#s{j}">{name}</a>'
assert body.count('<h2 id=') == 7 and body.count('<table>') == 10
gallery = """
<section id="gallery">
<h3>逐张查看 887 个错例</h3>
<p>点上方矩阵中带颜色的非对角数字可查看对应错例。下方编号从 0 开始，分差为第一名减第二名的原始得分。</p>
<div class="tools"><label>真实类别 <select id="real"></select></label>
<label>预测类别 <select id="guess"></select></label>
<label>排列 <select id="sort"><option>原始编号</option><option>分差从小到大</option><option>分差从大到小</option></select></label>
<button id="reset">全部错例</button></div>
<div class="tools"><b id="count" aria-live="polite"></b>
<button id="back">上一页</button><button id="next">下一页</button></div>
<div id="grid"></div></section>
"""
body = body.replace('<h2 id="s5">', gallery+'<h2 id="s5">')
hero = """
<header><div class="tag">KANNADA-MNIST　 /　 冻结模型测试　 •　 2026.12.18</div>
<h1>Kannada 手写数字识别实验报告</h1>
<div class="stats"><div><b>91.13%</b>首选准确率</div><div><b>90.92%</b>宏平均 F1</div>
<div><b>9,113</b>正确 / 10,000</div><div><b>887</b><a href="#gallery">浏览错例 ↓</a></div></div>
<div class="strip">""" + strip + """</div>
<div class="note">每类展示一张判对的测试图，按首选与次选分差取中位位置。</div></header>"""
body = re.sub(r"<h1>.*?</h1>", "", body, count=1)
style = """
*{box-sizing:border-box}html{scroll-padding-top:70px}
body{margin:0;background:#f4f6f4;color:#1d3037;font:16px/1.87 "Segoe UI","Microsoft YaHei",sans-serif}
main,header,nav div{max-width:1110px;margin:auto;padding:0 5%}
main{padding:25px 5% 75px;background:white}
.cover{background:#103444;color:white}header{padding:44px 5% 24px}
.tag,.note{font-size:13px;letter-spacing:.08em;color:#acd6d2}
h1{font-size:clamp(23px,4vw,38px);margin:10px 0;line-height:1.45}
.stats,.strip,.tools{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
.stats{margin:25px 0;font-size:14px;color:#c1e1df}
.stats div{flex:1;min-width:105px}.stats b{display:block;color:white;font-size:30px;line-height:1.25}
.stats div:first-child b{color:#8de6cb}.stats a{color:inherit}
.strip{display:grid;grid-template-columns:repeat(10,1fr);text-align:center;gap:5px}
.strip img{width:100%;max-width:72px;display:block;margin:auto;border-radius:6px;image-rendering:pixelated}
.note{text-align:center;letter-spacing:0;font-size:12px}
nav{position:sticky;top:0;background:#0d685f;z-index:2}
nav div{display:flex;justify-content:space-between;gap:4px}
nav a{padding:10px 2px;color:white;font-size:14px;text-decoration:none}
nav a:hover{text-decoration:underline}
h2{margin:48px 0 20px;padding:14px 0 6px;border-top:2px solid #357c76;color:#0b605b;font-size:24px}
h3{margin:26px 0 10px;font-size:19px}p{margin:12px 0}li{margin:6px 0}
strong{color:#0d655e}ul,ol{padding-left:1.6em}
.scroll,pre{overflow:auto;margin:18px 0 23px}table{width:100%;font-size:14px;font-variant-numeric:tabular-nums;border-collapse:collapse}
th,td{padding:8px 10px;border-bottom:1px solid #e1eae7;text-align:left;white-space:nowrap}
th{background:#e5f0ee;color:#144b4a}tr:nth-child(even){background:#f8faf9}
td:last-child{text-wrap:wrap;min-width:58px}
tr:hover{background:#eaf3f0}
pre,code{font:14px/1.65 Consolas,monospace;background:#f1f5f4;padding:2px 4px;overflow-wrap:anywhere}
pre{padding:16px;border-left:3px solid #39827c}
p img{max-width:100%;height:auto}
#gallery{background:#f1f6f5;padding:15px 20px 22px;border-radius:10px}
#gallery h3{margin:0}#gallery p,.tools{font-size:14px}
.tools{margin:10px 0}.tools b{margin-right:auto}
button,select{background:white;border:1px solid #a6c5be;border-radius:5px;padding:6px;color:#194b4b;font:inherit}
button{cursor:pointer}button:hover:not(:disabled){background:#cfeae6}button:disabled{opacity:.45;cursor:default}
#grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:8px}
.tile{font-size:13px;text-align:center;padding:12px 2px;background:white;border-radius:5px}
.tile img{display:block;width:84px;margin:0 auto 5px;image-rendering:pixelated;border-radius:4px}
.tile b{color:#9f3923}.tile span{display:block;color:#48606a;font-size:12px}
.matrix td{padding:5px;text-align:center!important}.matrix button{border:none;background:transparent;width:100%;font-weight:bold;color:inherit}
@media(max-width:650px){body{font-size:15px}header{padding-top:26px}.stats div{min-width:42%}nav a{font-size:13px}h2{font-size:20px}#gallery{padding:12px}.tools{font-size:13px}}
@media print{nav,#gallery{display:none}body,main,header{background:white;color:black;padding:0}h2,h3{break-after:avoid}table,img{break-inside:avoid}th,td{padding:3px;font-size:10px}.cover{print-color-adjust:exact;background:#103444}header{color:white;padding:15px}pre{white-space:pre-wrap}.scroll{overflow:visible}}
"""
script = """
const $=id=>document.getElementById(id);
const real=$('real'),guess=$('guess'),sort=$('sort'); let page=0;
for(const s of [real,guess]){
 s.add(new Option('全部',''));
 for(let i=0;i<10;i++)s.add(new Option(i,i));
 s.onchange=()=>show(0);
}
function show(n){
 const rows=errors.filter(r=>(real.value===''||r[1]===+real.value)&&(guess.value===''||r[2]===+guess.value));
 if(sort.selectedIndex)rows.sort((a,b)=>(a[5]-b[5])*(sort.selectedIndex===1?1:-1));
 page=n;const start=n*12,chunk=rows.slice(start,start+12);
 $('count').textContent=rows.length?'共 '+rows.length+' 张　显示 '+(1+start)+'–'+(start+chunk.length):'此组合没有错例';
 $('back').disabled=n===0;$('next').disabled=start+12>=rows.length;
 $('grid').innerHTML=chunk.map(([i,t,p,b,r,d,url])=>'<div class="tile"><img alt="样本 '+i+'" src="'+url+'"><b>'+t+' → '+p+'</b>　#'+i+'<span>次选 '+b+' · 真值第 '+r+' 名</span><span>分差 '+d.toFixed(5)+'</span></div>').join('');
}
$('back').onclick=()=>show(page-1);$('next').onclick=()=>show(page+1);
$('reset').onclick=()=>{real.value=guess.value='';sort.selectedIndex=0;show(0)};
sort.onchange=()=>show(0);
const table=Array.from(document.querySelectorAll('table')).find(t=>t.rows.length===11&&t.rows[0].cells.length===11);
table.className='matrix';
for(let a=0;a<10;a++)for(let b=0;b<10;b++){
 const cell=table.rows[a+1].cells[b+1],v=+cell.textContent;
 if(a===b){cell.style.background='#146f66';cell.style.color='white';continue}
 if(!v){cell.style.color='#91a4a7';continue}
 cell.style.background='rgba(232,108,54,'+(.12+.62*Math.sqrt(v/230))+')';
 const btn=document.createElement('button');btn.textContent=v;btn.title='查看 '+a+' → '+b+' 的 '+v+' 张错例';
 btn.onclick=()=>{real.value=a;guess.value=b;show(0);$('gallery').scrollIntoView()};cell.replaceChildren(btn);
}
show(0);
"""
html = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>Kannada 手写数字识别实验报告</title><style>'+style+'</style>'
        '<body><div class="cover">'+hero+'</div><nav><div>'+nav+'</div></nav><main>'+body+
        '</main><script>const errors='+json.dumps(errors,separators=(",",":"))+';'+script+'</script></body></html>')
assert 'src="examples.png"' not in html and 'https://' not in html
(OUT / "实验报告.html").write_text(html, encoding="utf8")
