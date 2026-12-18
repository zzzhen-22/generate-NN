"""Build the Markdown and standalone HTML reports from saved measurements."""
import base64
import json
from html import escape
from io import BytesIO
from PIL import Image
from evaluate import OUT, ROOT, DATA, read, sha, NAMES, G, np, csv, save


def records(file):
    with (OUT/file).open(encoding='utf-8-sig') as f:
        return list(csv.reader(f))[1:]


metrics = json.loads((OUT/'metrics.json').read_text(encoding='utf-8'))
run = metrics['run']
truth, pred = read(DATA/'GT-final_test.csv'), read(OUT/'predictions.csv')
assert sha(OUT/'predictions.csv') == run['sha256'].lower()
assert sha(DATA/'GT-final_test.csv') == metrics['ground_truth_sha256']
conf = np.array([r[1:] for r in records('confusion.csv')],int)
classes, errors = records('classes.csv'), records('errors.csv')
assert conf.shape == (43,43) and conf.trace()==11492 and conf.sum()==12630
assert len(errors)==1138 and len(classes)==43
short = {k:min(int(v['Width']),int(v['Height'])) for k,v in truth.items()}
bins = []
recalls = []
for low,high,display in [(0,32,'<32'),(32,48,'32–47'),(48,64,'48–63'),(64,10000,'≥64')]:
    c = np.zeros((43,2),int)
    for k,s in short.items():
        if low<=s<high:
            y = int(truth[k]['ClassId'])
            c[y,int(y==int(pred[k]['ClassId']))]+=1
    count,hits = c.sum(),c[:,1].sum()
    assert [count,hits] == metrics['short_edge'][str(low)]
    assert (c.sum(1)>0).all()
    recalls.append(c[:,1]/c.sum(1))
    bins.append([display,count,hits,count-hits,f'{hits/count:.2%}',f'{recalls[-1].mean():.2%}'])
save('size_recall.csv',['类别','名称','<32','32–47','48–63','≥64'],
     ([i,name,*[v[i] for v in recalls]] for i,name in enumerate(NAMES)))
delta = recalls[-1]-recalls[0]

title = 'SignNet 手工固定权重分类实验报告'
md = ['# '+title,'']
html = ['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SignNet · GTSRB 分类实验报告</title>
<style>
*{box-sizing:border-box} body{margin:0;background:#f2f5f6;color:#182f40;font:16px/1.8 "Microsoft YaHei",sans-serif}
main{max-width:1030px;margin:auto;padding:38px 5%;background:white}
header{background:#102f42;color:#fff;padding:32px;border-radius:14px;border-left:7px solid #f2af50}
h1{font-size:clamp(23px,3.1vw,35px);margin:7px 0 20px;line-height:1.4}
header small{color:#9ce2d4;letter-spacing:2px}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:15px}
strong{display:block;font-size:30px;line-height:1.35;font-variant-numeric:tabular-nums}
h2{margin:38px 0 15px;border-top:1px solid #d5dee3;padding-top:14px;font-size:21px}
p{margin:14px 0} .scroll{overflow:auto}table{border-collapse:collapse;width:100%;font:14px/1.65 "Microsoft YaHei",sans-serif;
font-variant-numeric:tabular-nums;white-space:nowrap}th,td{text-align:right;padding:8px 10px;border-bottom:1px solid #e5edf0}
th{background:#e6eff2;color:#254558}td:first-child,th:first-child{text-align:left}
tr:hover{background:#f5f8fa}.warn{color:#ae4216;font-weight:bold}img{max-width:100%;height:auto}
pre{padding:16px;background:#f3f6f8;font-size:13px;white-space:pre-wrap;overflow-wrap:anywhere}
.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(246px,1fr));gap:12px}
article{padding:12px;background:#f1f5f6;font-size:14px;border-radius:8px}
article div{display:flex;gap:6px;margin:6px 0}figure{margin:0;flex:1;text-align:center;font:11px/1.5 monospace}
figure img{width:100%;aspect-ratio:1;object-fit:contain;background:#182f40}
button,select{padding:7px;border:1px solid #bcced3;border-radius:4px;background:#fff;color:#16465a}
@media print{main{padding:0}header{color:#142e40;background:white}article,tr,h2{break-inside:avoid}h2{break-after:avoid}button,select{display:none}table{font-size:11px}td,th{padding:3px}}
</style><main><header><small>GTSRB　/　2026.12.18　/　单次盲测</small>
<h1>SignNet 手工固定权重分类实验报告</h1><section>''']
for label,val in [('Top-1 准确率',f"{metrics['accuracy']:.2%}"),('宏平均 F1',f"{metrics['macro_f1']:.2%}"),('正确图片','11,492'),('错误图片','1,138')]:
    html.append(f'<div><strong>{val}</strong>{label}</div>')
html.append('</section></header>')


def heading(t):
    html.append('<h2>'+escape(t)+'</h2>')
    md.extend(['## '+t,''])


def para(t):
    html.append('<p>'+escape(t)+'</p>')
    md.extend([t,''])


def table(cols,rows,bar=-1,ident=''):
    md.extend(['| '+' | '.join(cols)+' |','|'+'---|'*len(cols)])
    html.append(f'<div class="scroll"><table id="{ident}"><thead><tr>'+''.join('<th>'+escape(t)+'</th>' for t in cols)+'</tr></thead><tbody>')
    for row in rows:
        md.append('| '+' | '.join(map(str,row))+' |')
        html.append('<tr>')
        for i,x in enumerate(row):
            attr = ''
            if i==bar:
                attr = f' style="background:linear-gradient(90deg,#c6ede4 {x},transparent {x})"'
            if ident=='classes' and i in (5,6,7) and float(x[:-1])<70:
                attr += ' class="warn"'
            html.append(f'<td{attr}>{escape(str(x))}</td>')
        html.append('</tr>')
    html.append('</tbody></table></div>')
    md.append('')


def code(s):
    html.append('<pre>'+escape(s)+'</pre>')
    md.extend(['```',s,'```',''])


para('冻结版 SignNet 在全部 12,630 张图像中正确分类 11,492 张，Top-1 准确率为 90.99%，宏平均 F1 为 89.35%。主要问题集中在粗分组和少数类别的误报。仅“禁止车辆通行”一类就吸收了 326 个误报，占全部错误的 28.65%。')
heading('01　实验条件与结果')
para('本次使用用户新增的 GTSRB-test 目录。随附 Readme-Images-Final-test.txt 将这批数据标为 GTSRB 最终测试集。设计阶段只观察了训练集的代表图像、标注与留白规律，手工设定图形、权重和变换范围。全程离线，无训练、预训练权重或测试后调参。')
para('模型从单张图像的尺寸估计裁边，使用亮度、局部对比度与颜色响应。第一阶段在 81 种位姿上用手工图形卷积核评分，确定 8 个组中的一个。多类别组再用 429 种位姿细分，最终取最高分标签。限速牌另有左侧数字分支。')
para('运行前后分别核对了三份冻结源码的 SHA-256。预测入口仅接收图像，未提供真值或标注框。预测文件写完并记录哈希后，独立脚本按文件名匹配标签。图像、预测、真值文件名集合完全一致，无缺失或重复，类别均在 0–42。')
table(['指标','实测值','计算方式'],[
    ['Top-1 准确率',f"{metrics['accuracy']:.2%}",'正确图片数 ÷ 全部图片数'],
    ['宏平均精确率',f"{metrics['macro_precision']:.2%}",'各类精确率等权平均'],
    ['宏平均召回率',f"{metrics['macro_recall']:.2%}",'各类召回率等权平均'],
    ['宏平均 F1',f"{metrics['macro_f1']:.2%}",'先逐类计算 F1，再等权平均'],
    ['加权 F1',f"{metrics['weighted_f1']:.2%}",'按真实类别样本数加权'],
    ['多数类基线',f'{conf.sum(1).max()/conf.sum():.2%}','始终预测样本最多的类别 2，仅作事后参照']])
para(f"运行环境为 Windows、Intel Core Ultra 9 275HX、Python 3.13.15、NumPy 2.5.5、Pillow 13.0.0。6 个 CPU 工作进程从命令启动到写完 CSV 共用 {run['elapsed_s']:.2f} 秒，平均吞吐量为 {12630/run['elapsed_s']:.1f} 张/秒。耗时包含初始化和文件读写。")
heading('02　错误主要发生在哪一步')
para('将最终预测与真值分别映射到冻结代码的分组后，11,890 张图的组别一致，占 94.14%。由于细分阶段无法改变组别，740 次跨组错误占全部错误的 65.03%。其余 398 次发生在正确组内。这里没有记录每一层的原始分数，无法据此判断细分层单独带来了多少收益。')
table(['真值所属组','样本','跨组错误','组内错误','最终正确','组内样本准确率'],
      [[g,n,n-r,r-h,h,f'{h/n:.2%}'] for g,(n,r,h) in metrics['groups'].items()],5)
para('蓝底指示组正确 1,745 / 1,770。解除限制组只有 238 / 360 正确，122 张错例全部落在其他组。正三角警告组的情况相反，316 张错例中有 228 张仍在警告组内。')
heading('03　图片尺寸与准确率')
table(['原图短边（像素）','样本','正确','错误','准确率','宏平均召回率'],bins,4)
para(f'短边不足 32 像素的图片占样本的 18.15%，却占错误的 40.42%。四档都包含全部 43 类。比较最小档与最大档，后者在 {int((delta>0).sum())} 类上召回率更高，{int((delta==0).sum())} 类持平，{int((delta<0).sum())} 类更低。各类等权后，两档相差 {delta.mean()*100:.2f} 个百分点。尺寸分档是事后分析，光照、模糊和拍摄距离也可能影响结果，不能单独归因于分辨率。')
heading('04　高频误判与图像复核')
pairs = sorted([(int(conf[a,b]),a,b) for a in range(43) for b in range(43) if a!=b],reverse=True)
table(['真实标志','误判为','次数','占该真类','类型'],
      [[f'{a} {NAMES[a]}',f'{b} {NAMES[b]}',n,f'{n/conf[a].sum():.2%}','组内' if G[a]==G[b] else '跨组'] for n,a,b in pairs[:10]])
para('类别 15 只漏掉了 1 张，召回率达到 99.52%，但 535 次预测中只有 209 次正确，精确率仅 39.07%。优先道路、限速 70 和限速 80 合计贡献了其中 205 次误报。部分原图中数字偏暗，另一些优先道路标志仍能清楚辨认出菱形，说明低清晰度无法解释全部错误。')
para('类别 41“解除禁止超车”召回率最低，60 张只认对 11 张，其中 40 张被判成“禁止超车”。两者的车辆图案相近，区别在于斜线和边框。一般危险标志也有 85 张被判成信号灯，两者都有竖向排列的中心图形。这些是观察错例得到的可能解释，未做消融验证。')
html.append('<p>下列各组按文件名取前三张错例，图片保留原始像素，显示时等比缩放。箭头从真值指向预测。</p><div class="gallery">')
for n,a,b in pairs[:6]:
    html.append(f'<article>{NAMES[a]} → {NAMES[b]}（{n}）<div>')
    for name in [r[0] for r in errors if int(r[1])==a and int(r[3])==b][:3]:
        buf = BytesIO()
        with Image.open(DATA/name) as im:
            im.save(buf,'PNG')
        content = base64.b64encode(buf.getvalue()).decode()
        html.append(f'<figure><img alt="{name}" src="data:image/png;base64,{content}"><figcaption>{name}</figcaption></figure>')
    html.append('</div></article>')
html.append('</div>')
md.extend(['下图每行对应上表前七种错误之一，按文件名取前十张。箭头从真值指向预测，图像放大仅供查看。','','![高频误判样本](examples.png)',''])
heading('05　全部 43 类明细')
para('精确率回答“判为该类的图片有多少正确”，召回率回答“该类实际图片有多少被认出”。末列显示最常见的一种错误去向及次数。限速值的单位为 km/h。')
html.append('排序依据 <select id="order"><option value="0">类别编号</option><option value="6">召回率从低到高</option><option value="5">精确率从低到高</option><option value="7">F1 从低到高</option></select>')
rows = []
for i,row in enumerate(classes):
    v = conf[i].copy()
    v[i]=0
    j = int(v.argmax())
    rows.append([*row[:5],*[f'{float(t):.2%}' for t in row[5:]],f'{NAMES[j]} × {v[j]}' if v[j] else '—'])
table(['ID','名称','真值数','预测数','正确','精确率','召回率','F1','最多误判为'],rows,ident='classes')
html.append('''<script>document.getElementById("order").onchange=function(){
const body=document.querySelector("#classes tbody"),k=Number(this.value);
const value=r=>parseFloat(r.cells[k].textContent);
body.append(...Array.from(body.rows).sort((a,b)=>value(a)-value(b)||Number(a.cells[0].textContent)-Number(b.cells[0].textContent)));
}</script>''')
heading('06　复核与边界')
para('本报告只衡量这批裁剪后的静态标志图像。分组、尺寸和误判分析均来自同一份预测。结果不能外推到街景目标检测、视频跟踪或其他标志体系。')
para('从项目根目录执行以下命令可直接核对已有预测并重建报告，无需再次推理。confusion.csv 的行是真实类别，列为预测类别。errors.csv 列出了所有误判的文件名与类别。')
code('python -B validation/evaluate.py\npython -B validation/report.py')
para('本次实际推理命令如下。原始输出受到防覆盖保护。')
code('python -B .\\predict.py .\\GTSRB-test -j 6 -o .\\validation\\predictions.csv')
para('以下为推理源码、预测文件和真值文件的 SHA-256。')
code((ROOT/'SHA256SUMS').read_text().strip()+'\n'+run['sha256'].lower()+'  predictions.csv\n'+metrics['ground_truth_sha256']+'  GT-final_test.csv')
html.append('</main></html>')
(OUT/'实验报告.md').write_text('\n'.join(md),encoding='utf-8')
(OUT/'实验报告.html').write_text('\n'.join(html),encoding='utf-8')
