# SignNet 手工固定权重分类器

在 GTSRB 最终测试集上，冻结模型的首次推理正确分类 **11,492 / 12,630** 张图片，Top-1 准确率为 **90.99%**，宏平均 F1 为 **89.35%**。模型根据训练图像的外观手工设计，没有训练、下载现成权重或在推理后调参。

[实验报告](validation/实验报告.md) · [离线 HTML 报告（下载后打开）](validation/实验报告.html) · [逐图预测](validation/predictions.csv) · [分类指标](validation/classes.csv) · [混淆矩阵](validation/confusion.csv) · [1,138 张错例清单](validation/errors.csv)

面向 GTSRB 的单标志图像，输出 0 至 42 的 ClassId。要求图片保留与训练集相近的外框留白。网络只接收像素和图像尺寸，不读取标注框、类别目录、文件名特征或训练样本。

## 数据与复核

本目录保留实验使用的 German Traffic Sign Recognition Benchmark 本地副本。数据由德国波鸿鲁尔大学 Institut für Neuroinformatik 的 GTSRB 项目提供。原始说明和标签分别位于 [训练目录](GTSRB/) 和 [测试目录](GTSRB-test/)。数据来源与竞赛使用说明见 [训练集说明](GTSRB/Readme-Images.txt) 和 [最终测试集说明](GTSRB-test/Readme-Images-Final-test.txt)。最终测试集仅用于冻结后的评测。

| 数据 | 图片数 | 图像压缩包 | 标注 |
|---|---:|---|---|
| 训练集 | 39,209 | train-01.zip 至 train-24.zip | 43 份逐类 CSV |
| 最终测试集 | 12,630 | test-01.zip 至 test-08.zip | [GT-final_test.csv](GTSRB-test/GT-final_test.csv) |

[data](data/) 下的 32 个 ZIP 各自独立，保存原始 PPM 字节及相对路径。[压缩包校验清单](data/SHA256SUMS) 与 [模型冻结清单](SHA256SUMS) 分开记录。以下命令在仓库的本子目录中执行。还原脚本仅依赖 Python 3.10 以上版本的标准库，遇到同名但内容不同的文件会停止。

```bash
python restore_data.py --check
python restore_data.py
```

仅复核评测时可用 `python restore_data.py test` 只还原测试图片。以下命令直接依据已保存的预测核算指标并重建报告，不会调用模型。需要 NumPy 和 Pillow。

```bash
python validation/evaluate.py
python validation/report.py
```

## 冻结范围

设计时离线浏览了训练图和 CSV 标注，检查了图像尺寸与留白，并将部分样本放大后观察笔画。现存的 inspection.png 是观察用的拼图，按行从左到右编号，部分样本做了灰度对比度拉伸。它不参与推理。

所有笔画、卷积核生成公式、连接、系数和几何变换均由人工指定。未从样本提取权重，未使用外部权重、现成字体或网络资源。冻结之前只核对源码和文件摘要，没有试跑。测试集加入后，先保存全部预测并记录摘要，再独立读取标注计算指标。推理前后源码哈希一致。

SHA256SUMS 覆盖 glyphs.py、signnet.py 和 predict.py。首次测试前可在当前目录用 PowerShell 核验文件内容。换行符变化也会影响摘要。

```powershell
Get-Content -LiteralPath .\SHA256SUMS | ForEach-Object {
    $hash, $path = $_ -split '  ', 2
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash -ne $hash) {
        throw "Hash mismatch for $path"
    }
}
```

## 网络计算

1. **手工空间权重**。glyphs.py 用线段、多边形、圆弧等几何元素描述标志。每类使用两个样式槽位及两种模糊尺度，部分槽位共享图形。高分辨率图形经固定采样、掩膜和中心化得到两通道卷积核。
2. **输入层**。按原图尺寸估计每侧留白为 5 像素和该边长度的 1/12 中的较大值，并为小图限制裁剪量。取含周边余量的 72×72 图像。固定色彩混合产生亮度、红、蓝、黄四个响应。亮度经平方根压缩，局部细节由两种窗口的均值卷积、残差和 tanh 得到。
3. **粗分类**。对 81 种固定位置、比例和角度组合做双线性采样。每个 24×24 视图共享同一组权重。掩膜内的归一化卷积用矩阵乘法实现，每个核输出一个标量。固定线性层融合亮度、细节及部分标志的内部图案响应，加入分区颜色响应和位置惩罚，再做最大池化。
4. **类内细分**。粗分类的最高分决定分组。多类别组使用 429 种固定变换和 26×26 局部卷积核细分。两位限速牌额外比较左侧数字，交通灯标志额外比较三个灯位的红色响应。分组结果固定后，细分层只能改变组内排序。输出的 43 个分值不能解释为概率。

## 离线推理

使用 Python 3.10 以上版本、NumPy 和 Pillow。设计时本地检测到 NumPy 2.5.5、Pillow 13.0.0。无需下载其他文件。

```powershell
python .\predict.py .\GTSRB-test -j 6 -o .\predictions-new.csv
```

先还原测试图片。也可指定单个图像文件。默认使用一个进程，省略 -o 时输出到标准输出。目录模式递归扫描图片，因此请指向测试图像子目录。结果使用 UTF-8 编码和分号分隔，首行为 `Filename;ClassId`，文件名为相对路径。已有输出文件不会被覆盖。

极暗、强反光、明显运动模糊和小尺寸图像可能丢失关键笔画。严重偏离训练集构图的输入也可能导致分组错误。测试时保留冻结文件，先生成预测，再独立对照真值统计指标。
