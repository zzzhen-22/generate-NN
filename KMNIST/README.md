# KMNIST 手工定参网络

**验证准确率 75.24%（7,524 / 10,000），宏平均 F1 为 75.26%。** 目视观察 1,160 张训练图后，手工绘制 291 组字形并给定网络参数。未训练、未加载现成权重，首次运行后未调整参数。模型在验证集交付前已冻结。

[实验报告](validation/实验报告.md) · [交互混淆矩阵（下载后离线打开）](validation/viewer.html) · [各类指标](validation/metrics.csv) · [逐样本预测](validation/predictions.csv) · [2,476 个错例](validation/errors.csv)

## 数据与记录

- [KMNIST](KMNIST/) 包含 60,000 张训练图、标签和假名映射。[observations](observations/) 保存定参时查看的样本拼图。
- [KMNIST-test](KMNIST-test/) 包含 10,000 张验证图和标签。原始 IDX 与 gzip 是同一份数据的两种存储形式，解压后逐字节一致。
- [validation](validation/) 包含完整评测记录、分析脚本和离线查看器。[SHA256SUMS](SHA256SUMS) 记录首次推理前冻结的网络代码和笔画参数摘要。

数据来自实验提供的 Kuzushiji-MNIST 本地副本。本目录保留原始图像和标签文件，拼图和查看器使用了这些图像。数据署名为 Kuzushiji-MNIST dataset（CODH），改编自 NIJL 等机构的 Kuzushiji Dataset。数据集说明、许可及引用方式见 [ROIS-CODH 的 KMNIST 项目](https://github.com/rois-codh/kmnist)。

## 离线测试

在本 README 所在目录运行下面的命令。推理需要 Python 3.10+、NumPy、同目录的 `manual_net.py` 和 `strokes.txt`。样本观察图和训练文件均不参与推理。原始 IDX 和后缀为 `.gz` 的压缩 IDX 均可。省略 `--labels` 即可盲测。输出文件须为新文件。

```powershell
python -B ./manual_net.py ./KMNIST-test/t10k-images-idx3-ubyte --out ./predictions.csv --labels ./KMNIST-test/t10k-labels-idx1-ubyte
```

预测 CSV 按输入顺序给出从 0 起的行号、类别编号和假名。传入标签后，程序在预测完成后读取标签，打印准确率与混淆矩阵，行是真实类别，列是预测类别。编号顺序为 0 お、1 き、2 す、3 つ、4 な、5 は、6 ま、7 や、8 れ、9 を。

Python 接口为 `ManualNet().predict(images)`。输入形状为 (N, 28, 28)，类型为 uint8，黑底亮字，0 表示背景，255 表示最亮。调用 `scores` 可取每个类别的相似度，分数未经概率校准。

## 参数如何给定

1. 按标签浏览训练图。每类先看前 32 张，再看另一组 84 张。第二组在类内的零基起点依次为 310、310、337、337、703、703、1320、1320、2121、2121。观察图在 `observations` 中。按目视辨认的常见笔形和异体写法，手写 291 组折线。没有程序抽取轮廓、计算类均值、搜索参数或保存样本作为权重。
2. `strokes.txt` 中每行一个字形，每个四位数的前两位为横坐标，后两位为纵坐标。原点为左上角，范围 00 到 27。`/` 表示提笔，`~` 给少见写法加 −0.016 的固定偏置。类别顺序对应训练集提供的映射表。
3. `manual_net.py` 中手定 13 个仿射矩阵和 3 个笔画半径。用到线段的距离生成抗锯齿笔画，按固定公式展开为 11,349 个隐藏单元的权重。没有随机初始化、损失函数、迭代优化或从数据估计的系数。
4. 输入与手绘字形共用固定卷积编码。先平滑和取横纵差分，再合成 8 个有向滤波器并经抑制和 ReLU。两套坐标保留原始布局及按单图墨迹分布调整后的布局。三组高斯池化网格分别为 6×6、6×6 和 4×4，每格含 8 个有向通道、4 个无向通道及 1 个墨量通道。幂压缩和归一化后共 1,144 维。
5. 全连接层做内积，每种手绘字形的 39 个变体经 Maxout 只保留最高分。每类取响应最高的三种字形，以 0.65、0.23、0.12 加权，分数最大的类别获选。

手绘覆盖有限，尤其是相近的草书和缺笔字形。定稿文件的 SHA-256 可在 PowerShell 中用 `Get-FileHash -LiteralPath .\manual_net.py, .\strokes.txt` 核对。另装 Pillow 后可运行 `python -B ./validation/audit.py`，从归档预测复核指标并重建交互页面。
