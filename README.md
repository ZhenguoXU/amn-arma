# AMN-ARMA · 多层图上的自适应滤波与表示学习

[![CPU checks](https://github.com/chrisxu003/amn-arma/actions/workflows/test.yml/badge.svg)](https://github.com/chrisxu003/amn-arma/actions/workflows/test.yml)　[模型](src/amn_arma/models/amn_arma_model.py) · [训练目标](src/amn_arma/study.py) · [导出表示](QUICKSTART.md) · [复现实验](REPRODUCE.md)

*Adaptive ARMA filters for multiplex graph representation learning*

同一个用户在一层关系中处于密集群体内部，在另一层中却只与少数用户相连。若先把各层的边合并，模型就很难区分邻居来自哪一种关系。AMN-ARMA 为每层保留独立的节点表示，再学习同一节点应如何组合不同关系的信息。

模型保留两类输出。**分层表示**用于检验一层学到的结构能否帮助预测另一层的关系，**融合表示**用于节点聚类。跨层链路预测是检验表示质量的一个下游任务。

**完整 Bitcoin-OTC 网络上的对照**　[查看 5,881 个节点的 12 个方向及 ARMA 对照](PAPER_REPRODUCTION.md)。在共用留出节点对的条件下，三个种子的平均 ROC-AUC 为 0.8612 和 0.8225。该实验沿用历史分层规则，层间存在重叠。下面的 461 节点案例改用互斥评分区间，单独展示迁移方向为何重要。

## 读懂 12 个迁移方向

Bitcoin-OTC 案例仅保留两端原始编号都不超过 500 的记录，共 461 个节点。按无向节点对的最新评分分成四个互斥关系层，跳过零评分。下表展示固定编码器后，使用某一层的节点表示预测另一层留出边的 ROC-AUC。行是表示来源，列是预测目标。每格为种子 7、19、42 的平均值。

| 源层 ↓ / 目标层 → | 负分 | 1 分 | 2 分 | ≥ 3 分 |
| --- | ---: | ---: | ---: | ---: |
| 负分 | — | 0.7816 | 0.7854 | 0.8242 |
| 1 分 | 0.7585 | — | 0.7624 | 0.8820 |
| 2 分 | 0.7926 | 0.7911 | — | 0.8921 |
| ≥ 3 分 | 0.9635 | 0.7864 | 0.7891 | — |
| 目标层度乘积基线 | 0.7619 | 0.7451 | 0.7326 | 0.7833 |

**读矩阵时先固定一列。** 以 ≥ 3 分层为目标，换用负分层、1 分层和 2 分层的表示，区分度分别为 0.8242、0.8820 和 0.8921。三项比较使用同一批目标测试对。反过来，负分层作为目标时，每个种子平均只有 14 个测试对，最高的 0.9635 对样本划分尤其敏感。

每个方向权重相同，12 个方向的宏平均 ROC-AUC 为 **0.8174**，度乘积为 **0.7557**。编码器训练时看过所有关系层的训练边，实验衡量的是已知层之间的表示复用。新关系完全不可见时的泛化能力需另行验证。

## 模型如何同时保留差异和共性

### 层内滤波

先对同一份节点特征做关系专属的线性投影，再在每一层的邻接结构上分别执行 [ARMAConv](src/amn_arma/models/layers/arma_layer.py)。用 X 表示某一关系层的输入投影，U 表示该层递归图滤波的输出。层内表示包含三部分。

```math
H = \alpha\,\mathrm{ReLU}(U) + \beta(X-U) + s\,g\,[w(U)\odot X]
```

α 和 β 分别调节图上传播的信息和输入与滤波结果之间的残差。第三项用特征权重 w 和可学习系数 g 保留输入。稀疏层的密度因子 s 更大，输入特征的保留项也随之增强。每层有独立的滤波器、系数和门控参数。

### 跨层融合

[跨层注意力](src/amn_arma/models/layers/inter_layer_attention.py)先对各层表示做门控和归一化，再通过三个可学习通道重加权。随后对**每个节点**分别计算各关系层的权重，做加权求和，并加上各层均值的残差项。平均注意力的熵用于约束权重长期集中在少数层的现象。

这里的通道权重由网络学习。多样性约束使用嵌入坐标的方差、相邻坐标绝对差和平均绝对值作为[统计代理](src/amn_arma/training.py)。这些量没有经过图拉普拉斯特征分解，不能直接读作三个频带的实测能量。

### 分阶段优化

训练始终使用各层正负节点对约束融合表示，对相似度较高的负例赋予更大权重。训练进度达到 30% 和 70% 时，逐步提高另外三项的权重。

| 约束 | 作用 | 三阶段权重 |
| --- | --- | --- |
| 跨层对齐 | 拉近同一节点在不同层的表示，用错位节点作对照 | 0.10 → 0.20 → 0.30 |
| 多样性 | 降低不同层统计特征的重合程度 | 0.05 → 0.10 → 0.20 |
| 注意力熵 | 鼓励整体使用多个关系层 | 0.02 → 0.05 → 0.10 |

## 两种评估如何隔离训练信息

**关系迁移。** 先在所有层的无向节点对并集上留出约 20%，跨层同时移除同一测试对，并为测试负例预留独立集合。Bitcoin 节点特征中的分层度数只使用剩余边计算。冻结编码器后，取源层两个端点表示的逐维积与绝对差，拼接后在目标层的训练对上拟合独立逻辑回归分类器。[划分测试](tests/test_transfer.py)覆盖跨层泄漏检查。

**节点聚类。** 在融合表示上构造高斯相似度矩阵，再执行谱聚类。Bitcoin 案例没有社区真值，三簇的平均轮廓系数为 0.2894。带标签的内置图额外报告 NMI 和 ARI。当前聚类路径要存储节点数平方级的相似度矩阵。

## 复算与导出

在仓库根目录使用 Python 3.11 虚拟环境和新的输出目录。以下四轮训练使用内置四层图。

```bash
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c constraints-cpu.txt -e ".[dev]"
python -m pytest -q
python -m amn_arma.research --epochs 4 --seeds 7 19 42 --out outputs/reference
python -m amn_arma.research --out outputs/reference --verify
```

复验时追加 `--reference benchmarks/reference.json` 可比较[内置图结果](benchmarks/reference.json)。要复算上面的矩阵，请按[数据准备和 60 轮训练命令](REPRODUCE.md)运行 Bitcoin-OTC。每个种子的 `evaluation.directions` 保存每个方向的样本数、ROC-AUC、AP 和基线。下列代码从原始报告重建各格均值。

```python
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

runs = json.loads(Path("outputs/case/report.json").read_text(encoding="utf-8"))["runs"]
scores = defaultdict(list)
for run in runs:
    for row in run["evaluation"]["directions"]:
        scores[row["source"], row["target"]].append(row["roc_auc"])
for (source, target), values in scores.items():
    print(source, "→", target, round(mean(values), 4))
```

[逐种子宏平均记录](benchmarks/case.json)使用上述评分分层。该定义与原研究的关系构建方式不同，数值仅对应本仓库的协议。

**相关论文**

Xu, Z., Li, J., Moulitsas, I. *Representation learning for attributed multiplex networks: a graph signal processing approach using adaptive ARMA filters*. Data Mining and Knowledge Discovery, 2026, 40(5), 79.
