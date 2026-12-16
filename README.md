# AMN-ARMA · Multiplex graph representation learning

[![CPU checks](https://github.com/chrisxu003/amn-arma/actions/workflows/test.yml/badge.svg)](https://github.com/chrisxu003/amn-arma/actions/workflows/test.yml)

训练一个多关系编码器，在固定表示上检验 12 个有向层间迁移任务，并独立评估融合表示的聚类结构。

Learn joint node embeddings in attributed multiplex graphs with ARMA filters.

[核心模型](src/amn_arma/models/amn_arma_model.py) · [实验实现](src/amn_arma/study.py) · [复验指南](REPRODUCE.md) · [基础示例](QUICKSTART.md) · [关键测试](tests/test_transfer.py)

## 四层图上的跨层预测与谱聚类

**Bitcoin-OTC**

Bitcoin-OTC 中保留两端原始编号均不超过 500 的记录，得到 461 个节点。按无向节点对取最新评分，跳过零评分。下表是当前实现的独立实验结果，训练 60 轮，使用 7、19、42 三个种子。数值为跨种子均值和总体标准差。

| 指标 | 均值 | 标准差 |
| --- | ---: | ---: |
| 12 个方向宏平均 ROC-AUC | 0.8174 | 0.0145 |
| 度乘积宏平均 ROC-AUC | 0.7557 | 0.0009 |
| 12 个方向宏平均 AP | 0.8341 | 0.0143 |
| 轮廓系数 | 0.2894 | 0.0346 |

本次四层子集的宏平均区分度高于度乘积。方向之间的样本数不同，报告保留每个方向的正负样本总数和单独指标。不同分层与输入特征会改变任务难度。谱聚类需要稠密的节点相似度矩阵。

[查看逐种子记录](benchmarks/case.json) · [数据要求与评估口径](REPRODUCE.md)

## 从安装到复验

在仓库根目录使用干净的 Python 3.11 虚拟环境。以下命令使用带已知社区的四层生成图，无需下载研究数据。四轮短训练用于检查数值可复现性。上表的实际数据实验另见[完整命令](REPRODUCE.md)。

```bash
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c constraints-cpu.txt -e ".[dev]"
python -m pytest -q
python -m amn_arma.research --epochs 4 --seeds 7 19 42 --out outputs/reference
python -m amn_arma.research --out outputs/reference --verify
```

训练保存每个种子的模型与 `report.json`。最后一条命令在新进程中加载检查点，重新计算评估结果，发生偏差时以非零状态退出。要与已提交的[数值基准](benchmarks/reference.json)核对，可在最后一条命令末尾加 `--reference benchmarks/reference.json`。

## 研究范围

此处记录本仓库的评估协议和本次 CPU 实验。原始研究数据、历史权重与整套论文对照实验未随仓库分发。

## 相关研究

Xu, Z., Li, J., Moulitsas, I. *Representation learning for attributed multiplex networks: a graph signal processing approach using adaptive ARMA filters*. Data Mining and Knowledge Discovery, 2026, 40(5), 79.
