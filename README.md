# AMN-ARMA · Multiplex graph representation learning

同一批节点可以同时存在多种关系。每种关系分别学习图滤波器，再按节点分配跨层权重，得到一份可复用的节点表示。

Learn joint node embeddings in attributed multiplex graphs with ARMA filters.

[![CPU checks](https://github.com/chrisxu003/amn-arma/actions/workflows/test.yml/badge.svg)](https://github.com/chrisxu003/amn-arma/actions/workflows/test.yml)

## 快速运行

在仓库根目录使用 Python 3.11 虚拟环境。以下命令安装 CPU 版 PyTorch，运行示例并执行测试。无需下载研究数据或预训练权重。

```bash
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m amn_arma --input examples/multiplex.json --epochs 10 --output outputs/nodes.json
python -m pytest -q
```

## 输入与输出

[示例](examples/multiplex.json) 将 9 个节点排成三行三列，两层关系分别连接同行与同列的邻居。

| JSON 字段 | 约束 |
| --- | --- |
| `features` | 每行一个节点，所有关系共用这份有限数值矩阵，行号从 0 开始 |
| `relations` | 至少两种具名关系，每种关系对应一个由节点编号对组成的非空列表 |

程序对各层分别去重、补全反向边并拒绝自环。每层须包含可用于负采样的未连边节点对。特征行号必须在所有关系间对齐。

1. [关系层](src/amn_arma/models/layers/arma_layer.py) 组合 ARMA 卷积、残差和特征保留门控。
2. [跨层注意力](src/amn_arma/models/layers/inter_layer_attention.py) 为每个节点计算各关系层的融合权重。
3. [训练](src/amn_arma/training.py) 在各层采样正负节点对，逐步提高对齐和多样性项的权重，同时约束平均注意力的熵。多样性项使用嵌入坐标的方差、相邻坐标差和幅值作为统计代理。

`outputs/nodes.json` 中的 `embeddings` 为逐行归一化的 8 维表示，`attention` 每行对应一个节点，各列顺序与 `relations` 一致。示例输出形状分别为 `9 × 8` 和 `9 × 2`。输出文件采用独占创建，重复运行请指定新路径或移除 `--output`。

## 使用边界

该入口在整张输入图上训练。做链路预测时，请在训练前划出评估边并单独设计负采样。训练损失和关系权重只描述本次表示学习过程。图卷积仍需完整邻接信息。

## 相关论文

Xu, Z., Li, J., Moulitsas, I. *Representation learning for attributed multiplex networks: a graph signal processing approach using adaptive ARMA filters*. Data Mining and Knowledge Discovery, 2026, 40(5), 79.

本仓库聚焦编码器、训练和表示导出。合成图不承载论文基准结果。
