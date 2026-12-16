import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import ARMAConv

"""ARMA layer implementation for graph neural networks with adaptive filtering."""


class ARMA_Layer(torch.nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        layer_id=0,
        total_layers=None,
        num_stacks=1,
        num_layers=2,
        dropout=0.25,
        graph_stats=None,
    ):
        """
        ARMA_Layer: 基于 ARMA 滤波器的 GNN 层，添加自适应参数初始化和信息保存增强机制
        :param in_channels: 输入维度
        :param out_channels: 输出维度
        :param layer_id: 当前层在模型中的ID
        :param total_layers: 模型中的总层数
        :param num_stacks: 独立 filter 组数
        :param num_layers: ARMA递归层数
        :param dropout: Dropout 比例
        :param graph_stats: 图结构统计特征，用于自适应参数初始化
        """
        super(ARMA_Layer, self).__init__()

        self.layer_id = layer_id
        self.total_layers = total_layers

        # 计算多样化的初始参数值，增强对不同频率的区分能力
        alpha_init, beta_init = self._compute_adaptive_init(layer_id, total_layers, graph_stats)

        # ARMA 卷积 - 保持原有参数不变
        self.arma_conv = ARMAConv(
            in_channels=in_channels,
            out_channels=out_channels,
            num_stacks=num_stacks,
            num_layers=num_layers,
            dropout=dropout,
            act=F.relu,
            shared_weights=True,
        )

        # 让模型自适应滤波器类型，使用多样化初始值
        self.alpha = nn.Parameter(torch.ones(1) * alpha_init)
        self.beta = nn.Parameter(torch.ones(1) * beta_init)

        # 线性层，确保最终维度匹配
        self.linear = nn.Linear(out_channels, out_channels)

        # 新增: 信息保存增强门控机制
        self.info_gate = nn.Parameter(torch.ones(1) * 0.5)

        # 新增: 特征重要性感知
        self.feature_importance = nn.Sequential(
            nn.Linear(out_channels, out_channels // 4),
            nn.ReLU(),
            nn.Linear(out_channels // 4, out_channels),
            nn.Sigmoid(),
        )

    def _compute_adaptive_init(self, layer_id, total_layers, graph_stats=None):
        """
        计算自适应初始参数，基于层位置和图结构特性
        优化目标：确保不同层有多样化的频率响应模式，同时保持通用性
        """
        # 基础设置：确保频率多样性
        if total_layers is not None and total_layers > 1:
            # 分布层在频率空间中：使用余弦函数创建平滑多样性
            rel_position = layer_id / max(1, total_layers - 1)
            # 修改: 不再使用简单的sin/cos，而是创建更多样的频率分布
            # 通过不同相位偏移确保各层关注不同频段
            phase = rel_position * math.pi + (math.pi / 4) * (layer_id % 4)
            alpha_init = 0.5 + 0.45 * math.sin(phase)
            beta_init = 0.5 + 0.45 * math.cos(phase)
        else:
            # 单层情况
            alpha_init = 0.5
            beta_init = 0.5

        # 如果有图结构信息，进一步优化初始值
        if graph_stats is not None:
            try:
                # 使用图密度信息微调参数
                if "density" in graph_stats:
                    density_factor = min(1.0, graph_stats["density"] * 10)
                    # 高密度图倾向于更关注低频信息
                    alpha_init = alpha_init * (1.0 - 0.2 * density_factor)
                    beta_init = beta_init * (1.0 + 0.2 * density_factor)

                # 使用平均度信息
                if "avg_degree" in graph_stats:
                    degree_factor = min(1.0, graph_stats["avg_degree"] / 10)
                    # 调整滤波器特性
                    alpha_init = alpha_init * (1.0 + 0.1 * degree_factor)
            except:
                # 出错时回退到默认值
                pass

        # 确保参数在合理范围内
        alpha_init = max(0.1, min(0.9, alpha_init))
        beta_init = max(0.1, min(0.9, beta_init))

        return alpha_init, beta_init

    def forward(self, x, edge_index, batch_size=None):
        """
        :param x: (num_nodes, in_channels) 节点特征
        :param edge_index: (2, num_edges) 图的边索引
        :param batch_size: 可选的批处理大小，用于处理大图
        :return: (num_nodes, out_channels) 经过 ARMA 传播后的节点表示
        """
        # 计算ARMA卷积
        x_arma = self.arma_conv(x, edge_index)

        # 维度调整（如果需要）
        if x.shape[1] != x_arma.shape[1]:
            x_orig = self.linear(x)
        else:
            x_orig = x

        # 计算特征重要性权重 - 用于自适应信息保存
        if x_arma.shape[0] > 100000 and batch_size is not None:
            # 对大图使用批处理
            importance_weights = torch.zeros_like(x_arma)
            for i in range(0, x_arma.shape[0], batch_size):
                end_idx = min(i + batch_size, x_arma.shape[0])
                batch = x_arma[i:end_idx]
                importance_weights[i:end_idx] = self.feature_importance(batch)
        else:
            importance_weights = self.feature_importance(x_arma)

        # 自适应滤波器组合 - 新增特征重要性加权
        # alpha参数控制ARMA输出的影响，beta控制残差连接（信息保存）
        # info_gate参数进一步控制重要特征的保留比例
        x_filtered = self.alpha * F.relu(x_arma)
        x_residual = self.beta * (x_orig - x_arma)

        # 使用门控机制增强信息保存 - 对重要特征赋予更高权重
        x_preserved = self.info_gate * importance_weights * x_orig

        # 组合最终输出
        # 增强稀疏层信息保存
        edge_density = edge_index.shape[1] / (x.shape[0] ** 2)
        preservation_boost = max(1.0, 0.2 / (edge_density + 0.01))  # 稀疏层获得更高增强
        x_preserved = x_preserved * preservation_boost
        x = x_filtered + x_residual + x_preserved
        return x
