import numpy as np
import torch
import torch.nn as nn

from amn_arma.models.layers.arma_layer import ARMA_Layer
from amn_arma.models.layers.inter_layer_attention import EnhancedInterLayerAttention


class AMN_ARMA_Model(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, use_gumbel=False):
        """
        AMN_ARMA_Model: 基于 ARMA 滤波器的多层属性图表示学习模型，添加高效计算策略
        :param in_channels: 输入特征维度
        :param hidden_channels: 隐藏层维度
        :param out_channels: 输出特征维度
        :param num_layers: ARMA 层数
        :param use_gumbel: 是否使用 Gumbel Softmax 进行层间注意力
        """
        super(AMN_ARMA_Model, self).__init__()

        self.num_layers = num_layers
        self.hidden_channels = hidden_channels
        self.use_gumbel = use_gumbel
        self.large_graph_threshold = 100000  # 定义大规模图的阈值

        # 层特定的属性变换（MLP）
        self.layer_transforms = nn.ModuleList(
            [nn.Linear(in_channels, hidden_channels) for _ in range(num_layers)]
        )

        # 首次前向传播时估计图统计量
        self.graph_stats = None

        # ARMA 层 - 添加自适应参数
        self.convs = nn.ModuleList(
            [
                ARMA_Layer(hidden_channels, hidden_channels, layer_id=i, total_layers=num_layers)
                for i in range(num_layers)
            ]
        )

        # 增强版跨层注意力机制
        self.attention = EnhancedInterLayerAttention(
            hidden_channels, num_layers, use_gumbel=use_gumbel
        )

        # 最终线性层
        self.fc = nn.Linear(hidden_channels, out_channels)

        # 优化: 层间权重矩阵初始化 - 更强调多样性
        alpha_matrix = torch.ones(num_layers, num_layers) * 0.5
        # 使用改进的初始化策略确保更好的互补性
        for i in range(num_layers):
            for j in range(num_layers):
                if i == j:
                    # 自身交互权重高
                    alpha_matrix[i, j] = 0.8
                else:
                    # 层间距离因子
                    distance = abs(i - j) / max(1, num_layers - 1)  # 归一化距离
                    # 使用余弦平滑衰减，确保更一致的多样性
                    phase = distance * np.pi
                    alpha_matrix[i, j] = 0.6 * np.cos(phase) + 0.2  # 范围从0.2到0.8

        self.alpha_matrix = nn.Parameter(alpha_matrix)

        # 新增: 批处理大小追踪器，用于大规模图
        self.adaptive_batch_size = 10000  # 默认批处理大小

    def _estimate_graph_statistics(self, edge_index_list, num_nodes):
        """
        估计图的统计特性，用于自适应参数调整
        """
        if self.graph_stats is not None:
            return self.graph_stats

        stats = {}

        # 合并所有层的边计算总体图统计量
        total_edges = sum(edge.shape[1] for edge in edge_index_list)

        # 计算图密度 (用于ARMA参数调整)
        max_possible_edges = num_nodes * (num_nodes - 1)
        stats["density"] = total_edges / max_possible_edges if max_possible_edges > 0 else 0

        # 计算平均度
        stats["avg_degree"] = total_edges / num_nodes if num_nodes > 0 else 0

        # 为每层计算统计量
        stats["models"] = []
        for i, edge_index in enumerate(edge_index_list):
            layer_edges = edge_index.shape[1]
            layer_stats = {
                "edges": layer_edges,
                "density": layer_edges / max_possible_edges if max_possible_edges > 0 else 0,
                "avg_degree": layer_edges / num_nodes if num_nodes > 0 else 0,
            }
            stats["models"].append(layer_stats)

        self.graph_stats = stats
        return stats

    def forward(self, x, edge_index_list, return_all_layers=False, return_attn_weights=False):
        """
        前向传播方法 - 增强安全性，处理不一致大小的层
        """
        # 验证输入边索引列表的长度与模型层数匹配
        if len(edge_index_list) != self.num_layers:
            raise ValueError(
                f"Edge index list length ({len(edge_index_list)}) does not match model layers ({self.num_layers})"
            )

        num_nodes = x.size(0)

        # 更新图统计信息（如果尚未计算）
        if self.graph_stats is None:
            self._estimate_graph_statistics(edge_index_list, num_nodes)

        # 确定是否需要批处理
        use_batching = num_nodes > self.large_graph_threshold
        batch_size = self.adaptive_batch_size if use_batching else None

        layer_outputs = []

        # 按关系层映射输入特征
        for l in range(self.num_layers):
            # 安全检查: 验证边索引有效性
            if edge_index_list[l].nelement() > 0:  # 只有当有边时才检查
                max_idx = edge_index_list[l].max().item()
                if max_idx >= num_nodes:
                    raise ValueError(
                        f"第{l}层的边索引超出范围: 最大索引 {max_idx}, 但节点数只有 {num_nodes}"
                    )

            # 第一步：让 `X` 适应该层的拓扑
            x_l = self.layer_transforms[l](x)

            # 检查 edge_index_list[l] 是否正确
            if edge_index_list[l].shape[0] != 2:
                raise ValueError(
                    f"第{l}层的边索引形状错误: {edge_index_list[l].shape}, 应为 (2, num_edges)"
                )

            # 第二步：ARMA 滤波，传递批处理大小
            try:
                x_l = self.convs[l](x_l, edge_index_list[l], batch_size=batch_size)
            except RuntimeError as e:
                # 向上传递异常，但添加更多上下文信息
                raise RuntimeError(
                    f"处理第{l}层时ARMA卷积失败 - 边索引形状: {edge_index_list[l].shape}, "
                    f"特征形状: {x_l.shape}, 错误: {str(e)}"
                ) from e

            layer_outputs.append(x_l)

        # 第三步：跨层融合，传递批处理大小
        final_embedding, attn_weights, entropy = self.attention(
            layer_outputs, batch_size=batch_size
        )

        # 返回所需结果
        if return_all_layers and return_attn_weights:
            return final_embedding, layer_outputs, attn_weights
        elif return_all_layers:
            return final_embedding, layer_outputs
        elif return_attn_weights:
            return final_embedding, attn_weights
        else:
            return self.fc(final_embedding)

    def get_embeddings(self, x, edge_index_list):
        """获取节点嵌入 - 保持不变"""
        if len(edge_index_list) != self.num_layers:
            raise ValueError(
                f"Edge index list length ({len(edge_index_list)}) does not match model models ({self.num_layers})"
            )

        final_embedding, _ = self.forward(
            x, edge_index_list, return_all_layers=False, return_attn_weights=True
        )
        return final_embedding
