import math

import torch
import torch.nn as nn
import torch.nn.functional as F

"""Enhanced inter-layer attention mechanism for multi-layer graph neural networks."""


class EnhancedInterLayerAttention(nn.Module):
    def __init__(self, hidden_channels, num_layers, use_gumbel=False):
        """
        增强版跨层注意力机制：自适应融合不同频率成分的图信息，添加均衡机制
        :param hidden_channels: 隐藏层维度
        :param num_layers: 总层数
        :param use_gumbel: 是否使用 Gumbel Softmax
        """
        super(EnhancedInterLayerAttention, self).__init__()

        self.num_layers = num_layers
        self.hidden_channels = hidden_channels
        self.use_gumbel = use_gumbel

        # 门控机制
        self.gate_fc = nn.ModuleList(
            [nn.Linear(hidden_channels, hidden_channels) for _ in range(num_layers)]
        )

        # 优化: 轻量级频率特性感知组件
        self.frequency_encoder = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_channels, hidden_channels // 8),
                    nn.ReLU(),
                    nn.Linear(hidden_channels // 8, 3),  # 提取低、中、高频特性指标
                )
                for _ in range(num_layers)
            ]
        )

        # 优化: 多通道注意力，使用更高效的计算
        self.freq_attn = nn.ModuleList(
            [
                nn.Linear(hidden_channels, 3)
                for _ in range(num_layers)  # 3个通道：低、中、高频
            ]
        )

        # 优化: 效率更高的频率特性融合层
        self.freq_fusion = nn.Linear(hidden_channels * 3, hidden_channels)

        # 优化: 层级注意力计算，增加熵正则化机制
        self.attn_fc = nn.Linear(hidden_channels, 1)
        self.softmax = nn.Softmax(dim=1)

        # 残差连接权重和层归一化
        self.residual_weight = nn.Parameter(torch.tensor(0.5))
        self.layer_norm = nn.LayerNorm(hidden_channels)

        # 优化: 可学习温度参数，用于控制注意力分布的平滑度
        self.temperature = nn.Parameter(torch.tensor(1.0))

        # 优化: 注意力均衡增强
        self.balance_weight = nn.Parameter(torch.tensor(0.1))

    def _estimate_frequency_characteristics(self, layer_embeddings, batch_size=None):
        """
        估计每层嵌入的频率特性，使用计算效率高的统计代理指标
        :param layer_embeddings: 层嵌入列表
        :param batch_size: 可选批处理大小，用于处理大图
        :return: 每层的频率特征
        """
        batch_freq_features = []

        for i, embed in enumerate(layer_embeddings):
            num_nodes = embed.size(0)

            # 高效计算频率特征
            if num_nodes > 100000 and batch_size is not None:
                # 分批处理大规模图
                node_features = torch.zeros(num_nodes, 3, device=embed.device)
                for j in range(0, num_nodes, batch_size):
                    end_idx = min(j + batch_size, num_nodes)
                    batch = embed[j:end_idx]
                    node_features[j:end_idx] = self.frequency_encoder[i](batch)
            else:
                # 直接计算频率特征
                node_features = self.frequency_encoder[i](embed)  # [num_nodes, 3]

            batch_freq_features.append(node_features)

        return batch_freq_features

    def _compute_statistical_frequency_features(self, embed):
        """
        使用高效的统计量作为频率代理特征
        :param embed: 节点嵌入
        :return: 频率特征
        """
        # 1. 计算方差 - 高方差通常对应高频信号
        var_feature = torch.var(embed, dim=1, keepdim=True)

        # 2. 计算局部差分 - 高梯度通常对应高频信号
        if embed.size(1) > 1:
            diff_feature = torch.mean(torch.abs(embed[:, 1:] - embed[:, :-1]), dim=1, keepdim=True)
        else:
            diff_feature = torch.zeros_like(var_feature)

        # 3. 计算平均绝对值 - 通常与信号能量相关
        mean_abs = torch.mean(torch.abs(embed), dim=1, keepdim=True)

        # 组合特征
        freq_features = torch.cat([var_feature, diff_feature, mean_abs], dim=1)

        # 简单归一化，避免数值不稳定
        freq_features = F.normalize(freq_features, p=2, dim=0)

        return freq_features

    def forward(self, layer_outputs, batch_size=None):
        """
        :param layer_outputs: List[Tensor], 每层GNN的输出, 形状为 (num_nodes, hidden_channels)
        :param batch_size: 可选批处理大小，用于处理大图
        :return:
            - final_embedding: (num_nodes, hidden_channels)
            - attn_weights: (num_nodes, num_layers)
            - entropy: 注意力熵值，用于监控和正则化
        """
        num_nodes = layer_outputs[0].shape[0]
        is_large_graph = num_nodes > 100000 and batch_size is not None

        # 1.  计算门控值，使用LayerNorm - 支持批处理
        gated_outputs = []
        for i in range(self.num_layers):
            if is_large_graph:
                # 分批处理大规模图
                gated_layer = torch.zeros_like(layer_outputs[i])
                for j in range(0, num_nodes, batch_size):
                    end_idx = min(j + batch_size, num_nodes)
                    batch = layer_outputs[i][j:end_idx]
                    gate_value = torch.sigmoid(self.gate_fc[i](batch))
                    gated_layer[j:end_idx] = self.layer_norm(gate_value * batch)
                gated_outputs.append(gated_layer)
            else:
                # 直接处理适中规模的图
                gated_value = torch.sigmoid(self.gate_fc[i](layer_outputs[i])) * layer_outputs[i]
                gated_outputs.append(self.layer_norm(gated_value))

        # 2.  估计每层的频率特性
        freq_features = self._estimate_frequency_characteristics(gated_outputs, batch_size)

        # 3.  多频率通道处理 - 支持批处理
        enhanced_outputs = []

        for i in range(self.num_layers):
            layer_output = gated_outputs[i]

            if is_large_graph:
                # 分批处理频率通道
                enhanced_layer = torch.zeros_like(layer_output)
                for j in range(0, num_nodes, batch_size):
                    end_idx = min(j + batch_size, num_nodes)
                    batch = layer_output[j:end_idx]

                    # 为每个频率通道分配不同权重
                    freq_weights = F.softmax(self.freq_attn[i](batch), dim=1)  # [batch_size, 3]

                    # 将嵌入根据不同频率通道加权
                    freq_channels = []
                    for k in range(3):  # 低、中、高频通道
                        channel_weight = freq_weights[:, k].unsqueeze(1)  # [batch_size, 1]
                        freq_channels.append(channel_weight * batch)

                    # 融合不同频率通道
                    multi_freq_output = torch.cat(
                        freq_channels, dim=1
                    )  # [batch_size, hidden_channels*3]
                    enhanced_layer[j:end_idx] = self.freq_fusion(multi_freq_output)

                enhanced_outputs.append(enhanced_layer)
            else:
                # 直接处理适中规模的图
                # 为每个频率通道分配不同权重
                freq_weights = F.softmax(self.freq_attn[i](layer_output), dim=1)  # [num_nodes, 3]

                # 将嵌入根据不同频率通道加权
                freq_channels = []
                for j in range(3):  # 低、中、高频通道
                    channel_weight = freq_weights[:, j].unsqueeze(1)  # [num_nodes, 1]
                    freq_channels.append(channel_weight * layer_output)

                # 融合不同频率通道
                multi_freq_output = torch.cat(
                    freq_channels, dim=1
                )  # [num_nodes, hidden_channels*3]
                enhanced_output = self.freq_fusion(
                    multi_freq_output
                )  # [num_nodes, hidden_channels]
                enhanced_outputs.append(enhanced_output)

        # 4.  计算层间注意力权重 - 支持批处理
        if is_large_graph:
            # 分批计算注意力
            attn_weights = torch.zeros(num_nodes, self.num_layers, device=layer_outputs[0].device)
            stacked_outputs = torch.zeros(
                self.num_layers, num_nodes, self.hidden_channels, device=layer_outputs[0].device
            ).transpose(0, 1)

            for i in range(0, num_nodes, batch_size):
                end_idx = min(i + batch_size, num_nodes)
                batch_stacked = torch.stack([out[i:end_idx] for out in enhanced_outputs], dim=1)
                attn_scores = self.attn_fc(batch_stacked).squeeze(-1)

                # 温度缩放
                attn_scores = attn_scores / self.temperature
                attn_weights[i:end_idx] = self.softmax(attn_scores)
                stacked_outputs[i:end_idx] = batch_stacked
        else:
            # 直接计算注意力
            stacked_outputs = torch.stack(
                enhanced_outputs, dim=1
            )  # [num_nodes, num_layers, hidden_channels]
            attn_scores = self.attn_fc(stacked_outputs).squeeze(-1)  # [num_nodes, num_layers]

            # 温度缩放避免注意力过度集中
            attn_scores = attn_scores / self.temperature
            attn_weights = self.softmax(attn_scores)  # [num_nodes, num_layers]

        # 5.  计算注意力熵，用于均衡不同层的贡献
        # 平均注意力权重
        avg_attn = torch.mean(attn_weights, dim=0)  # [num_layers]
        # 计算熵 - 值越高表示注意力分布越均匀
        entropy = -torch.sum(avg_attn * torch.log(avg_attn + 1e-10))

        # 优化: 注意力均衡 - 当熵太低时，调整注意力权重
        if entropy < math.log(self.num_layers) * 0.75:  # 如果熵低于理想情况的75%
            # 向均匀分布方向调整
            uniform_weight = 1.0 / self.num_layers
            balanced_weights = (
                1.0 - self.balance_weight
            ) * attn_weights + self.balance_weight * uniform_weight
            attn_weights = balanced_weights

            # 确保权重和为1
            attn_weights = attn_weights / attn_weights.sum(dim=1, keepdim=True)

        # 6.  计算最终融合表示
        if is_large_graph:
            # 分批计算加权和
            final_output = torch.zeros(
                num_nodes, self.hidden_channels, device=layer_outputs[0].device
            )
            for i in range(0, num_nodes, batch_size):
                end_idx = min(i + batch_size, num_nodes)
                final_output[i:end_idx] = torch.sum(
                    attn_weights[i:end_idx].unsqueeze(-1) * stacked_outputs[i:end_idx], dim=1
                )
        else:
            # 直接计算加权和
            final_output = torch.sum(
                attn_weights.unsqueeze(-1) * stacked_outputs, dim=1
            )  # [num_nodes, hidden_channels]

        # 7.  加入残差连接
        final_output = final_output + self.residual_weight * stacked_outputs.mean(dim=1)

        return final_output, attn_weights, entropy
