import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MathematicalDynamicTopologyEmbedding(nn.Module):
    """
    数学增强的动态拓扑嵌入模块
    创新点：图拉普拉斯正则化 + 语义驱动的拓扑演化
    """

    def __init__(self, num_views=4, embed_dim=128, clip_feat_dim=512,
                 temperature=0.07, alpha=0.1, beta=0.01):
        super().__init__()
        self.num_views = num_views
        self.embed_dim = embed_dim
        self.clip_feat_dim = clip_feat_dim
        self.temperature = temperature
        self.alpha = alpha  # 拓扑演化强度
        self.beta = beta    # 拉普拉斯正则化强度

        # 基础静态拓扑嵌入
        self.static_embeddings = nn.Embedding(num_views, embed_dim)

        # 语义指导的拓扑演化网络
        self.semantic_evolution = nn.Sequential(
            nn.Linear(clip_feat_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, embed_dim),
            nn.Tanh()
        )

        # 可学习的拓扑邻接矩阵
        self.adjacency = nn.Parameter(torch.eye(num_views) * 0.5)

        # 拓扑注意力机制
        self.topology_attention = nn.MultiheadAttention(embed_dim, num_heads=4, dropout=0.1)

        self._init_parameters()

    def _init_parameters(self):
        """数学驱动的参数初始化"""
        # Xavier初始化
        nn.init.xavier_uniform_(self.static_embeddings.weight)
        # 邻接矩阵稀疏初始化
        nn.init.constant_(self.adjacency, 0.1)
        # 添加自连接
        self.adjacency.data += torch.eye(self.num_views) * 0.5

    def compute_laplacian(self, adjacency=None):
        """计算归一化图拉普拉斯矩阵 L = I - D^(-1/2) A D^(-1/2)"""
        if adjacency is None:
            adjacency = F.softmax(self.adjacency, dim=-1)

        # 度矩阵
        degree = torch.diag(adjacency.sum(dim=1))
        degree_inv_sqrt = torch.inverse(torch.sqrt(degree + 1e-8))

        # 归一化拉普拉斯矩阵
        laplacian = torch.eye(self.num_views).to(adjacency.device) - degree_inv_sqrt @ adjacency @ degree_inv_sqrt
        return laplacian

    def topological_smoothness_loss(self, features, laplacian):
        """
        拓扑平滑性损失: L_smooth = Tr(F^T L F)
        数学意义: 鼓励在拓扑图上相邻的节点具有相似的特征
        """
        # features: [B, V, D]
        B, V, D = features.shape
        features_flat = features.reshape(B * V, D)
        laplacian_expanded = laplacian.unsqueeze(0).expand(B, V, V).reshape(B * V, V)

        smoothness = torch.bmm(features_flat.unsqueeze(1),
                              torch.bmm(laplacian_expanded, features_flat.unsqueeze(2)))
        return smoothness.mean()

    def semantic_guided_evolution(self, static_emb, clip_features):
        """
        语义指导的拓扑演化: v_dynamic = v_static + α * g(c) ⊙ A
        """
        B, V, D = static_emb.shape

        # 语义演化向量
        semantic_guidance = self.semantic_evolution(clip_features)  # [B, V, D]

        # 拓扑注意力机制
        evolved_emb, attention_weights = self.topology_attention(
            static_emb.transpose(0, 1),  # [V, B, D]
            static_emb.transpose(0, 1),
            static_emb.transpose(0, 1)
        )
        evolved_emb = evolved_emb.transpose(0, 1)  # [B, V, D]

        # 动态演化
        dynamic_emb = (static_emb +
                      self.alpha * semantic_guidance +
                      0.1 * evolved_emb)

        return dynamic_emb, attention_weights

    def forward(self, view_ids, clip_features):
        """数学增强的前向传播"""
        B, V, _ = clip_features.shape

        # 1. 基础静态嵌入
        static_emb = self.static_embeddings(view_ids)  # [B, V, D]

        # 2. 语义指导的动态演化
        dynamic_emb, attention_weights = self.semantic_guided_evolution(static_emb, clip_features)

        # 3. 计算拓扑正则化损失（在训练时使用）
        laplacian = self.compute_laplacian()
        self.current_laplacian = laplacian
        self.current_attention = attention_weights

        return dynamic_emb

    def get_topological_regularization(self, features):
        """获取拓扑正则化项"""
        if hasattr(self, 'current_laplacian'):
            return self.beta * self.topological_smoothness_loss(features, self.current_laplacian)
        return torch.tensor(0.0, device=features.device)

    def get_attention_weights(self):
        """获取注意力权重（用于可视化）"""
        return getattr(self, 'current_attention', None)