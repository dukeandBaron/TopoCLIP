import torch
import torch.nn as nn
import torch.nn.functional as F

def build_mathematical_loss(config):
    """构建数学增强损失函数的适配器"""
    from .losses import build_loss
    return build_loss(config)

class MathematicalUnsupervisedLoss(nn.Module):
    """
    数学驱动的无监督多任务损失
    创新点：信息论 + 微分几何 + 图论
    """

    def __init__(self, temp=0.07, weight_consistency=1.0, weight_topo=0.3,
                 weight_semantic=0.2, weight_contrast=0.5):
        super().__init__()
        self.temp = temp
        self.weight_consistency = weight_consistency
        self.weight_topo = weight_topo
        self.weight_semantic = weight_semantic
        self.weight_contrast = weight_contrast

        # 基础损失函数
        self.ce_loss = nn.CrossEntropyLoss()
        self.mse_loss = nn.MSELoss()

    def multi_view_contrastive_loss(self, features, view_ids):
        """
        多视角对比学习损失 - 基于InfoNCE
        数学基础: 互信息最大化
        """
        B, V, D = features.shape
        features = F.normalize(features, p=2, dim=-1)

        loss = 0
        for i in range(V):
            # 正样本: 同一物体的其他视角
            positives = [j for j in range(V) if j != i]

            for pos in positives:
                # 计算相似度矩阵
                sim_matrix = torch.matmul(features[:, i], features[:, pos].transpose(0, 1)) / self.temp

                # InfoNCE损失
                labels = torch.arange(B, device=features.device)
                loss += F.cross_entropy(sim_matrix, labels)

        return loss / (V * (V - 1))

    def geometric_consistency_loss(self, feat_3d, multi_view_features):
        """
        几何一致性损失 - 基于微分几何思想
        创新点: 3D特征应该在多视角特征流形上平滑变化
        """
        B, V, D = multi_view_features.shape

        # 将3D特征投影到多视角特征空间
        feat_3d_expanded = feat_3d.unsqueeze(1).expand(-1, V, -1)

        # 计算在特征流形上的"距离"
        manifold_distances = 1 - F.cosine_similarity(feat_3d_expanded, multi_view_features, dim=-1)

        return manifold_distances.mean()

    def semantic_preservation_loss(self, feat_3d, clip_features_global):
        """
        语义保持损失 - 确保3D特征保留语义信息
        """
        semantic_similarity = F.cosine_similarity(feat_3d, clip_features_global, dim=1)
        return 1 - semantic_similarity.mean()

    def topological_consistency_loss(self, view_logits, view_ids, attention_weights):
        """
        拓扑一致性损失 - 基于图论
        鼓励预测的视角关系与学习到的拓扑结构一致
        """
        B, V = view_ids.shape
        loss = 0

        for i in range(V):
            for j in range(V):
                if i != j:
                    # 基于注意力权重的拓扑一致性
                    predicted_similarity = F.cosine_similarity(
                        view_logits.unsqueeze(1),
                        view_logits.unsqueeze(0),
                        dim=-1
                    )
                    # 鼓励预测相似性与学习到的拓扑注意力一致
                    target_similarity = attention_weights[:, i, j] if attention_weights is not None else 1.0
                    loss += F.mse_loss(predicted_similarity, target_similarity)

        return loss / (V * (V - 1))

    def forward(self, feat_3d, view_logits, clip_features, view_ids, dynamic_topo_module=None):
        """
        数学驱动的无监督多任务损失
        完全不依赖任何3D监督信号
        """
        B, V, D = clip_features.shape

        # 1. 多视角对比学习（互信息最大化）
        loss_contrast = self.multi_view_contrastive_loss(clip_features, view_ids)

        # 2. 几何一致性损失（流形学习）
        clip_global = clip_features.mean(dim=1)
        loss_geometric = self.geometric_consistency_loss(feat_3d, clip_features)

        # 3. 语义保持损失
        loss_semantic = self.semantic_preservation_loss(feat_3d, clip_global)

        # 4. 视角分类损失（辅助任务）
        loss_view = 0
        for v in range(V):
            target = view_ids[:, v]
            loss_view += self.ce_loss(view_logits, target)
        loss_view = loss_view / V

        # 5. 拓扑正则化（如果提供了动态拓扑模块）
        loss_topo = torch.tensor(0.0, device=feat_3d.device)
        attention_weights = None

        if dynamic_topo_module is not None:
            loss_topo = dynamic_topo_module.get_topological_regularization(clip_features)
            attention_weights = dynamic_topo_module.get_attention_weights()

        # 6. 拓扑一致性损失
        loss_topology_consistency = self.topological_consistency_loss(
            view_logits, view_ids, attention_weights
        )

        # 加权总损失
        total_loss = (self.weight_contrast * loss_contrast +
                     self.weight_consistency * loss_geometric +
                     self.weight_semantic * loss_semantic +
                     loss_view +  # 视角分类损失保持原有权重
                     self.weight_topo * (loss_topo + loss_topology_consistency))

        return {
            'total': total_loss,
            'loss_contrast': loss_contrast,
            'loss_geometric': loss_geometric,
            'loss_semantic': loss_semantic,
            'loss_view': loss_view,
            'loss_topo': loss_topo,
            'loss_topology_consistency': loss_topology_consistency
        }

def build_mathematical_loss(config):
    """构建数学增强的无监督损失函数"""
    loss_config = config.get('loss', {})

    return MathematicalUnsupervisedLoss(
        temp=loss_config.get('temperature', 0.07),
        weight_consistency=loss_config.get('weight_consistency', 1.0),
        weight_topo=loss_config.get('weight_topo', 0.3),
        weight_semantic=loss_config.get('weight_semantic', 0.2),
        weight_contrast=loss_config.get('weight_contrast', 0.5)
    )