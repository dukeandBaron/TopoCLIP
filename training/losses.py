import torch
import torch.nn as nn
import torch.nn.functional as F

class TopoCLIPLoss(nn.Module):
    """
    TopoCLIP自监督多任务损失
    修复：确保所有操作都在张量上进行
    """

    def __init__(self, temperature=0.07, weight_consistency=1.0, weight_topo=0.3,
                 weight_semantic=0.2, weight_contrast=0.5):
        super().__init__()

        self.temperature = temperature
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
        """
        B, V, D = features.shape
        features = F.normalize(features, p=2, dim=-1)

        loss = torch.tensor(0.0, device=features.device)
        for i in range(V):
            # 正样本: 同一物体的其他视角
            positives = [j for j in range(V) if j != i]

            for pos in positives:
                # 计算相似度矩阵
                sim_matrix = torch.matmul(features[:, i], features[:, pos].transpose(0, 1)) / self.temperature

                # InfoNCE损失
                labels = torch.arange(B, device=features.device)
                loss += F.cross_entropy(sim_matrix, labels)

        return loss / (V * (V - 1))

    def geometric_consistency_loss(self, feat_3d, multi_view_features):
        """
        几何一致性损失
        """
        B, V, D = multi_view_features.shape

        # 将3D特征投影到多视角特征空间
        feat_3d_expanded = feat_3d.unsqueeze(1).expand(-1, V, -1)

        # 计算在特征流形上的"距离"
        manifold_distances = 1 - F.cosine_similarity(feat_3d_expanded, multi_view_features, dim=-1)

        return manifold_distances.mean()

    def semantic_preservation_loss(self, feat_3d, clip_features_global):
        """
        语义保持损失
        """
        semantic_similarity = F.cosine_similarity(feat_3d, clip_features_global, dim=1)
        return torch.tensor(1.0, device=feat_3d.device) - semantic_similarity.mean()

    def topological_consistency_loss(self, view_logits, view_ids):
        """
        拓扑一致性损失
        """
        B, V = view_ids.shape
        loss = torch.tensor(0.0, device=view_logits.device)

        for v in range(V):
            target = view_ids[:, v]
            loss += self.ce_loss(view_logits, target)

        return loss / V

    def forward(self, feat_3d, view_logits, clip_features, view_ids):
        """
        数学驱动的无监督多任务损失
        """
        B, V, D = clip_features.shape

        # 1. 多视角对比学习
        loss_contrast = self.multi_view_contrastive_loss(clip_features, view_ids)

        # 2. 几何一致性损失
        clip_global = clip_features.mean(dim=1)
        loss_geometric = self.geometric_consistency_loss(feat_3d, clip_features)

        # 3. 语义保持损失
        loss_semantic = self.semantic_preservation_loss(feat_3d, clip_global)

        # 4. 视角分类损失
        loss_view = self.topological_consistency_loss(view_logits, view_ids)

        # 加权总损失
        total_loss = (self.weight_contrast * loss_contrast +
                     self.weight_consistency * loss_geometric +
                     self.weight_semantic * loss_semantic +
                     self.weight_topo * loss_view)

        return {
            'total': total_loss,
            'loss_contrast': loss_contrast,
            'loss_geometric': loss_geometric,
            'loss_semantic': loss_semantic,
            'loss_view': loss_view
        }

def build_loss(config):
    """从配置字典构建损失函数"""
    loss_config = config.get('loss', {})

    return TopoCLIPLoss(
        temperature=loss_config.get('temperature', 0.07),
        weight_consistency=loss_config.get('weight_consistency', 1.0),
        weight_topo=loss_config.get('weight_topo', 0.3),
        weight_semantic=loss_config.get('weight_semantic', 0.2),
        weight_contrast=loss_config.get('weight_contrast', 0.5)
    )