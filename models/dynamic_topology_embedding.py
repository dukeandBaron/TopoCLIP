import torch
import torch.nn as nn

class DynamicTopologyEmbedding(nn.Module):
    """动态拓扑嵌入模块"""

    def __init__(self, num_views=4, embed_dim=128, clip_feat_dim=512, hidden_dim=256):
        super().__init__()
        self.num_views = num_views
        self.embed_dim = embed_dim

        from .prior_knowledge_base import PriorKnowledgeBase
        self.prior = PriorKnowledgeBase(num_views=num_views, embed_dim=embed_dim)

        self.fusion = nn.Sequential(
            nn.Linear(clip_feat_dim + embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embed_dim)
        )

    def forward(self, view_ids, clip_features):
        """view_ids: [B, V], clip_features: [B, V, clip_feat_dim] -> [B, V, embed_dim]"""
        B, V, _ = clip_features.shape
        view_emb = self.prior(view_ids)
        x = torch.cat([clip_features, view_emb], dim=-1)
        dynamic_feat = self.fusion(x)
        return dynamic_feat