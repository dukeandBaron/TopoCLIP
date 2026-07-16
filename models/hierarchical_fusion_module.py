import torch
import torch.nn as nn
import torch.nn.functional as F

class HierarchicalFusionModule(nn.Module):
    """
    层次化特征融合模块
    """

    def __init__(self, clip_feat_dim=512, topo_feat_dim=128, fusion_dim=512):
        super().__init__()
        self.clip_proj = nn.Linear(clip_feat_dim, fusion_dim)
        self.topo_proj = nn.Linear(topo_feat_dim, fusion_dim)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fusion_dim*2, fusion_dim),
            nn.ReLU(),
            nn.Linear(fusion_dim, fusion_dim)
        )

    def forward(self, clip_feat, topo_feat):
        """
        clip_feat: [B,V,clip_feat_dim]
        topo_feat: [B,V,topo_feat_dim]
        """
        B, V, _ = clip_feat.shape

        clip_proj = self.clip_proj(clip_feat)      # [B,V,fusion_dim]
        topo_proj = self.topo_proj(topo_feat)      # [B,V,fusion_dim]

        # 拼接 + MLP
        x = torch.cat([clip_proj, topo_proj], dim=-1)
        fused = self.fusion_mlp(x)                 # [B,V,fusion_dim]

        # 聚合成全局特征 (mean pooling)
        fused_global = fused.mean(dim=1)           # [B,fusion_dim]
        return fused_global