import torch
import torch.nn as nn
import torch.nn.functional as F

class Head3DReconstruction(nn.Module):
    """
    将融合特征解码成3D全局特征
    """
    def __init__(self, input_dim, feat3d_dim=1024):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, feat3d_dim)
        )

    def forward(self, x):
        return self.mlp(x)

class HeadViewClassification(nn.Module):
    """
    将融合特征解码成视角分类 logits
    """
    def __init__(self, input_dim, num_views):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_views)
        )

    def forward(self, x):
        return self.mlp(x)

class DualHeadedDecoder(nn.Module):
    """
    双头输出
    """
    def __init__(self, input_dim, feat3d_dim=1024, num_views=4):
        super().__init__()
        self.head_3d = Head3DReconstruction(input_dim, feat3d_dim)
        self.head_view = HeadViewClassification(input_dim, num_views)

    def forward(self, fused_features):
        feat_3d = self.head_3d(fused_features)
        view_logits = self.head_view(fused_features)
        return feat_3d, view_logits