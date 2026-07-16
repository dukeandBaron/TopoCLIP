import torch
import torch.nn as nn

class TopoClipModel(nn.Module):
    """
    完整的端到端 Topo-CLIP 模型
    修复设备不匹配问题
    """

    def __init__(
        self,
        num_views=4,
        clip_model_name="ViT-B/32",
        clip_feat_dim=512,
        view_embed_dim=128,
        fusion_dim=512,
        decoder_hidden_dim=512,
        feat3d_dim=1024,
        device="cuda"
    ):
        super().__init__()
        self.device = torch.device(device)
        self.num_views = num_views

        # -----------------------------
        # CLIP Encoder (frozen)
        # -----------------------------
        from .clip_encoder import CLIPEncoder
        self.clip_encoder = CLIPEncoder(model_name=clip_model_name, device=self.device)

        # -----------------------------
        # Dynamic Topology Embedding
        # -----------------------------
        from .dynamic_topology_embedding import DynamicTopologyEmbedding
        self.dynamic_topo = DynamicTopologyEmbedding(
            num_views=num_views,
            embed_dim=view_embed_dim,
            clip_feat_dim=clip_feat_dim,
            hidden_dim=decoder_hidden_dim
        ).to(self.device)

        # -----------------------------
        # Hierarchical Fusion
        # -----------------------------
        from .hierarchical_fusion_module import HierarchicalFusionModule
        self.fusion = HierarchicalFusionModule(
            clip_feat_dim=clip_feat_dim,
            topo_feat_dim=view_embed_dim,
            fusion_dim=fusion_dim
        ).to(self.device)

        # -----------------------------
        # Dual Head Decoder
        # -----------------------------
        from .dual_headed_decoder import DualHeadedDecoder
        self.decoder = DualHeadedDecoder(
            input_dim=fusion_dim,
            feat3d_dim=feat3d_dim,
            num_views=num_views
        ).to(self.device)

    def forward(self, images, view_ids):
        """
        前向传播 - 修复设备不匹配
        """
        B, V, C, H, W = images.shape

        # 确保输入在正确设备上
        images = images.to(self.device)
        view_ids = view_ids.to(self.device)

        # 展平批次和视角维度
        images_flat = images.view(B*V, C, H, W)           # [B*V, 3, H, W]

        # -----------------------------
        # 1. CLIP 特征提取
        # -----------------------------
        clip_feat_flat = self.clip_encoder(images_flat)    # [B*V, clip_feat_dim]
        clip_feat = clip_feat_flat.view(B, V, -1)         # [B, V, clip_feat_dim]

        # -----------------------------
        # 2. 动态拓扑嵌入
        # -----------------------------
        topo_feat = self.dynamic_topo(view_ids, clip_feat) # [B, V, view_embed_dim]

        # -----------------------------
        # 3. 层次化特征融合
        # -----------------------------
        fused_global = self.fusion(clip_feat, topo_feat)   # [B, fusion_dim]

        # -----------------------------
        # 4. 双头解码器
        # -----------------------------
        feat_3d, view_logits = self.decoder(fused_global)  # [B, feat3d_dim], [B, num_views]

        return feat_3d, view_logits

    def get_clip_features(self, images):
        """
        单独提取CLIP特征的方法
        """
        B, V, C, H, W = images.shape
        images_flat = images.view(B*V, C, H, W).to(self.device)
        clip_feat_flat = self.clip_encoder(images_flat)
        return clip_feat_flat.view(B, V, -1)