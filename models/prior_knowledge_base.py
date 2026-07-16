import torch
import torch.nn as nn

class PriorKnowledgeBase(nn.Module):
    """
    存储可学习的视角嵌入
    """

    def __init__(self, num_views=4, embed_dim=128):
        super().__init__()
        self.num_views = num_views
        self.embed_dim = embed_dim
        self.view_embeddings = nn.Embedding(num_views, embed_dim)

    def forward(self, view_ids):
        """
        view_ids: [B, V]
        returns: [B, V, embed_dim]
        """
        return self.view_embeddings(view_ids)