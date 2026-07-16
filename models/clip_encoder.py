import torch
import torch.nn as nn
import clip

class CLIPEncoder(nn.Module):
    """冻结的CLIP图像编码器"""

    def __init__(self, model_name="ViT-B/32", device="cuda"):
        super().__init__()
        self.device = device
        self.model, _ = clip.load(model_name, device=device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def forward(self, x):
        """x: [B*V, 3, 224, 224] -> [B*V, 512]"""
        x = x.to(self.device)
        with torch.no_grad():
            feat = self.model.encode_image(x)
        return feat