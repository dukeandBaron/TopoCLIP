import os
import json
import math
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
import torch.nn.functional as F
import clip

class MathematicalUnsupervisedDataset(Dataset):
    """
    数学增强的无监督多视角数据集
    完全摆脱对3D真值的依赖，仅使用图像和视角信息
    """

    def __init__(self, root, split="train", num_views=4, device="cuda"):
        self.root = root
        self.split = split
        self.num_views = num_views
        self.device = device

        # 数学增强的数据变换
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.3),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize((0.48145466, 0.4578275, 0.40821073),
                               (0.26862954, 0.26130258, 0.27577711))
        ])

        # 基础变换（无增强，用于验证）
        self.base_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.48145466, 0.4578275, 0.40821073),
                               (0.26862954, 0.26130258, 0.27577711))
        ])

        # CLIP模型用于特征提取
        self.clip_model, _ = clip.load("ViT-B/32", device=device)
        self.clip_model.eval()
        for p in self.clip_model.parameters():
            p.requires_grad = False

        self.samples = self._scan_dataset()
        print(f"✅ 数学无监督数据集: {len(self.samples)} 个{self.split}样本")

    def _scan_dataset(self):
        """扫描数据集结构"""
        samples = []

        if not os.path.exists(self.root):
            raise FileNotFoundError(f"数据根目录不存在: {self.root}")

        # 扫描所有类别
        classes = [c for c in os.listdir(self.root)
                  if os.path.isdir(os.path.join(self.root, c))]

        for cls in classes:
            split_path = os.path.join(self.root, cls, self.split)
            if not os.path.exists(split_path):
                continue

            for sample in os.listdir(split_path):
                sample_path = os.path.join(split_path, sample)
                if os.path.isdir(sample_path):
                    # 检查是否包含足够的视角
                    valid_sample = True
                    for v in range(self.num_views):
                        view_dir = os.path.join(sample_path, f"view0{v}")
                        if not os.path.exists(view_dir) or len(os.listdir(view_dir)) == 0:
                            valid_sample = False
                            break
                    if valid_sample:
                        samples.append(sample_path)

        return samples

    def _load_images(self, sample_path, use_augmentation=True):
        """加载多视角图像"""
        images = []
        transform = self.transform if use_augmentation and self.split == "train" else self.base_transform

        for v in range(self.num_views):
            view_dir = os.path.join(sample_path, f"view0{v}")
            img_files = [f for f in os.listdir(view_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]

            if not img_files:
                raise ValueError(f"在 {view_dir} 中未找到图像文件")

            img_path = os.path.join(view_dir, img_files[0])
            img = Image.open(img_path).convert('RGB')
            images.append(transform(img))

        return torch.stack(images)  # [V, 3, H, W]

    def _generate_geometric_augmentation(self, images):
        """
        生成几何数据增强 - 修复维度问题
        现在处理单样本情况: [V, 3, 224, 224] -> [V, 3, 224, 224]
        """
        # images: [V, 3, 224, 224] - 单样本多视角
        V, C, H, W = images.shape
        augmented_images = []

        for v in range(V):
            img = images[v]  # [3, 224, 224]

            # 随机仿射变换参数
            angle = torch.rand(1).item() * 15 - 7.5  # -7.5° 到 +7.5°
            translate_x = torch.rand(1).item() * 0.1 - 0.05
            translate_y = torch.rand(1).item() * 0.1 - 0.05
            scale = 0.9 + torch.rand(1).item() * 0.2

            # 应用仿射变换 - 修复维度问题
            theta = torch.tensor([[
                [scale * math.cos(math.radians(angle)),
                 -scale * math.sin(math.radians(angle)),
                 translate_x],
                [scale * math.sin(math.radians(angle)),
                 scale * math.cos(math.radians(angle)),
                 translate_y]
            ]])

            # 确保输入是4D: [1, C, H, W]
            img_4d = img.unsqueeze(0)  # [1, 3, 224, 224]
            grid = F.affine_grid(theta, img_4d.size(), align_corners=False)
            augmented_img = F.grid_sample(img_4d, grid, align_corners=False)

            augmented_images.append(augmented_img.squeeze(0))  # 移除批次维度

        return torch.stack(augmented_images)  # [V, 3, 224, 224]

    def _load_view_metadata(self, sample_path):
        """加载视角元数据"""
        meta_path = os.path.join(sample_path, "metadata.json")
        if os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                meta = json.load(f)
            view_ids = meta.get('view_ids', list(range(self.num_views)))
        else:
            view_ids = list(range(self.num_views))

        return torch.tensor(view_ids, dtype=torch.long)

    @torch.no_grad()
    def _extract_clip_features(self, images):
        """提取CLIP特征"""
        # images: [V, 3, 224, 224] - 单样本多视角
        images_flat = images.to(self.device)  # [V, 3, 224, 224]
        features = self.clip_model.encode_image(images_flat)  # [V, 512]
        return features

    def __getitem__(self, idx):
        """无监督数据样本 - 简化版本，先确保基本功能正常"""
        sample_path = self.samples[idx]

        try:
            # 1. 加载原始图像
            images = self._load_images(sample_path, use_augmentation=True)  # [V, 3, 224, 224]

            # 2. 暂时注释掉几何增强，先确保基本功能
            # augmented_images = self._generate_geometric_augmentation(images)

            # 3. 提取CLIP特征
            clip_features = self._extract_clip_features(images)  # [V, 512]

            # 4. 视角元数据
            view_ids = self._load_view_metadata(sample_path)  # [V]

            return {
                'images': images,                    # 原始图像 [V, 3, 224, 224]
                'clip_feat': clip_features,          # CLIP特征 [V, 512]
                'view_ids': view_ids,                # 视角ID [V]
                'sample_path': sample_path
            }

        except Exception as e:
            print(f"❌❌❌❌ 加载样本 {sample_path} 时出错: {e}")
            import traceback
            traceback.print_exc()
            return None

    def __len__(self):
        return len(self.samples)


def collate_unsupervised_fn(batch):
    """无监督数据的collate函数"""
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None

    # 动态获取维度
    B = len(batch)
    V = batch[0]['images'].size(0)
    feat_dim = batch[0]['clip_feat'].size(1)

    # 初始化批次张量
    images_batch = torch.zeros(B, V, 3, 224, 224)
    clip_feat_batch = torch.zeros(B, V, feat_dim)
    view_ids_batch = torch.zeros(B, V, dtype=torch.long)
    sample_paths = []

    for i, sample in enumerate(batch):
        images_batch[i] = sample['images']
        clip_feat_batch[i] = sample['clip_feat']
        view_ids_batch[i] = sample['view_ids']
        sample_paths.append(sample['sample_path'])

    return {
        'images': images_batch,           # [B, V, 3, 224, 224]
        'clip_feat': clip_feat_batch,     # [B, V, 512]
        'view_ids': view_ids_batch,       # [B, V]
        'sample_paths': sample_paths
    }