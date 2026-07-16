#!/usr/bin/env python3
"""
损失函数调试脚本 - 跟踪数据流和类型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

def debug_loss_function():
    """调试损失函数的数据流"""
    print("="*60)
    print("🔍 损失函数调试工具")
    print("="*60)

    # 模拟输入数据
    batch_size = 2
    num_views = 4
    feat_dim = 512

    # 创建模拟数据
    feat_3d = torch.randn(batch_size, feat_dim)
    view_logits = torch.randn(batch_size, num_views)
    clip_features = torch.randn(batch_size, num_views, feat_dim)
    view_ids = torch.randint(0, num_views, (batch_size, num_views))

    print("📊 输入数据形状:")
    print(f"  feat_3d: {feat_3d.shape}")
    print(f"  view_logits: {view_logits.shape}")
    print(f"  clip_features: {clip_features.shape}")
    print(f"  view_ids: {view_ids.shape}")

    # 测试损失函数
    from training.mathematical_losses import TopoCLIPLoss

    criterion = TopoCLIPLoss()

    try:
        # 逐层调试
        print("\n🧪 测试拓扑一致性损失...")
        loss_topo = criterion.topological_consistency_loss(view_logits, view_ids)
        print(f"  拓扑损失类型: {type(loss_topo)}, 值: {loss_topo}")

        print("\n🧪 测试多视角对比损失...")
        loss_contrast = criterion.multi_view_contrastive_loss(clip_features, view_ids)
        print(f"  对比损失类型: {type(loss_contrast)}, 值: {loss_contrast}")

        print("\n🧪 测试几何一致性损失...")
        loss_geo = criterion.geometric_consistency_loss(feat_3d, clip_features)
        print(f"  几何损失类型: {type(loss_geo)}, 值: {loss_geo}")

        print("\n🧪 测试语义保持损失...")
        loss_semantic = criterion.semantic_preservation_loss(feat_3d, clip_features)
        print(f"  语义损失类型: {type(loss_semantic)}, 值: {loss_semantic}")

        print("\n🧪 测试完整前向传播...")
        loss_dict = criterion(feat_3d, view_logits, clip_features, view_ids)
        print("✅ 完整前向传播成功")
        for key, value in loss_dict.items():
            print(f"  {key}: {type(value)} -> {value}")

    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()

def check_tensor_types():
    """检查张量类型和设备一致性"""
    print("\n" + "="*60)
    print("🔍 张量类型和设备检查")
    print("="*60)

    # 创建测试数据
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 测试不同数据类型的处理
    test_cases = [
        torch.tensor(1.0),                    # 标量张量
        torch.tensor(1.0, device=device),     # 设备上的标量张量
        1.0,                                  # Python float
        torch.tensor([1.0]),                 # 1D张量
    ]

    for i, case in enumerate(test_cases):
        print(f"\n测试用例 {i}: {type(case)}")
        print(f"  值: {case}")

        if isinstance(case, torch.Tensor):
            print(f"  形状: {case.shape}")
            print(f"  设备: {case.device}")
            print(f"  是否标量: {case.dim() == 0}")

            # 测试MSE损失
            try:
                target = torch.tensor(0.5, device=case.device) if isinstance(case, torch.Tensor) else 0.5
                loss = F.mse_loss(case, target)
                print(f"  MSE损失测试: ✅ 成功 -> {loss}")
            except Exception as e:
                print(f"  MSE损失测试: ❌ 失败 -> {e}")
        else:
            print("  Python原生类型")
            try:
                # 这会失败，因为MSE需要张量
                loss = F.mse_loss(torch.tensor(case), torch.tensor(0.5))
                print(f"  MSE损失测试: ✅ 成功 -> {loss}")
            except Exception as e:
                print(f"  MSE损失测试: ❌ 失败 -> {e}")

if __name__ == "__main__":
    debug_loss_function()
    check_tensor_types()