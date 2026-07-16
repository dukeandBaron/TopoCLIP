#!/usr/bin/env python3
"""
TopoCLIP GPU优化训练脚本 - 修复设备不匹配问题
"""

import argparse
import os
import sys
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn.functional as F

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

# 导入自定义模块
from data.unsupervised_dataset import MathematicalUnsupervisedDataset, collate_unsupervised_fn
from models.topo_clip_model import TopoClipModel
from training.mathematical_losses import build_mathematical_loss
from training.trainer import MathematicalTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train TopoCLIP with CUDA.")
    parser.add_argument(
        "--data-root",
        default=os.environ.get("TOPOCLIP_DATA_ROOT"),
        help="Dataset root. Defaults to the TOPOCLIP_DATA_ROOT environment variable.",
    )
    args = parser.parse_args()
    if not args.data_root:
        parser.error("set --data-root or TOPOCLIP_DATA_ROOT; no dataset path is stored in this repository")
    return args

def setup_gpu_environment():
    """设置GPU环境"""
    # 检查CUDA可用性
    if not torch.cuda.is_available():
        print("❌ CUDA不可用，请检查:")
        print("   - NVIDIA驱动安装")
        print("   - CUDA工具包安装")
        print("   - PyTorch的GPU版本")
        return False

    # 优化CUDA设置
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False

    # 显示GPU信息
    device_count = torch.cuda.device_count()
    print(f"✅ 检测到 {device_count} 个GPU设备")

    for i in range(device_count):
        props = torch.cuda.get_device_properties(i)
        print(f"   - GPU {i}: {props.name}")
        print(f"     显存: {props.total_memory / 1024**3:.1f} GB")
        print(f"     计算能力: {props.major}.{props.minor}")

    return True

def main():
    args = parse_args()
    # ============================
    # 1. GPU环境设置
    # ============================
    if not setup_gpu_environment():
        return

    # ============================
    # 2. GPU优化配置
    # ============================
    config = {
        # 数据配置
        "data_root": args.data_root,
        "batch_size": 8,  # 减小批次大小避免显存问题
        "num_workers": 4,
        "num_views": 4,

        # 模型配置
        "model": {
            "clip_model": "ViT-B/32",
            "clip_feat_dim": 512,
            "view_embed_dim": 128,
            "fusion_dim": 512,
            "decoder_hidden_dim": 512,
            "feat3d_dim": 512,
        },

        # 训练配置 - GPU优化
        "train": {
            "epochs": 100,
            "lr": 0.001,
            "accum_steps": 1,
            "amp": True,
            "save_dir": "checkpoints_gpu",
            "log_interval": 50
        },

        # 损失配置
        "loss": {
            "temperature": 0.07,
            "weight_consistency": 1.0,
            "weight_topo": 0.3,
            "weight_semantic": 0.2,
            "weight_contrast": 0.5
        },

        # 系统配置
        "seed": 42,
        "device": "cuda"
    }

    print("=" * 60)
    print("🚀 TopoCLIP - GPU加速训练")
    print("=" * 60)

    # ============================
    # 3. 设备设置
    # ============================
    DEVICE = torch.device(config["device"])
    print(f"✅ 使用设备: {DEVICE}")

    # 设置随机种子
    torch.manual_seed(config["seed"])
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed(config["seed"])
        torch.cuda.manual_seed_all(config["seed"])

    # ============================
    # 4. 数据加载器
    # ============================
    print("\n📊 构建GPU数据加载器...")
    try:
        train_dataset = MathematicalUnsupervisedDataset(
            root=config["data_root"],
            split="train",
            num_views=config["num_views"],
            device=DEVICE
        )

        val_dataset = MathematicalUnsupervisedDataset(
            root=config["data_root"],
            split="test",
            num_views=config["num_views"],
            device=DEVICE
        )

        # GPU优化数据加载器
        train_loader = DataLoader(
            train_dataset,
            batch_size=config["batch_size"],
            shuffle=True,
            num_workers=config["num_workers"],
            pin_memory=True,
            persistent_workers=True,
            collate_fn=collate_unsupervised_fn,
            drop_last=True
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=config["batch_size"],
            shuffle=False,
            num_workers=config["num_workers"],
            pin_memory=True,
            persistent_workers=True,
            collate_fn=collate_unsupervised_fn,
            drop_last=False
        )

        print(f"✅ 训练样本: {len(train_dataset)}")
        print(f"✅ 验证样本: {len(val_dataset)}")
        print(f"✅ 批次大小: {config['batch_size']}")
        print(f"✅ 数据加载线程: {config['num_workers']}")

    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        import traceback
        traceback.print_exc()
        return

    # ============================
    # 5. 模型构建 - 修复设备不匹配
    # ============================
    print("\n🤖 构建GPU模型...")
    try:
        model_config = config["model"]

        model = TopoClipModel(
            num_views=config["num_views"],
            clip_model_name=model_config["clip_model"],
            clip_feat_dim=model_config["clip_feat_dim"],
            view_embed_dim=model_config["view_embed_dim"],
            fusion_dim=model_config["fusion_dim"],
            decoder_hidden_dim=model_config["decoder_hidden_dim"],
            feat3d_dim=model_config["feat3d_dim"],
            device=DEVICE
        )

        # 将模型移动到设备
        model = model.to(DEVICE)

        # 计算参数量
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        print(f"✅ 模型构建成功")
        print(f"   - 总参数: {total_params:,}")
        print(f"   - 可训练参数: {trainable_params:,}")
        print(f"   - 模型位置: {next(model.parameters()).device}")

        # 简单的模型测试（不进行完整的显存估算）
        print("🧪 简单模型测试...")
        with torch.no_grad():
            # 创建测试输入并确保在正确设备上
            dummy_images = torch.randn(2, config["num_views"], 3, 224, 224).to(DEVICE)
            dummy_view_ids = torch.randint(0, config["num_views"], (2, config["num_views"])).to(DEVICE)

            # 使用新的autocast API
            with torch.amp.autocast(device_type='cuda', enabled=True):
                feat_3d, view_logits = model(dummy_images, dummy_view_ids)

            print(f"✅ 模型测试通过")
            print(f"   - 3D特征形状: {feat_3d.shape}")
            print(f"   - 视角logits形状: {view_logits.shape}")

    except Exception as e:
        print(f"❌ 模型构建失败: {e}")
        import traceback
        traceback.print_exc()
        return

    # ============================
    # 6. 优化器与损失函数
    # ============================
    train_config = config["train"]

    # 优化器
    optimizer = optim.AdamW(
        model.parameters(),
        lr=train_config["lr"],
        weight_decay=0.01,
        betas=(0.9, 0.999)
    )

    # 学习率调度器
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=train_config["epochs"],
        eta_min=train_config["lr"] * 0.01
    )

    # 损失函数
    criterion = build_mathematical_loss(config)
    criterion = criterion.to(DEVICE)

    print(f"✅ 优化器配置完成")
    print(f"   - 优化器: AdamW")
    print(f"   - 学习率: {train_config['lr']}")
    print(f"   - 混合精度: {train_config['amp']}")

    # ============================
    # 7. 训练器构建
    # ============================
    print("\n⚙️ 构建GPU训练器...")

    trainer = MathematicalTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        device=DEVICE,
        save_dir=train_config["save_dir"],
        config=config,
        accum_steps=train_config["accum_steps"],
        amp=train_config["amp"],
        log_interval=train_config["log_interval"]
    )

    # ============================
    # 8. 开始训练
    # ============================
    print("\n" + "="*60)
    print("🚀 开始GPU加速训练...")
    print("="*60)
    print("🎯 训练配置:")
    print(f"   - 总轮次: {train_config['epochs']}")
    print(f"   - 批次大小: {config['batch_size']}")
    print(f"   - 初始学习率: {train_config['lr']}")
    print(f"   - 数据加载线程: {config['num_workers']}")
    print(f"   - 保存目录: {train_config['save_dir']}")
    print("="*60)

    # 训练前清空显存
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    try:
        # 开始训练
        trainer.train(train_config["epochs"])

    except KeyboardInterrupt:
        print("\n⏹️ 训练被用户中断")
        # 保存检查点
        trainer.save_checkpoint(trainer.current_epoch, is_best=False)

    except torch.cuda.OutOfMemoryError as e:
        print(f"❌ GPU显存不足: {e}")
        print("💡 建议:")
        print("   - 减小批次大小 (batch_size)")
        print("   - 启用梯度累积 (accum_steps > 1)")
        print("   - 使用更小的模型")

    except Exception as e:
        print(f"❌ 训练错误: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # 清理资源
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

        print("🎉 训练完成!")

if __name__ == "__main__":
    main()
