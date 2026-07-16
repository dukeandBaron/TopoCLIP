import argparse
import os
import sys
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn.functional as F
from tqdm import tqdm

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

# 导入自定义模块
from data.unsupervised_dataset import MathematicalUnsupervisedDataset, collate_unsupervised_fn
from models.topo_clip_model import TopoClipModel
from training.mathematical_losses import build_mathematical_loss
from training.trainer import MathematicalTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train TopoCLIP on a multi-view image dataset.")
    parser.add_argument(
        "--data-root",
        default=os.environ.get("TOPOCLIP_DATA_ROOT"),
        help="Dataset root. Defaults to the TOPOCLIP_DATA_ROOT environment variable.",
    )
    args = parser.parse_args()
    if not args.data_root:
        parser.error("set --data-root or TOPOCLIP_DATA_ROOT; no dataset path is stored in this repository")
    return args

def main():
    args = parse_args()
    # ============================
    # 1. 内嵌配置参数 - 启用GPU加速
    # ============================
    # 检查CUDA可用性
    if torch.cuda.is_available():
        device_name = "cuda"
        gpu_count = torch.cuda.device_count()
        print(f"✅ 检测到 {gpu_count} 个GPU设备")
        for i in range(gpu_count):
            print(f"  - GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"    显存: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB")
    else:
        device_name = "cpu"
        print("⚠️ 未检测到GPU，将使用CPU训练（性能较差）")

    config = {
        # 数据配置
        "data_root": args.data_root,
        "batch_size": 16,  # 增加批次大小，充分利用GPU显存
        "num_workers": 8,   # 增加数据加载线程数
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

        # 训练配置 - 优化GPU使用
        "train": {
            "epochs": 100,
            "lr": 0.001,
            "accum_steps": 1,  # 减少梯度累积步数，充分利用GPU
            "amp": True,       # 启用混合精度训练，减少显存使用
            "save_dir": "checkpoints_mathematical",
            "log_interval": 50
        },

        # 数学增强损失配置
        "loss": {
            "temperature": 0.07,
            "weight_consistency": 1.0,
            "weight_topo": 0.3,
            "weight_semantic": 0.2,
            "weight_contrast": 0.5
        },

        # 其他配置
        "seed": 42,
        "device": device_name  # 使用检测到的设备
    }

    print("=" * 60)
    print("🧮🧮🧮🧮 TopoCLIP - GPU加速的数学增强无监督3D感知学习")
    print("=" * 60)

    # ============================
    # 2. 设置设备 - 优化GPU设置
    # ============================
    DEVICE = torch.device(config["device"])
    print(f"✅ 使用设备: {DEVICE}")

    if DEVICE.type == "cuda":
        # 启用CUDA优化
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False

        # 显示GPU信息
        gpu_props = torch.cuda.get_device_properties(0)
        print(f"✅ GPU名称: {gpu_props.name}")
        print(f"✅ 显存总量: {gpu_props.total_memory / 1024**3:.1f} GB")
        print(f"✅ CUDA计算能力: {gpu_props.major}.{gpu_props.minor}")

        # 设置GPU内存优化
        torch.cuda.empty_cache()

    # ============================
    # 3. 设置随机种子（保持可复现性）
    # ============================
    torch.manual_seed(config["seed"])
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed(config["seed"])
        torch.cuda.manual_seed_all(config["seed"])  # 多GPU情况
    print(f"✅ 随机种子: {config['seed']}")

    # ============================
    # 4. 检查数据路径（保持不变）
    # ============================
    def check_data_path(data_root):
        """检查数据路径有效性"""
        if not os.path.exists(data_root):
            raise FileNotFoundError(f"数据路径不存在: {data_root}")

        categories = [c for c in os.listdir(data_root)
                     if os.path.isdir(os.path.join(data_root, c))]

        if not categories:
            raise FileNotFoundError(f"数据目录为空: {data_root}")

        print(f"✅ 发现 {len(categories)} 个类别")

        # 检查样本结构
        for category in categories[:3]:
            for split in ['train', 'test']:
                category_path = os.path.join(data_root, category, split)
                if os.path.exists(category_path):
                    samples = [s for s in os.listdir(category_path)
                              if os.path.isdir(os.path.join(category_path, s))]
                    print(f"  📁 {category}/{split}: {len(samples)} 个样本")

        return True

    try:
        check_data_path(config["data_root"])
    except FileNotFoundError as e:
        print(f"❌ 数据路径错误: {e}")
        return

    # ============================
    # 5. 构建数据加载器 - 优化GPU数据加载
    # ============================
    print("\n📊 构建GPU优化的数据加载器...")
    try:
        # 创建数据集 - 使用GPU设备
        train_dataset = MathematicalUnsupervisedDataset(
            root=config["data_root"],
            split="train",
            num_views=config["num_views"],
            device=DEVICE  # 数据集也使用GPU设备
        )

        val_dataset = MathematicalUnsupervisedDataset(
            root=config["data_root"],
            split="test",
            num_views=config["num_views"],
            device=DEVICE
        )

        # 创建数据加载器 - 优化GPU设置
        train_loader = DataLoader(
            train_dataset,
            batch_size=config["batch_size"],
            shuffle=True,
            num_workers=config["num_workers"],
            pin_memory=True,  # 启用锁页内存，加速GPU传输
            persistent_workers=True,  # 保持worker进程，减少开销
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
    # 6. 构建数学增强的模型 - 移动到GPU
    # ============================
    print("\n🤖 初始化GPU加速的TopoCLIP模型...")
    try:
        model_config = config["model"]

        # 创建数学增强的模型
        model = TopoClipModel(
            num_views=config["num_views"],
            clip_model_name=model_config["clip_model"],
            clip_feat_dim=model_config["clip_feat_dim"],
            view_embed_dim=model_config["view_embed_dim"],
            fusion_dim=model_config["fusion_dim"],
            decoder_hidden_dim=model_config["decoder_hidden_dim"],
            feat3d_dim=model_config["feat3d_dim"],
            device=DEVICE,  # 模型使用指定设备
            use_mathematical_enhancement=True
        )

        # 计算参数量和显存需求
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        # 估算模型显存占用
        if DEVICE.type == "cuda":
            # 创建一个虚拟输入来估算显存
            dummy_batch_size = 2
            dummy_input = torch.randn(dummy_batch_size, config["num_views"], 3, 224, 224).to(DEVICE)
            dummy_view_ids = torch.randint(0, config["num_views"], (dummy_batch_size, config["num_views"])).to(DEVICE)

            # 前向传播估算显存
            torch.cuda.reset_peak_memory_stats()
            with torch.cuda.amp.autocast():
                _ = model(dummy_input, dummy_view_ids)
            memory_usage = torch.cuda.max_memory_allocated() / 1024**3  # GB

            print(f"✅ 模型显存估算: {memory_usage:.2f} GB (批次大小={dummy_batch_size})")
            torch.cuda.empty_cache()

        print(f"✅ 模型创建成功")
        print(f"   - 总参数: {total_params:,}")
        print(f"   - 可训练参数: {trainable_params:,}")
        print(f"   - 模型已加载到: {next(model.parameters()).device}")

    except Exception as e:
        print(f"❌ 模型初始化失败: {e}")
        import traceback
        traceback.print_exc()
        return

    # ============================
    # 7. 优化器与调度器 - 保持不变
    # ============================
    train_config = config["train"]

    optimizer = optim.AdamW(
        model.parameters(),
        lr=train_config["lr"],
        weight_decay=0.01,
        betas=(0.9, 0.999)
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=train_config["epochs"],
        eta_min=train_config["lr"] * 0.01
    )

    print(f"✅ 优化器: AdamW (lr={train_config['lr']})")
    print(f"✅ 学习率调度: 余弦退火")
    print(f"✅ 混合精度训练: {train_config['amp']}")

    # ============================
    # 8. 数学增强的损失函数
    # ============================
    criterion = build_mathematical_loss(config)
    criterion = criterion.to(DEVICE)  # 损失函数也移动到GPU
    print(f"✅ 损失函数已加载到GPU")

    # ============================
    # 9. 构建数学增强的训练器
    # ============================
    print("\n⚙️ 构建GPU优化的训练器...")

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
    # 10. 开始GPU加速训练
    # ============================
    print("\n" + "="*60)
    print("🚀 开始GPU加速的数学增强无监督训练...")
    print("="*60)
    print("🎯 GPU优化特性:")
    print("   ✅ 混合精度训练 (AMP) - 减少显存使用，加速计算")
    print("   ✅ 锁页内存 (pin_memory) - 加速CPU到GPU数据传输")
    print("   ✅ 多线程数据加载 - 并行预处理")
    print("   ✅ CUDA基准优化 - 自动选择最快算法")
    print("="*60)

    try:
        # 训练前清空显存
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()  # 等待所有操作完成

        trainer.train(train_config["epochs"])

    except KeyboardInterrupt:
        print("\n训练被用户中断")
        trainer.save_checkpoint(trainer.current_epoch, is_best=False)
    except torch.cuda.OutOfMemoryError as e:
        print(f"❌ GPU显存不足: {e}")
        print("💡 尝试减小批次大小或使用梯度累积")
    except Exception as e:
        print(f"❌ 训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # 训练完成后清空显存
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
