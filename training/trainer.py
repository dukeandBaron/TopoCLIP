import os
import torch
from torch.cuda.amp import GradScaler
from tqdm import tqdm
import time
import math

class MathematicalTrainer:
    """GPU优化的数学增强训练器 - 兼容性修复版本"""

    def __init__(self, model, train_loader, val_loader, optimizer, scheduler,
                 criterion, device, save_dir, config, accum_steps=1, amp=True, log_interval=20):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion
        self.device = device
        self.save_dir = save_dir
        self.config = config
        os.makedirs(save_dir, exist_ok=True)

        self.accum_steps = accum_steps
        self.use_amp = amp
        self.log_interval = log_interval
        self.scaler = GradScaler(enabled=amp)

        self.best_loss = float('inf')
        self.current_epoch = 0
        self.train_losses = []
        self.val_losses = []

        # GPU监控设置
        self.gpu_monitor = (device.type == 'cuda')
        if self.gpu_monitor:
            torch.backends.cudnn.benchmark = True

        print(f"✅ GPU训练器初始化完成")
        print(f"   - 设备: {device}")
        print(f"   - 混合精度: {amp}")
        print(f"   - 梯度累积: {accum_steps}步")
        print(f"   - 日志间隔: {log_interval}批次")

    def _get_gpu_memory_info(self):
        """获取GPU内存信息"""
        if self.gpu_monitor:
            allocated = torch.cuda.memory_allocated() / 1024**3
            cached = torch.cuda.memory_reserved() / 1024**3
            return allocated, cached
        return 0, 0

    def _clear_gpu_cache(self):
        """清空GPU缓存"""
        if self.gpu_monitor:
            torch.cuda.empty_cache()

    def save_checkpoint(self, epoch, is_best=False):
        """保存检查点"""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_loss": self.best_loss,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "config": self.config
        }

        # 保存最新检查点
        last_path = os.path.join(self.save_dir, "last_checkpoint.pth")
        torch.save(checkpoint, last_path)

        # 保存最佳模型
        if is_best:
            best_path = os.path.join(self.save_dir, "best_model.pth")
            torch.save({
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "best_loss": self.best_loss,
                "config": self.config
            }, best_path)
            print(f"💾 保存最佳模型: {best_path} (损失: {self.best_loss:.4f})")

    def validate(self):
        """GPU优化的验证 - 兼容性修复"""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        # 清空GPU缓存
        self._clear_gpu_cache()

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="验证", leave=False):
                if batch is None:
                    continue

                try:
                    # 异步数据传输到GPU
                    images = batch["images"].to(self.device, non_blocking=True)
                    view_ids = batch["view_ids"].to(self.device, non_blocking=True)
                    clip_features = batch["clip_feat"].to(self.device, non_blocking=True)

                    # 修复：使用兼容的autocast API
                    if self.use_amp and self.device.type == 'cuda':
                        with torch.cuda.amp.autocast():
                            feat_3d, view_logits = self.model(images, view_ids)
                            loss_dict = self.criterion(feat_3d, view_logits, clip_features, view_ids)
                    else:
                        feat_3d, view_logits = self.model(images, view_ids)
                        loss_dict = self.criterion(feat_3d, view_logits, clip_features, view_ids)

                    # 确保损失是标量
                    if isinstance(loss_dict['total'], torch.Tensor):
                        total_loss += loss_dict['total'].item()
                    else:
                        total_loss += loss_dict['total']
                    num_batches += 1

                except Exception as e:
                    print(f"❌ 验证批次处理错误: {e}")
                    continue

        avg_loss = total_loss / num_batches if num_batches > 0 else float('inf')
        return avg_loss

    def train_epoch(self, epoch):
        """GPU优化的训练轮次 - 兼容性修复"""
        self.model.train()
        total_loss = 0.0
        loss_components = {
            'total': 0.0,
            'consistency': 0.0,
            'topology': 0.0,
            'semantic': 0.0,
            'view': 0.0
        }

        # 清空GPU缓存
        self._clear_gpu_cache()

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        self.optimizer.zero_grad()

        start_time = time.time()
        batch_times = []

        for step, batch in enumerate(pbar):
            if batch is None:
                continue

            batch_start = time.time()

            try:
                # 异步数据传输
                images = batch["images"].to(self.device, non_blocking=True)
                view_ids = batch["view_ids"].to(self.device, non_blocking=True)
                clip_features = batch["clip_feat"].to(self.device, non_blocking=True)

                # 修复：使用兼容的autocast API
                if self.use_amp and self.device.type == 'cuda':
                    with torch.cuda.amp.autocast():
                        # 前向传播
                        feat_3d, view_logits = self.model(images, view_ids)

                        # 损失计算
                        loss_dict = self.criterion(feat_3d, view_logits, clip_features, view_ids)
                        loss = loss_dict['total'] / self.accum_steps
                else:
                    # 不使用混合精度
                    feat_3d, view_logits = self.model(images, view_ids)
                    loss_dict = self.criterion(feat_3d, view_logits, clip_features, view_ids)
                    loss = loss_dict['total'] / self.accum_steps

                # 反向传播
                self.scaler.scale(loss).backward()

                # 梯度累积
                if (step + 1) % self.accum_steps == 0:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()

                # 统计信息
                if isinstance(loss_dict['total'], torch.Tensor):
                    total_loss += loss_dict['total'].item()
                    loss_components['total'] += loss_dict['total'].item()
                else:
                    total_loss += loss_dict['total']
                    loss_components['total'] += loss_dict['total']

                # 收集各损失组件
                for key in ['consistency', 'topology', 'semantic', 'view']:
                    if f'loss_{key}' in loss_dict:
                        if isinstance(loss_dict[f'loss_{key}'], torch.Tensor):
                            loss_components[key] += loss_dict[f'loss_{key}'].item()
                        else:
                            loss_components[key] += loss_dict[f'loss_{key}']

                # 计算批次时间
                batch_time = time.time() - batch_start
                batch_times.append(batch_time)

                # 更新进度条
                if (step + 1) % self.log_interval == 0:
                    avg_loss = total_loss / (step + 1)
                    avg_batch_time = sum(batch_times[-10:]) / min(10, len(batch_times))
                    remaining_batches = len(self.train_loader) - step - 1
                    eta_seconds = avg_batch_time * remaining_batches

                    # 获取GPU内存信息
                    alloc_mem, cache_mem = self._get_gpu_memory_info()

                    pbar.set_postfix({
                        'Loss': f"{avg_loss:.4f}",
                        'GPU_Mem': f"{alloc_mem:.1f}GB",
                        'BatchTime': f"{avg_batch_time:.3f}s",
                        'ETA': f"{eta_seconds/60:.1f}m"
                    })

            except Exception as e:
                print(f"❌ 在第{step}个批次发生错误: {e}")
                import traceback
                traceback.print_exc()
                # 重置梯度并继续
                self.optimizer.zero_grad()
                continue

        # 计算平均损失
        num_batches = len(self.train_loader)
        avg_losses = {key: value / num_batches for key, value in loss_components.items()}

        epoch_time = time.time() - start_time
        print(f"⏱️  Epoch {epoch} 耗时: {epoch_time:.1f}s")

        return avg_losses

    def train(self, max_epochs):
        """完整的GPU优化训练循环"""
        print(f"🚀 开始GPU训练，总轮次: {max_epochs}")
        print(f"📊 训练样本数: {len(self.train_loader.dataset)}")
        print(f"📊 每轮批次: {len(self.train_loader)}")
        print(f"📊 验证样本数: {len(self.val_loader.dataset)}")

        for epoch in range(1, max_epochs + 1):
            self.current_epoch = epoch

            print(f"\n" + "="*50)
            print(f"📈 第 {epoch}/{max_epochs} 轮")
            print("="*50)

            # 训练一个轮次
            train_start = time.time()
            train_metrics = self.train_epoch(epoch)
            train_time = time.time() - train_start

            # 学习率调度
            self.scheduler.step()
            current_lr = self.scheduler.get_last_lr()[0]

            # 验证
            val_start = time.time()
            val_loss = self.validate()
            val_time = time.time() - val_start

            # 保存损失历史
            self.train_losses.append(train_metrics['total'])
            self.val_losses.append(val_loss)

            # 打印统计信息
            print(f"📊 训练统计:")
            print(f"   - 总损失: {train_metrics['total']:.4f}")
            print(f"   - 一致性损失: {train_metrics.get('consistency', 0):.4f}")
            print(f"   - 拓扑损失: {train_metrics.get('topology', 0):.4f}")
            print(f"   - 语义损失: {train_metrics.get('semantic', 0):.4f}")
            print(f"   - 学习率: {current_lr:.6f}")
            print(f"   - 验证损失: {val_loss:.4f}")
            print(f"   - 训练时间: {train_time:.1f}s")
            print(f"   - 验证时间: {val_time:.1f}s")

            # GPU内存信息
            if self.gpu_monitor:
                alloc_mem, cache_mem = self._get_gpu_memory_info()
                print(f"   - GPU内存: {alloc_mem:.1f}GB / {cache_mem:.1f}GB")

            # 保存最佳模型
            is_best = val_loss < self.best_loss
            if is_best:
                if epoch > 1:
                    print(f"🎯 新的最佳模型! {self.best_loss:.4f} → {val_loss:.4f}")
                self.best_loss = val_loss

            # 保存检查点
            self.save_checkpoint(epoch, is_best=is_best)

            # 每10轮保存中间结果
            if epoch % 10 == 0:
                intermediate_path = os.path.join(self.save_dir, f"epoch_{epoch}.pth")
                torch.save(self.model.state_dict(), intermediate_path)
                print(f"💾 保存中间模型: {intermediate_path}")

            # 清空GPU缓存
            self._clear_gpu_cache()

        print(f"\n🎉 训练完成! 最佳验证损失: {self.best_loss:.4f}")

        # 最终清空
        self._clear_gpu_cache()

    def load_checkpoint(self, checkpoint_path):
        """加载检查点"""
        if not os.path.exists(checkpoint_path):
            print(f"❌ 检查点文件不存在: {checkpoint_path}")
            return False

        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)

            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

            self.best_loss = checkpoint['best_loss']
            self.train_losses = checkpoint['train_losses']
            self.val_losses = checkpoint['val_losses']
            self.current_epoch = checkpoint['epoch']

            print(f"✅ 加载检查点: {checkpoint_path}")
            print(f"   - 轮次: {self.current_epoch}")
            print(f"   - 最佳损失: {self.best_loss:.4f}")

            return True

        except Exception as e:
            print(f"❌ 加载检查点失败: {e}")
            return False