# ============================================
# File: data/dataloader.py
# ============================================
from torch.utils.data import DataLoader
from .dataset import MultiView3DDataset

def get_dataloaders(root, batch_size, num_workers, num_views, device="cuda"):
    train_set = MultiView3DDataset(root, split="train", num_views=num_views, device=device)
    val_set   = MultiView3DDataset(root, split="test",  num_views=num_views, device=device)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )

    return train_loader, val_loader