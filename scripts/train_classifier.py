"""
双头分类网络训练脚本
用法: python scripts/train_classifier.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from models.dual_head_classifier import DualHeadClassifier, DualHeadLoss
from models.config import *


def build_dataloaders():
    """
    数据加载 (占位 — 根据实际数据组织方式实现)
    关键: 确保同一小区不在训练/验证/测试之间泄漏
    """
    # TODO: 实现 LeafDataset，按小区 split
    train_loader = None
    val_loader = None
    test_loader = None
    return train_loader, val_loader, test_loader


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for batch in loader:
        images = batch["image"].to(device)
        w_labels = batch["water_label"].to(device)
        n_labels = batch["nitrogen_label"].to(device)

        optimizer.zero_grad()
        w_logits, n_logits = model(images)
        loss, ce_w, ce_n, contrast = criterion(
            w_logits, n_logits, w_labels, n_labels,
            model.water_feat, model.nitrogen_feat
        )
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


def validate(model, loader, criterion, device):
    model.eval()
    correct_w, correct_n, total = 0, 0, 0
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            w_labels = batch["water_label"].to(device)
            n_labels = batch["nitrogen_label"].to(device)

            w_logits, n_logits = model(images)
            correct_w += (w_logits.argmax(1) == w_labels).sum().item()
            correct_n += (n_logits.argmax(1) == n_labels).sum().item()
            total += w_labels.size(0)

    return correct_w / total, correct_n / total


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = DualHeadClassifier(
        backbone_name=MODEL["backbone"],
        pretrained=MODEL["pretrained"],
        feature_dim=MODEL["feature_dim"],
    ).to(device)

    criterion = DualHeadLoss(lambda_contrastive=MODEL["lambda_contrastive"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=MODEL["lr"],
                                   weight_decay=MODEL["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MODEL["epochs"] - MODEL["warmup_epochs"]
    )

    train_loader, val_loader, test_loader = build_dataloaders()
    if train_loader is None:
        print("[INFO] DataLoader 尚未实现，请根据实际数据组织方式修改 build_dataloaders()")
        print("[INFO] 模型结构已就绪，等待数据接入训练")
        return

    writer = SummaryWriter(OUTPUT_LOGS)
    best_acc = 0.0

    for epoch in range(MODEL["epochs"]):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        acc_w, acc_n = validate(model, val_loader, criterion, device)

        if epoch >= MODEL["warmup_epochs"]:
            scheduler.step()

        writer.add_scalars("loss", {"train": train_loss}, epoch)
        writer.add_scalars("accuracy", {"water": acc_w, "nitrogen": acc_n}, epoch)

        if (acc_w + acc_n) / 2 > best_acc:
            best_acc = (acc_w + acc_n) / 2
            torch.save(model.state_dict(), OUTPUT_WEIGHTS / "best.pth")

        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | Loss {train_loss:.4f} | "
                  f"AccW {acc_w:.3f} | AccN {acc_n:.3f}")

    # 最终测试
    acc_w, acc_n = validate(model, test_loader, criterion, device)
    print(f"\nTest Accuracy — Water: {acc_w:.4f}  Nitrogen: {acc_n:.4f}")

    writer.close()


if __name__ == "__main__":
    main()
