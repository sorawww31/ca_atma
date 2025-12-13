"""選手再識別の学習スクリプト"""

import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.utils.data
import tqdm
import wandb
from sklearn.model_selection import StratifiedGroupKFold
from src.datasets import create_dataloader
from src.models import create_model


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str,
) -> float:
    """1エポック分の学習"""
    model.train()
    total_loss = 0.0
    num_samples = 0

    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        num_samples += images.size(0)

    return total_loss / num_samples


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: str,
) -> tuple[float, float]:
    """モデルの検証"""
    model.eval()
    total_loss = 0.0
    correct = 0
    num_samples = 0

    for batch in tqdm(loader, desc="検証"):
        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += (preds == labels).sum().item()
        num_samples += images.size(0)

    return total_loss / num_samples, correct / num_samples


def set_seed(seed: int = 42) -> None:
    """
    乱数シードを設定する

    Args:
        seed: シード値（デフォルト: 42）
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def train_main(cfg, LOGGER):
    # シード設定
    set_seed(cfg.exp.seed)

    # データ読み込み
    train_df = pd.read_csv(cfg.env.input_dir / "train_meta.csv")
    LOGGER.debug(f"Train samples: {len(train_df)}")

    # quarterでグループ分割（データリーケージ防止のためゲーム単位で分割）
    train_df["group"] = train_df["quarter"]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=cfg.exp.seed)

    # 最初のfoldを検証用に使用
    for fold, (train_idx, val_idx) in enumerate(
        sgkf.split(train_df, train_df["label_id"], train_df["group"])
    ):
        train_data = train_df.iloc[train_idx]
        val_data = train_df.iloc[val_idx]

        LOGGER.info(f"[Fold {fold + 1}] Train: {len(train_data)}, Val: {len(val_data)}")
        LOGGER.debug(f"検証quarters: {val_data['quarter'].unique()}")

        # データローダー作成
        crop_dir = cfg.env.crop_dir / "train" if cfg.exp.use_crops else None
        train_loader = create_dataloader(
            train_data,
            cfg.env.image_dir,
            cfg.exp.img_size,
            cfg.exp.batch_size,
            cfg.exp.num_workers,
            is_train=True,
            crop_dir=crop_dir,
        )
        val_loader = create_dataloader(
            val_data,
            cfg.env.image_dir,
            cfg.exp.img_size,
            cfg.exp.batch_size,
            cfg.exp.num_workers,
            is_train=False,
            crop_dir=crop_dir,
        )

        # モデル作成
        model = create_model(
            cfg.exp.model_name, cfg.exp.num_classes, cfg.exp.pretrained
        )
        model = model.to(cfg.exp.device)
        LOGGER.info(f"モデル: {cfg.exp.model_name}")

        # 損失関数とオプティマイザ
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.exp.lr, weight_decay=cfg.exp.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.exp.epochs
        )

        # 学習ループ
        best_acc = 0.0
        for epoch in range(cfg.exp.epochs):
            train_loss = train_one_epoch(
                model, train_loader, criterion, optimizer, cfg.exp.device
            )
            val_loss, val_acc = validate(model, val_loader, criterion, cfg.exp.device)
            scheduler.step()
            wandb_log = {
                "val_acc": val_acc,
                "val_loss": val_loss,
                "train_loss": train_loss,
                "lr": optimizer.param_groups[0]["lr"],
            }
            wandb.log(wandb_log)
            if epoch % 10 == 0:
                LOGGER.info(
                    f"[Epoch {epoch + 1}] Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
                )

            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(
                    model.state_dict(),
                    cfg.env.exp_output_dir / f"best_model_{fold}.pth",
                )
                LOGGER.info(
                    f"[Fold {fold + 1} Epoch {epoch + 1}] Best model saved! Acc: {best_acc:.4f}"
                )

        LOGGER.info(
            f"\n[Fold {fold + 1}] Training completed. Best accuracy: {best_acc:.4f}"
        )
