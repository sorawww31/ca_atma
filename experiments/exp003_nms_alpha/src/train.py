"""選手再識別の学習スクリプト"""

import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.utils.data
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from src.datasets import create_dataloader
from src.models import create_model
from src.nms import apply_nms_per_frame
from timm.data.mixup import Mixup
from timm.loss import SoftTargetCrossEntropy

import wandb


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    mixup_fn: Mixup,
    device: str,
) -> float:
    """1エポック分の学習"""
    model.train()
    total_loss = 0.0
    num_samples = 0

    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        if mixup_fn is not None:
            images, labels = mixup_fn(images, labels)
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
) -> tuple[float, float, float]:
    """モデルの検証"""
    model.eval()
    total_loss = 0.0
    correct = 0
    num_samples = 0
    all_preds = []
    all_labels = []

    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += (preds == labels).sum().item()
        num_samples += images.size(0)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    accuracy = correct / num_samples
    macro_f1 = f1_score(all_labels, all_preds, average="macro")

    return total_loss / num_samples, accuracy, macro_f1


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
    train_df = apply_nms_per_frame(train_df, iou_thr=cfg.exp.nms_iou_thr)
    LOGGER.debug(f"Train samples after NMS: {len(train_df)}")

    # quarterでグループ分割（データリーケージ防止のためゲーム単位で分割）
    train_df["group"] = train_df["quarter"]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=cfg.exp.seed)

    # 最初のfoldを検証用に使用
    for fold, (train_idx, val_idx) in enumerate(
        sgkf.split(train_df, train_df["label_id"], train_df["group"])
    ):
        train_data = train_df.iloc[train_idx]
        val_data = train_df.iloc[val_idx]

        # train_main関数内のループにて
        train_labels_set = set(train_data["label_id"].unique())
        val_labels_set = set(val_data["label_id"].unique())

        # 検証データの選手が、ちゃんと学習データに含まれているか確認
        unseen_players = val_labels_set - train_labels_set
        if unseen_players:
            LOGGER.warning(
                f"注意: 学習データに含まれない選手が検証データに {len(unseen_players)} 人います。"
            )
            # これが多いと、F1スコアの上限が下がります
        LOGGER.info(
            f"[Fold {fold + 1}] Train: {len(train_data)}, Validation: {len(val_data)}"
        )
        LOGGER.debug(f"Validation quarters: {val_data['quarter'].unique()}")

        # データローダー作成
        crop_dir = cfg.exp.crop_dir / "train" if cfg.exp.use_crops else None
        train_loader = create_dataloader(
            train_data,
            cfg.exp.image_dir,
            cfg.exp.img_size,
            cfg.exp.batch_size,
            cfg.exp.num_workers,
            is_train=True,
            crop_dir=crop_dir,
        )
        val_loader = create_dataloader(
            val_data,
            cfg.exp.image_dir,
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
        LOGGER.info(f"Using model: {cfg.exp.model_name}")

        # 損失関数とオプティマイザ
        criterion = SoftTargetCrossEntropy()
        val_criterion = nn.CrossEntropyLoss()
        mixup_fn = Mixup(
            mixup_alpha=0.8,
            cutmix_alpha=1.0,
            label_smoothing=0.1,
            num_classes=cfg.exp.num_classes,
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.exp.lr, weight_decay=cfg.exp.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.exp.epochs
        )

        # 学習ループ
        best_acc = 0.0
        best_f1 = 0.0
        for epoch in range(cfg.exp.epochs):
            train_loss = train_one_epoch(
                model, train_loader, criterion, optimizer, mixup_fn, cfg.exp.device
            )
            val_loss, val_acc, val_f1 = validate(
                model, val_loader, val_criterion, cfg.exp.device
            )
            scheduler.step()
            wandb_log = {
                "val_acc": val_acc,
                "val_f1": val_f1,
                "val_loss": val_loss,
                "train_loss": train_loss,
                "lr": optimizer.param_groups[0]["lr"],
            }
            wandb.log(wandb_log)
            LOGGER.info(
                f"[Epoch {epoch}] Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}"
            )

            if val_f1 > best_f1:
                best_acc = val_acc
                best_f1 = val_f1
                best_model = model
                best_epoch = epoch
        torch.save(
            best_model.state_dict(),
            cfg.env.exp_output_dir / f"{cfg.exp.model_name}_{fold}.pth",
        )
        LOGGER.info(
            f"[Fold {fold + 1} Epoch {best_epoch}] Best model saved! Acc: {best_acc:.4f}, F1: {best_f1:.4f}"
        )

        LOGGER.info(
            f"[Fold {fold + 1}] Training completed. Best accuracy: {best_acc:.4f}, Best F1: {best_f1:.4f}"
        )
