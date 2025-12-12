"""選手再識別の学習スクリプト"""

import pandas as pd
import torch
import torch.nn as nn
import torch.utils.data
import tqdm
from sklearn.model_selection import StratifiedGroupKFold
from src.config import Config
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

    pbar = tqdm(loader, desc="学習")
    for batch in pbar:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        num_samples += images.size(0)
        pbar.set_postfix({"loss": total_loss / num_samples})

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


def train_main():
    cfg = Config()
    print(f"設定: {cfg}")

    # シード設定
    torch.manual_seed(cfg.seed)

    # データ読み込み
    train_df = pd.read_csv(cfg.data_dir / "train_meta.csv")
    print(f"学習サンプル数: {len(train_df)}")

    # quarterでグループ分割（データリーケージ防止のためゲーム単位で分割）
    train_df["group"] = train_df["quarter"]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=cfg.seed)

    # 最初のfoldを検証用に使用
    train_idx, val_idx = next(
        sgkf.split(train_df, train_df["label_id"], train_df["group"])
    )
    train_data = train_df.iloc[train_idx]
    val_data = train_df.iloc[val_idx]

    print(f"学習: {len(train_data)}, 検証: {len(val_data)}")
    print(f"検証quarters: {val_data['quarter'].unique()}")

    # データローダー作成
    crop_dir = cfg.crop_dir / "train" if cfg.use_crops else None
    train_loader = create_dataloader(
        train_data,
        cfg.image_dir,
        cfg.img_size,
        cfg.batch_size,
        cfg.num_workers,
        is_train=True,
        crop_dir=crop_dir,
    )
    val_loader = create_dataloader(
        val_data,
        cfg.image_dir,
        cfg.img_size,
        cfg.batch_size,
        cfg.num_workers,
        is_train=False,
        crop_dir=crop_dir,
    )

    # モデル作成
    model = create_model(cfg.model_name, cfg.num_classes, cfg.pretrained)
    model = model.to(cfg.device)
    print(f"モデル: {cfg.model_name}")

    # 損失関数とオプティマイザ
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    # 学習ループ
    best_acc = 0.0
    for epoch in range(cfg.epochs):
        print(f"\nエポック {epoch + 1}/{cfg.epochs}")

        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, cfg.device
        )
        val_loss, val_acc = validate(model, val_loader, criterion, cfg.device)
        scheduler.step()

        print(
            f"学習Loss: {train_loss:.4f}, 検証Loss: {val_loss:.4f}, 検証Acc: {val_acc:.4f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), cfg.output_dir / "best_model.pth")
            print(f"ベストモデルを保存! Acc: {best_acc:.4f}")

    print(f"\n学習完了。ベスト精度: {best_acc:.4f}")
