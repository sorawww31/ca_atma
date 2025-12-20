"""共通ユーティリティ関数

重複コードを統合:
- worker_init_fn: DataLoaderワーカー初期化
- set_seed: 乱数シード設定
- get_frame_key: フレーム識別キー生成
- get_image_path: 画像パス生成
- load_image: キャッシュ付き画像読み込み
"""

import os
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch


def worker_init_fn(worker_id: int) -> None:
    """DataLoaderのワーカー初期化関数（再現性確保用）

    各ワーカーで異なるが決定的なシードを設定する。
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """乱数シードを設定する

    Args:
        seed: シード値（デフォルト: 42）
        deterministic: 決定的モードを有効にするか（再現性重視、若干遅くなる）
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # torch.use_deterministic_algorithms(True, warn_only=True)


def get_frame_key(row: pd.Series) -> str:
    """フレームを一意に識別するキーを生成"""
    return f"{row['quarter']}__{row['angle']}__{int(row['session']):02d}__{int(row['frame']):02d}"


def get_image_path(row: pd.Series, image_dir: Path) -> Path:
    """行データから画像パスを生成（訓練用）"""
    fname = f"{row['quarter']}__{row['angle']}__{int(row['session']):02d}__{int(row['frame']):02d}.jpg"
    return image_dir / fname


def get_image_path_from_rel(row: pd.Series, image_dir: Path) -> Path:
    """行データから画像パスを生成（推論用、rel_path使用）"""
    return image_dir / row["rel_path"]


def load_image(img_path: Path, cache: dict = None) -> np.ndarray:
    """キャッシュ付き画像読み込み

    Args:
        img_path: 画像パス
        cache: 画像キャッシュ辞書（オプション）

    Returns:
        RGB画像のnumpy配列
    """
    path_str = str(img_path)
    if cache is not None and path_str in cache:
        return cache[path_str]

    img = cv2.imread(path_str)
    if img is None:
        raise FileNotFoundError(f"画像を読み込めませんでした: {img_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    if cache is not None:
        cache[path_str] = img

    return img


def get_optimizer(
    model,
    optimizer_name: str,
    scheduler_name: str,
    lr: float,
    weight_decay: float,
    epochs: int,
    num_warmup_steps: int = 0,
):
    """オプティマイザとスケジューラを作成

    Args:
        model: PyTorchモデル
        optimizer_name: オプティマイザ名 ("AdamW" or "Adam")
        scheduler_name: スケジューラ名 ("CosineAnnealingLR")
        lr: 学習率
        weight_decay: 重み減衰
        epochs: エポック数
        num_warmup_steps: ウォームアップステップ数

    Returns:
        (optimizer, scheduler) タプル
    """
    from transformers import get_cosine_schedule_with_warmup

    if optimizer_name == "AdamW":
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
    elif optimizer_name == "Adam":
        optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
    else:
        raise ValueError(f"Invalid optimizer name: {optimizer_name}")

    if scheduler_name == "CosineAnnealingLR":
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=epochs
        )
    else:
        raise ValueError(f"Invalid scheduler name: {scheduler_name}")

    return optimizer, scheduler
