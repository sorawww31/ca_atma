import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass
class ExpConfig:
    image_dir: Path = Path("")
    crop_dir: Path = Path("")
    use_crops: bool = True  # 事前クロップ済み画像を使用（高速化）
    # モデル設定
    model_name: str = "resnet18"
    num_classes: int = 11  # label_id 0-10
    pretrained: bool = True
    img_size: int = 224

    # 学習設定
    batch_size: int = 128
    num_workers: int = 8
    epochs: int = 20
    lr: float = 1e-3
    weight_decay: float = 1e-4

    # 検証設定
    val_ratio: float = 0.2
    seed: int = 42

    # デバイス
    device: str = "cuda"

    debug: bool = False
    seed: int = 42
    folds: list = field(default_factory=lambda: [0, 1, 2, 3, 4])
    n_splits: int = 5
    wandb_project_name: str = os.getenv("COMPETITION")
    use_wandb: bool = False
    only_predict: bool = False
    skip_preprocess: bool = False
    nms_iou_thr: float = 1.0
