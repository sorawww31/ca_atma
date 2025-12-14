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

    mixup_alpha: float = 1.0
    cutmix_alpha: float = 1.0
    prob: float = 1.0
    switch_prob: float = 0

    optimizer: str = "AdamW"
    scheduler: str = "CosineAnnealingLR"
    num_warmup_steps: int = 0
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

    # Frame-based soft label dataset settings
    use_frame_dataset: bool = True  # フレームベースのソフトラベルデータセットを使用
    frame_crop_dir: Path = Path("")  # フレームクロップ画像の保存先
    frame_metadata_path: Path = Path("")  # メタデータJSONのパス
    min_visibility: float = 0.1  # bboxの最小可視率（これ以下は無視）
    min_main_visibility: float = 0.5  # 少なくとも1つのbboxがこの可視率以上である必要
    max_retry: int = 20  # 人が写っていない場合の再クロップ最大試行回数

    # ArcFace settings
    use_arcface: bool = False  # ArcFaceを使用するか
    embedding_dim: int = 512  # 埋め込みベクトルの次元数
    arcface_s: float = 30.0  # ArcFaceのスケールパラメータ
    arcface_m: float = 0.5  # ArcFaceの角度マージン

    # EMA settings
    use_ema: bool = False  # Exponential Moving Average を使用するか
    ema_decay: float = 0.995  # EMAの減衰率

    # Inference settings (ArcFace mode)
    similarity_threshold: float = 0.5  # 未知選手検出の類似度閾値
