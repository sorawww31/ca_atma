import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()


@dataclass
class ExpConfig:
    image_dir: Path = Path("")
    crop_dir: Path = Path("")
    use_crops: bool = False  # 事前クロップ済み画像を使用（高速化）
    # モデル設定
    model_name: str = "tf_efficientnetv2_b3.in21k_ft_in1k"
    num_classes: int = 11  # label_id 0-10
    pretrained: bool = True
    img_size: int = 224

    # 学習設定
    batch_size: int = 128
    num_workers: int = 8
    epochs: int = 40
    lr: float = 5e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.0

    mixup_alpha: float = 1.0
    cutmix_alpha: float = 1.0
    mix_prob: float = 0.1
    switch_prob: float = 1.0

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
    skip_preprocess: bool = True
    nms_iou_thr: float = 1.0

    # Frame-based soft label dataset settings
    use_frame_dataset: bool = True  # フレームベースのソフトラベルデータセットを使用
    frame_crop_dir: Path = Path("")  # フレームクロップ画像の保存先
    frame_metadata_path: Path = Path("")  # メタデータJSONのパス

    min_visibility: float = 0.1  # bboxの最小可視率（これ以下は無視）
    min_main_visibility: float = 0.5  # 少なくとも1つのbboxがこの可視率以上である必要
    max_retry: int = 100  # 人が写っていない場合の再クロップ最大試行回数

    # ArcFace settings
    use_arcface: bool = True  # ArcFaceを使用するか
    embedding_dim: int = 512  # 埋め込みベクトルの次元数
    arcface_s: float = 30.0  # ArcFaceのスケールパラメータ
    arcface_m: float = 0.5  # ArcFaceの角度マージン

    # EMA settings
    use_ema: bool = False  # Exponential Moving Average を使用するか
    ema_decay: float = 0.995  # EMAの減衰率

    # Inference settings (ArcFace mode)
    similarity_threshold: float = 0.5  # 未知選手検出の類似度閾値

    # Post-processing settings
    use_postprocess: bool = True  # 後処理を使用するか
    per_class_thresholds: Optional[list] = (
        None  # クラス別閾値（Noneの場合はOOFから自動探索）
    )
    spatial_distance_threshold: float = 200.0  # 同一ID bbox間の最大許容距離（ピクセル）
    use_spatial_validation: bool = True  # 空間整合性検証を使用するか

    unknown_label: int = -1  # 未知選手のラベル
    threshold_search_steps: int = 100  # 閾値探索のグリッド数
    gem_p: Optional[float] = 3.0  # GeM poolingのp値

    # TTA (Test Time Augmentation) settings
    use_tta: bool = True  # TTAを使用するか
    tta_hflip: bool = True  # 水平フリップTTAを使用するか
    tta_scales: Optional[list] = field(
        default_factory=lambda: [0.9, 1.0, 1.1]
    )  # Multi-scaleの倍率リスト（例: [0.9, 1.0, 1.1]）

    # Validation multi-crop settings
    use_multi_crop_val: bool = True  # マルチクロップ検証を使用するか
    val_num_crops: int = 5  # 検証時の1人あたりクロップ数
    val_min_iou: float = 0.5  # クロップの最小IoU
    val_area_scale_range: tuple = field(
        default_factory=lambda: (0.75, 1.25)
    )  # 面積スケール範囲

    # 事前生成IoUクロップ設定
    preprocessed_iou_dir: Optional[Path] = (
        None  # 事前生成IoUクロップのディレクトリ（Noneの場合はオンザフライ生成）
    )

    # Pseudo-labeling settings
    use_pseudo_label: bool = False  # 擬似ラベルを使用するか
    pseudo_label_threshold: float = 0.85  # 信頼度閾値（類似度がこれ以上のサンプルを採用）
    pseudo_label_iterations: int = 2  # 擬似ラベル学習のイテレーション数（0のとき通常学習のみ）

    # ========================================
    # Phase/Ensemble Settings (コンペ終盤用)
    # ========================================
    
    # Phase設定: "phase1" (5-Fold), "phase2" (全データ), "ensemble" (推論のみ)
    phase: str = "phase1"
    
    # Phase 2用設定
    train_full_data: bool = False  # Trueで全データ訓練（Foldなし）
    phase1_output_dir: Optional[Path] = None  # Phase 1の出力ディレクトリ（擬似ラベル参照用）
    phase2_seeds: list = field(default_factory=lambda: [100, 101, 102])  # Phase 2で使用するシード
    
    # Ensemble推論設定
    ensemble_mode: str = "concat"  # "concat" or "average"
    ensemble_dirs: Optional[list] = field(default_factory=lambda: [])  # アンサンブル対象ディレクトリ
    oof_source_dirs: Optional[list] = field(default_factory=lambda: [])  # OOF取得元（閾値最適化用）
