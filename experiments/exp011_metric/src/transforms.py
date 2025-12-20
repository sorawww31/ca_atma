"""画像変換（Transform）定義

Albumentationsを使用した訓練・検証用Transform。
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2

# ImageNet統計量
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transform(img_size: int, seed: int = 42) -> A.Compose:
    """訓練用augmentationを取得

    Args:
        img_size: 出力画像サイズ
        seed: ランダムシード

    Returns:
        Albumentations Compose
    """
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.Affine(
                translate_percent={"x": (-0.1, 0.1), "y": (-0.1, 0.1)},
                scale=(0.9, 1.1),
                rotate=(-15, 15),
                p=0.5,
            ),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
            A.CoarseDropout(
                num_holes_range=(1, 1),  # 穴の数（1個の大きな隠れを想定）
                hole_height_range=(0.2, 0.4),  # 画像の20-40%の高さを隠す
                hole_width_range=(0.2, 0.4),  # 画像の20-40%の幅を隠す
                fill=0,  # 黒色で埋める
                p=0.3,  # 30%の確率で発動
            ),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ],
        seed=seed,
    )


def get_val_transform(img_size: int, seed: int = 42) -> A.Compose:
    """検証/テスト用変換を取得

    Args:
        img_size: 出力画像サイズ
        seed: ランダムシード

    Returns:
        Albumentations Compose
    """
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ],
        seed=seed,
    )
