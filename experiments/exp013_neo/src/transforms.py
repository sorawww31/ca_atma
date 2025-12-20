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
            A.ShiftScaleRotate(
                shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5
            ),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
            A.CoarseDropout(
                max_holes=1,  # 穴の数（1個の大きな隠れを想定）
                max_height=int(img_size * 0.4),  # 最大で画像の40%の高さを隠す
                max_width=int(img_size * 0.4),  # 最大で画像の40%の幅を隠す
                min_holes=1,
                min_height=int(img_size * 0.2),  # 最小でも20%は隠す
                min_width=int(img_size * 0.2),
                fill_value=0,  # 黒色で埋める
                p=0.3,  # 50%の確率で発動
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
