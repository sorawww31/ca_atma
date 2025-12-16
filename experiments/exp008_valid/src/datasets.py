"""選手再識別用データセット"""

import random
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset


def worker_init_fn(worker_id: int) -> None:
    """DataLoaderのワーカー初期化関数（再現性確保用）

    各ワーカーで異なるが決定的なシードを設定する。
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_image_path(row: pd.Series, image_dir: Path) -> Path:
    """行データから画像パスを生成"""
    fname = f"{row['quarter']}__{row['angle']}__{row['session']:02d}__{row['frame']:02d}.jpg"
    return image_dir / fname


def get_image_path_predict(row: pd.Series, image_dir: Path) -> Path:
    """行データから画像パスを生成"""
    fname = row["rel_path"]
    return image_dir / fname


def get_train_transform(img_size: int) -> A.Compose:
    """学習用augmentationを取得"""
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5
            ),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]
    )


def get_val_transform(img_size: int) -> A.Compose:
    """検証/テスト用変換を取得"""
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]
    )


class PlayerDataset(Dataset):
    """選手バウンディングボックス分類用データセット"""

    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: Path,
        transform: A.Compose,
        is_test: bool = False,
        cache_images: bool = False,
        crop_dir: Path = None,
    ):
        # クロップファイル検索用に元のインデックスを保持
        self.original_indices = df.index.tolist()
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.is_test = is_test
        self.cache_images = cache_images
        self.image_cache = {}
        self.crop_dir = Path(crop_dir) if crop_dir else None
        self.use_crops = crop_dir is not None

    def __len__(self) -> int:
        return len(self.df)

    def _load_image(self, img_path: Path) -> np.ndarray:
        """キャッシュ付き画像読み込み"""
        if self.cache_images and str(img_path) in self.image_cache:
            return self.image_cache[str(img_path)]

        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"画像を読み込めませんでした: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.cache_images:
            self.image_cache[str(img_path)] = img

        return img

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]

        if self.use_crops:
            # 事前クロップ済み画像を直接読み込み（元のインデックスを使用）
            original_idx = self.original_indices[idx]
            crop_path = self.crop_dir / f"{original_idx}.jpg"
            crop = self._load_image(crop_path)
        else:
            # 全体画像を読み込んでクロップ
            img_path = get_image_path(row, self.image_dir)
            img = self._load_image(img_path)

            # パディング付きでバウンディングボックスをクロップ
            x, y, w, h = int(row["x"]), int(row["y"]), int(row["w"]), int(row["h"])
            img_h, img_w = img.shape[:2]

            # パディング追加（bboxサイズの10%）
            pad_w = int(w * 0.1)
            pad_h = int(h * 0.1)

            x1 = max(0, x - pad_w)
            y1 = max(0, y - pad_h)
            x2 = min(img_w, x + w + pad_w)
            y2 = min(img_h, y + h + pad_h)

            crop = img[y1:y2, x1:x2]

        # 変換を適用
        transformed = self.transform(image=crop)
        image = transformed["image"]

        result = {
            "image": image,
            "angle": row["angle"],
        }

        if not self.is_test:
            result["label"] = torch.tensor(row["label_id"], dtype=torch.long)

        return result


class PlayerDatasetPredict(Dataset):
    """選手バウンディングボックス分類用データセット"""

    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: Path,
        transform: A.Compose,
        cache_images: bool = False,
    ):
        # クロップファイル検索用に元のインデックスを保持
        self.original_indices = df.index.tolist()
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.cache_images = cache_images
        self.image_cache = {}

    def __len__(self) -> int:
        return len(self.df)

    def _load_image(self, img_path: Path) -> np.ndarray:
        """キャッシュ付き画像読み込み"""
        if self.cache_images and str(img_path) in self.image_cache:
            return self.image_cache[str(img_path)]

        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"画像を読み込めませんでした: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.cache_images:
            self.image_cache[str(img_path)] = img

        return img

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]

        img_path = get_image_path_predict(row, self.image_dir)
        img = self._load_image(img_path)

        # 変換を適用
        transformed = self.transform(image=img)
        image = transformed["image"]

        result = {
            "image": image,
            "angle": row["angle"],
        }

        return result


def compute_iou(box1: tuple, box2: tuple) -> float:
    """2つのボックス間のIoUを計算

    Args:
        box1: (x, y, w, h) 形式のボックス
        box2: (x, y, w, h) 形式のボックス

    Returns:
        IoU値
    """
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    # 交差領域を計算
    ix1 = max(x1, x2)
    iy1 = max(y1, y2)
    ix2 = min(x1 + w1, x2 + w2)
    iy2 = min(y1 + h1, y2 + h2)

    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    intersection = (ix2 - ix1) * (iy2 - iy1)
    area1 = w1 * h1
    area2 = w2 * h2
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


class ValidationPlayerDataset(Dataset):
    """検証用: 1人の人物に対して複数のクロップを生成

    FrameDatasetと同様のアプローチで、オンザフライで多様なクロップを生成する。
    各クロップはオリジナルのbboxとのIoU >= min_iouを満たす。
    """

    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: Path,
        transform: A.Compose,
        num_crops: int = 5,
        min_iou: float = 0.5,
        area_scale_range: tuple = (0.75, 1.25),
        cache_images: bool = False,
    ):
        """
        Args:
            df: データフレーム（x, y, w, h, label_idを含む）
            image_dir: 画像ディレクトリ
            transform: augmentation
            num_crops: 1人あたりのクロップ数
            min_iou: クロップの最小IoU
            area_scale_range: 面積スケール範囲 (min_scale, max_scale)
            cache_images: 画像をキャッシュするか
        """
        self.original_indices = df.index.tolist()
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.num_crops = num_crops
        self.min_iou = min_iou
        self.area_scale_range = area_scale_range
        self.cache_images = cache_images
        self.image_cache = {}

    def __len__(self) -> int:
        return len(self.df)

    def _load_image(self, img_path: Path) -> np.ndarray:
        """キャッシュ付き画像読み込み"""
        if self.cache_images and str(img_path) in self.image_cache:
            return self.image_cache[str(img_path)]

        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"画像を読み込めませんでした: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.cache_images:
            self.image_cache[str(img_path)] = img

        return img

    def _generate_valid_crop(
        self, bbox: tuple, img_shape: tuple, max_attempts: int = 100
    ) -> tuple:
        """IoU >= min_iou かつ面積制約を満たすクロップを生成

        Args:
            bbox: (x, y, w, h) オリジナルのbbox
            img_shape: (height, width) 画像のサイズ
            max_attempts: 最大試行回数

        Returns:
            (x, y, w, h) 生成したクロップのbbox
        """
        x, y, w, h = bbox
        img_h, img_w = img_shape
        orig_area = w * h
        min_scale, max_scale = self.area_scale_range

        for _ in range(max_attempts):
            # ランダムに面積スケールを決定
            area_scale = np.random.uniform(min_scale, max_scale)
            target_area = orig_area * area_scale

            # ランダムにアスペクト比を決定（オリジナルの0.8~1.2倍）
            orig_aspect = w / h if h > 0 else 1.0
            aspect_scale = np.random.uniform(0.8, 1.2)
            new_aspect = orig_aspect * aspect_scale

            # 新しいクロップサイズを計算
            new_h = int(np.sqrt(target_area / new_aspect))
            new_w = int(new_h * new_aspect)

            # 画像サイズを超えないよう調整
            new_w = min(new_w, img_w)
            new_h = min(new_h, img_h)

            # クロップ位置をランダムに決定（オリジナルbboxとの重なりを考慮）
            # オリジナルbboxの中心を基準に、ある程度のずれを許容
            cx, cy = x + w // 2, y + h // 2
            max_shift_x = int(w * 0.5)
            max_shift_y = int(h * 0.5)

            shift_x = (
                np.random.randint(-max_shift_x, max_shift_x + 1)
                if max_shift_x > 0
                else 0
            )
            shift_y = (
                np.random.randint(-max_shift_y, max_shift_y + 1)
                if max_shift_y > 0
                else 0
            )

            new_cx = cx + shift_x
            new_cy = cy + shift_y

            new_x = new_cx - new_w // 2
            new_y = new_cy - new_h // 2

            # 画像境界内に収める
            new_x = max(0, min(new_x, img_w - new_w))
            new_y = max(0, min(new_y, img_h - new_h))

            # IoUを計算
            iou = compute_iou(bbox, (new_x, new_y, new_w, new_h))

            if iou >= self.min_iou:
                return (new_x, new_y, new_w, new_h)

        # max_attempts回試行してもIoU条件を満たさなかった場合、
        # パディング付きのオリジナルbboxを返す
        pad_w = int(w * 0.1)
        pad_h = int(h * 0.1)
        fallback_x = max(0, x - pad_w)
        fallback_y = max(0, y - pad_h)
        fallback_w = min(img_w - fallback_x, w + 2 * pad_w)
        fallback_h = min(img_h - fallback_y, h + 2 * pad_h)

        return (fallback_x, fallback_y, fallback_w, fallback_h)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]

        # 全体画像を読み込み
        img_path = get_image_path(row, self.image_dir)
        img = self._load_image(img_path)
        img_h, img_w = img.shape[:2]

        # オリジナルのbbox
        x, y, w, h = int(row["x"]), int(row["y"]), int(row["w"]), int(row["h"])
        bbox = (x, y, w, h)

        # 複数のクロップを生成
        crops = []
        for _ in range(self.num_crops):
            # IoU条件を満たすクロップを生成
            crop_bbox = self._generate_valid_crop(bbox, (img_h, img_w))
            cx, cy, cw, ch = crop_bbox

            crop = img[cy : cy + ch, cx : cx + cw]

            # 変換を適用
            if self.transform:
                transformed = self.transform(image=crop)
                crop = transformed["image"]

            crops.append(crop)

        # [num_crops, C, H, W] にスタック
        images = torch.stack(crops, dim=0)

        result = {
            "images": images,
            "angle": row["angle"],
        }

        result["label"] = torch.tensor(row["label_id"], dtype=torch.long)

        return result


def validation_collate_fn(batch: list) -> dict:
    """ValidationPlayerDataset用のカスタムcollate関数

    Args:
        batch: DataLoaderからのバッチ（各要素は{"images": [num_crops, C, H, W], ...}）

    Returns:
        {"images": [B, num_crops, C, H, W], "labels": [B], "angles": [B]}
    """
    images = torch.stack([item["images"] for item in batch], dim=0)
    labels = torch.stack([item["label"] for item in batch], dim=0)
    angles = [item["angle"] for item in batch]

    return {
        "images": images,
        "labels": labels,
        "angles": angles,
    }


def create_val_dataloader(
    df: pd.DataFrame,
    image_dir: Path,
    img_size: int,
    batch_size: int,
    num_workers: int,
    num_crops: int = 5,
    min_iou: float = 0.5,
    area_scale_range: tuple = (0.75, 1.25),
) -> torch.utils.data.DataLoader:
    """マルチクロップ検証用データローダーを作成

    Args:
        df: データフレーム
        image_dir: 画像ディレクトリ
        img_size: 画像サイズ
        batch_size: バッチサイズ
        num_workers: ワーカー数
        num_crops: 1人あたりのクロップ数
        min_iou: クロップの最小IoU
        area_scale_range: 面積スケール範囲

    Returns:
        DataLoader
    """
    transform = get_val_transform(img_size)

    dataset = ValidationPlayerDataset(
        df=df,
        image_dir=image_dir,
        transform=transform,
        num_crops=num_crops,
        min_iou=min_iou,
        area_scale_range=area_scale_range,
    )

    generator = torch.Generator()
    generator.manual_seed(42)

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
        worker_init_fn=worker_init_fn if num_workers > 0 else None,
        generator=generator,
        collate_fn=validation_collate_fn,
    )


def create_dataloader(
    df: pd.DataFrame,
    image_dir: Path,
    img_size: int,
    batch_size: int,
    num_workers: int,
    is_train: bool = True,
    is_test: bool = False,
    is_predict: bool = False,
    crop_dir: Path = None,
) -> torch.utils.data.DataLoader:
    """データローダーを作成"""
    transform = (
        get_train_transform(img_size) if is_train else get_val_transform(img_size)
    )

    if not is_predict:
        dataset = PlayerDataset(
            df=df,
            image_dir=image_dir,
            transform=transform,
            is_test=is_test,
            crop_dir=crop_dir,
        )
    else:
        dataset = PlayerDatasetPredict(
            df=df,
            image_dir=image_dir,
            transform=transform,
        )

    # 再現性のためのgeneratorを作成
    generator = torch.Generator()
    generator.manual_seed(42)

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=is_train,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
        worker_init_fn=worker_init_fn if num_workers > 0 else None,
        generator=generator,
    )
