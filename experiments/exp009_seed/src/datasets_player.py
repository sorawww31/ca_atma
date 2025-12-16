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


def get_train_transform(img_size: int, seed: int = 42) -> A.Compose:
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
        ],
        seed=seed,
    )


def get_val_transform(img_size: int, seed: int = 42) -> A.Compose:
    """検証/テスト用変換を取得"""
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ],
        seed=seed,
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


def iou_stratified_collate_fn(batch: list) -> dict:
    """IoUStratifiedValidationDataset用のカスタムcollate関数

    Args:
        batch: DataLoaderからのバッチ（各要素は{"images": [6, C, H, W], ...}）

    Returns:
        {"images": [B, 6, C, H, W], "labels": [B], "ious": [B, 6]}
    """
    images = torch.stack([item["images"] for item in batch], dim=0)
    labels = torch.stack([item["label"] for item in batch], dim=0)
    ious = [item["ious"] for item in batch]

    return {
        "images": images,
        "labels": labels,
        "ious": ious,
    }


class PreprocessedIoUDataset(Dataset):
    """事前生成されたIoU層別クロップを読み込むデータセット

    preprocess_iou_crops.pyで生成したクロップを読み込む。
    PlayerDatasetのようにdfを受け取り、該当するエントリのみを使用する。
    """

    def __init__(
        self,
        df: pd.DataFrame,
        preprocessed_dir: Path,
        transform: A.Compose,
        cache_images: bool = False,
    ):
        """
        Args:
            df: 検証データのDataFrame（frame_keyカラムが必要）
            preprocessed_dir: preprocess_iou_crops.pyの出力ディレクトリ
            transform: 画像変換
            cache_images: 画像をキャッシュするか（メモリ使用量増加に注意）
        """
        import json

        self.preprocessed_dir = Path(preprocessed_dir)
        self.crops_dir = self.preprocessed_dir / "val_crops"
        self.transform = transform
        self.cache_images = cache_images
        self.image_cache = {}

        # メタデータ読み込み
        metadata_path = self.preprocessed_dir / "metadata.json"
        with open(metadata_path, "r", encoding="utf-8") as f:
            all_entries = json.load(f)

        # dfからframe_keyを生成してフィルタリング
        # frame_key = "{quarter}__{angle}__{session:02d}__{frame:02d}"
        def make_frame_key(row):
            return f"{row['quarter']}__{row['angle']}__{row['session']:02d}__{row['frame']:02d}"

        # (frame_key, label_id) のセットを作成
        valid_keys = set()
        for _, row in df.iterrows():
            frame_key = make_frame_key(row)
            # frame_key + label_id でユニークに識別
            valid_keys.add((frame_key, int(row["label_id"])))

        # フィルタリング
        self.entries = []
        for entry in all_entries:
            key = (entry["frame_key"], entry["label_id"])
            if key in valid_keys:
                self.entries.append(entry)

    def __len__(self) -> int:
        return len(self.entries)

    def _load_image(self, img_path: Path) -> np.ndarray:
        """キャッシュ付き画像読み込み"""
        if self.cache_images and str(img_path) in self.image_cache:
            return self.image_cache[str(img_path)]

        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Crop not found: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.cache_images:
            self.image_cache[str(img_path)] = img

        return img

    def __getitem__(self, idx: int) -> dict:
        entry = self.entries[idx]
        crop_files = entry["crop_files"]  # ["0_0.jpg", "0_1.jpg", ...]
        label_id = entry["label_id"]
        actual_ious = entry["actual_ious"]

        # 6つのクロップを読み込み
        crops = []
        for crop_file in crop_files:
            crop_path = self.crops_dir / crop_file
            img = self._load_image(crop_path)

            # 変換を適用
            if self.transform:
                transformed = self.transform(image=img)
                img = transformed["image"]

            crops.append(img)

        # [6, C, H, W] にスタック
        images = torch.stack(crops, dim=0)

        return {
            "images": images,
            "label": torch.tensor(label_id, dtype=torch.long),
            "ious": actual_ious,
        }


def create_preprocessed_iou_val_dataloader(
    df: pd.DataFrame,
    preprocessed_dir: Path,
    img_size: int,
    batch_size: int,
    num_workers: int,
    seed: int = 42,
) -> torch.utils.data.DataLoader:
    """事前生成IoUクロップ用データローダーを作成

    Args:
        df: 検証データのDataFrame
        preprocessed_dir: preprocess_iou_crops.pyの出力ディレクトリ
        img_size: 画像サイズ
        batch_size: バッチサイズ
        num_workers: ワーカー数
        seed: ランダムシード

    Returns:
        DataLoader
    """
    transform = get_val_transform(img_size, seed=seed)

    dataset = PreprocessedIoUDataset(
        df=df,
        preprocessed_dir=preprocessed_dir,
        transform=transform,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=num_workers > 0,  # 事前生成なのでpersistent可
        prefetch_factor=2 if num_workers > 0 else None,
        worker_init_fn=worker_init_fn if num_workers > 0 else None,
        generator=generator,
        collate_fn=iou_stratified_collate_fn,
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
    seed: int = 42,
) -> torch.utils.data.DataLoader:
    """データローダーを作成"""
    transform = (
        get_train_transform(img_size, seed=seed)
        if is_train
        else get_val_transform(img_size, seed=seed)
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
    generator.manual_seed(seed)

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=is_train,
        persistent_workers=False,  # 再現性のためFalse
        prefetch_factor=2 if num_workers > 0 else None,
        worker_init_fn=worker_init_fn if num_workers > 0 else None,
        generator=generator,
    )
