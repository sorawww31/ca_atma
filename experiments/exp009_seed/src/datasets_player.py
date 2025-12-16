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


class IoUStratifiedValidationDataset(Dataset):
    """検証用: 1人の人物に対して6つのIoUレベルのクロップを生成

    各クロップはオリジナルのbboxとの異なるIoUを持つ:
    - IoU = 1.0 (オリジナル)
    - IoU ≈ 0.9 (0.85 ~ 0.95)
    - IoU ≈ 0.8 (0.75 ~ 0.85)
    - IoU ≈ 0.7 (0.65 ~ 0.75)
    - IoU ≈ 0.6 (0.55 ~ 0.65)
    - IoU ≈ 0.5 (0.50 ~ 0.55)
    """

    IOU_LEVELS = [
        (1.0, 1.0, "iou_1.0"),  # 完全一致
        (0.85, 0.95, "iou_0.9"),
        (0.75, 0.85, "iou_0.8"),
        (0.65, 0.75, "iou_0.7"),
        (0.55, 0.65, "iou_0.6"),
        (0.50, 0.55, "iou_0.5"),
    ]

    def __init__(
        self,
        metadata_dict: dict,
        crop_dir: Path,
        transform: A.Compose,
        cache_images: bool = False,
        seed: int = 42,
    ):
        """
        Args:
            metadata_dict: {frame_key: metadata} の辞書（FrameDatasetと同じ形式）
            crop_dir: クロップ画像が保存されているディレクトリ
            transform: 画像変換
            cache_images: 画像をキャッシュするか
            seed: ランダムシード
        """
        # metadataから個別のbboxエントリを展開
        self.entries = []
        for frame_key, meta in metadata_dict.items():
            for bbox_info in meta["bboxes"]:
                self.entries.append(
                    {
                        "frame_key": frame_key,
                        "x": bbox_info["x"],
                        "y": bbox_info["y"],
                        "w": bbox_info["w"],
                        "h": bbox_info["h"],
                        "label_id": bbox_info["label_id"],
                        "img_w": meta["crop_size"]["w"],
                        "img_h": meta["crop_size"]["h"],
                    }
                )

        self.crop_dir = Path(crop_dir)
        self.transform = transform
        self.cache_images = cache_images
        self.image_cache = {}
        self.seed = seed

    def __len__(self) -> int:
        return len(self.entries)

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

    def _generate_crop_with_target_iou(
        self,
        bbox: tuple,
        img_shape: tuple,
        target_iou_min: float,
        target_iou_max: float,
        max_attempts: int = 200,
    ) -> tuple:
        """特定のIoU範囲を狙ってbboxを生成

        Args:
            bbox: (x, y, w, h) オリジナルのbbox
            img_shape: (height, width) 画像のサイズ
            target_iou_min: 目標IoUの最小値
            target_iou_max: 目標IoUの最大値
            max_attempts: 最大試行回数

        Returns:
            (x, y, w, h, actual_iou) 生成したクロップのbboxと実際のIoU
        """
        x, y, w, h = bbox
        img_h, img_w = img_shape

        # IoU = 1.0 の場合はオリジナルをそのまま返す
        if target_iou_min >= 1.0:
            return (x, y, w, h, 1.0)

        for _ in range(max_attempts):
            # 面積スケール: 控えめに 0.85 ~ 1.15
            area_scale = np.random.uniform(0.85, 1.15)
            target_area = w * h * area_scale

            # アスペクト比: 控えめに 0.9 ~ 1.1
            orig_aspect = w / h if h > 0 else 1.0
            aspect_scale = np.random.uniform(0.9, 1.1)
            new_aspect = orig_aspect * aspect_scale

            # 新しいクロップサイズを計算
            new_h = int(np.sqrt(target_area / new_aspect))
            new_w = int(new_h * new_aspect)

            # 画像サイズを超えないよう調整
            new_w = max(1, min(new_w, img_w))
            new_h = max(1, min(new_h, img_h))

            # 位置ずれ: bboxサイズの ±30%
            cx, cy = x + w // 2, y + h // 2
            max_shift_x = int(w * 0.3)
            max_shift_y = int(h * 0.3)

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
            actual_iou = compute_iou(bbox, (new_x, new_y, new_w, new_h))

            if target_iou_min <= actual_iou <= target_iou_max:
                return (new_x, new_y, new_w, new_h, actual_iou)

        # max_attempts回試行しても条件を満たさなかった場合
        # 条件を少し緩和して再試行（±0.05の範囲拡大）
        relaxed_min = max(0.0, target_iou_min - 0.05)
        relaxed_max = min(1.0, target_iou_max + 0.05)

        for _ in range(max_attempts // 2):
            area_scale = np.random.uniform(0.8, 1.2)
            target_area = w * h * area_scale
            orig_aspect = w / h if h > 0 else 1.0
            aspect_scale = np.random.uniform(0.85, 1.15)
            new_aspect = orig_aspect * aspect_scale
            new_h = int(np.sqrt(target_area / new_aspect))
            new_w = int(new_h * new_aspect)
            new_w = max(1, min(new_w, img_w))
            new_h = max(1, min(new_h, img_h))
            cx, cy = x + w // 2, y + h // 2
            max_shift_x = int(w * 0.4)
            max_shift_y = int(h * 0.4)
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
            new_x = max(0, min(new_x, img_w - new_w))
            new_y = max(0, min(new_y, img_h - new_h))
            actual_iou = compute_iou(bbox, (new_x, new_y, new_w, new_h))
            if relaxed_min <= actual_iou <= relaxed_max:
                return (new_x, new_y, new_w, new_h, actual_iou)

        # フォールバック: オリジナルbboxを返す（IoU=1.0）
        return (x, y, w, h, 1.0)

    def __getitem__(self, idx: int) -> dict:
        # 再現性のため、idxベースの固定シードを設定
        np.random.seed(self.seed + idx)
        random.seed(self.seed + idx)

        entry = self.entries[idx]
        frame_key = entry["frame_key"]

        # クロップ画像を読み込み
        img_path = self.crop_dir / f"{frame_key}.jpg"
        img = self._load_image(img_path)
        img_h, img_w = img.shape[:2]

        # オリジナルのbbox
        bbox = (entry["x"], entry["y"], entry["w"], entry["h"])

        # 6つのIoUレベルでクロップを生成
        crops = []
        ious = []
        for target_min, target_max, _ in self.IOU_LEVELS:
            crop_x, crop_y, crop_w, crop_h, actual_iou = (
                self._generate_crop_with_target_iou(
                    bbox, (img_h, img_w), target_min, target_max
                )
            )

            # クロップを取得
            crop = img[crop_y : crop_y + crop_h, crop_x : crop_x + crop_w]

            # 変換を適用
            if self.transform:
                transformed = self.transform(image=crop)
                crop = transformed["image"]

            crops.append(crop)
            ious.append(actual_iou)

        # [6, C, H, W] にスタック
        images = torch.stack(crops, dim=0)

        return {
            "images": images,
            "label": torch.tensor(entry["label_id"], dtype=torch.long),
            "ious": ious,
        }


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


def create_iou_stratified_val_dataloader(
    metadata_dict: dict,
    crop_dir: Path,
    img_size: int,
    batch_size: int,
    num_workers: int,
    seed: int = 42,
) -> torch.utils.data.DataLoader:
    """IoU層別検証用データローダーを作成

    Args:
        metadata_dict: {frame_key: metadata} の辞書
        crop_dir: クロップ画像ディレクトリ
        img_size: 画像サイズ
        batch_size: バッチサイズ
        num_workers: ワーカー数
        seed: ランダムシード

    Returns:
        DataLoader
    """
    transform = get_val_transform(img_size, seed=seed)

    dataset = IoUStratifiedValidationDataset(
        metadata_dict=metadata_dict,
        crop_dir=crop_dir,
        transform=transform,
        seed=seed,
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
        persistent_workers=False,  # 再現性のためFalse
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
