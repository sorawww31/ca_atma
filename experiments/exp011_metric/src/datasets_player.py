"""選手再識別用データセット"""

import json
from pathlib import Path

import pandas as pd
import torch
from src.transforms import get_train_transform, get_val_transform
from src.utils import (
    get_image_path,
    get_image_path_from_rel,
    load_image,
    worker_init_fn,
)
from torch.utils.data import ConcatDataset, DataLoader, Dataset


class PlayerDataset(Dataset):
    """選手バウンディングボックス分類用データセット"""

    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: Path,
        transform,
        is_test: bool = False,
        cache_images: bool = False,
        crop_dir: Path = None,
    ):
        self.original_indices = df.index.tolist()
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.is_test = is_test
        self.cache_images = cache_images
        self.image_cache = {} if cache_images else None
        self.crop_dir = Path(crop_dir) if crop_dir else None
        self.use_crops = crop_dir is not None

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]

        if self.use_crops:
            original_idx = self.original_indices[idx]
            crop_path = self.crop_dir / f"{original_idx}.jpg"
            crop = load_image(crop_path, self.image_cache)
        else:
            img_path = get_image_path(row, self.image_dir)
            img = load_image(img_path, self.image_cache)

            x, y, w, h = int(row["x"]), int(row["y"]), int(row["w"]), int(row["h"])
            img_h, img_w = img.shape[:2]
            pad_w, pad_h = int(w * 0.1), int(h * 0.1)

            x1 = max(0, x - pad_w)
            y1 = max(0, y - pad_h)
            x2 = min(img_w, x + w + pad_w)
            y2 = min(img_h, y + h + pad_h)
            crop = img[y1:y2, x1:x2]

        transformed = self.transform(image=crop)
        image = transformed["image"]

        result = {"image": image, "angle": row["angle"]}
        if not self.is_test:
            result["label"] = torch.tensor(row["label_id"], dtype=torch.long)

        return result


class PlayerDatasetPredict(Dataset):
    """推論用データセット"""

    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: Path,
        transform,
        cache_images: bool = False,
    ):
        self.original_indices = df.index.tolist()
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.cache_images = cache_images
        self.image_cache = {} if cache_images else None

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        img_path = get_image_path_from_rel(row, self.image_dir)
        img = load_image(img_path, self.image_cache)

        transformed = self.transform(image=img)
        return {"image": transformed["image"], "angle": row["angle"]}


def iou_stratified_collate_fn(batch: list) -> dict:
    """IoUStratifiedValidationDataset用のカスタムcollate関数"""
    images = torch.stack([item["images"] for item in batch], dim=0)
    labels = torch.stack([item["label"] for item in batch], dim=0)
    ious = [item["ious"] for item in batch]
    return {"images": images, "labels": labels, "ious": ious}


class PreprocessedIoUDataset(Dataset):
    """事前生成されたIoU層別クロップを読み込むデータセット"""

    def __init__(
        self,
        df: pd.DataFrame,
        preprocessed_dir: Path,
        transform,
        cache_images: bool = False,
    ):
        self.preprocessed_dir = Path(preprocessed_dir)
        metadata_path = self.preprocessed_dir / "metadata.json"
        self.crops_dir = self.preprocessed_dir / "val_crops"
        self.transform = transform
        self.cache_images = cache_images
        self.image_cache = {} if cache_images else None

        with open(metadata_path, "r", encoding="utf-8") as f:
            all_entries = json.load(f)

        def make_frame_key(row):
            return f"{row['quarter']}__{row['angle']}__{row['session']:02d}__{row['frame']:02d}"

        valid_keys = set()
        for _, row in df.iterrows():
            frame_key = make_frame_key(row)
            valid_keys.add((frame_key, int(row["label_id"])))

        self.entries = [
            entry
            for entry in all_entries
            if (entry["frame_key"], entry["label_id"]) in valid_keys
        ]

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> dict:
        entry = self.entries[idx]
        crop_files = entry["crop_files"]
        label_id = entry["label_id"]
        actual_ious = entry["actual_ious"]

        crops = []
        for crop_file in crop_files:
            crop_path = self.crops_dir / crop_file
            img = load_image(crop_path, self.image_cache)
            if self.transform:
                transformed = self.transform(image=img)
                img = transformed["image"]
            crops.append(img)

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
    """事前生成IoUクロップ用データローダーを作成"""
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
        persistent_workers=num_workers > 0,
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

    generator = torch.Generator()
    generator.manual_seed(seed)

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=is_train,
        persistent_workers=False,
        prefetch_factor=2 if num_workers > 0 else None,
        worker_init_fn=worker_init_fn if num_workers > 0 else None,
        generator=generator,
    )


class PseudoLabelDataset(Dataset):
    """擬似ラベル付きテストデータ用データセット

    テスト画像から選手をクロップし、擬似ラベルを付与して返す。
    """

    def __init__(
        self,
        pseudo_df: pd.DataFrame,  # label_id付き（擬似ラベル）
        image_dir: Path,  # テスト画像ディレクトリ
        transform,
    ):
        self.df = pseudo_df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]

        # テスト画像パス（image_pathカラムを使用）
        img_path = get_image_path_from_rel(row, self.image_dir)
        img = load_image(img_path, None)

        if self.transform:
            transformed = self.transform(image=img)
            img = transformed["image"]

        result = {
            "image": img,
            "label": torch.tensor(row["label_id"], dtype=torch.long),
        }

        # frame_keyが存在する場合は追加（ConcatDatasetとの互換性のため）
        if "frame_key" in row:
            result["frame_key"] = row["frame_key"]
        else:
            # frame_keyが存在しない場合は-1を返す
            result["frame_key"] = -1

        return result


def create_pseudo_label_dataloader(
    pseudo_df: pd.DataFrame,
    image_dir: Path,
    img_size: int,
    batch_size: int,
    num_workers: int,
    seed: int = 42,
    frame_dataset=None,
) -> torch.utils.data.DataLoader:
    """擬似ラベル付きテストデータ用データローダーを作成"""
    transform = get_train_transform(img_size, seed=seed)

    dataset = PseudoLabelDataset(
        pseudo_df=pseudo_df,
        image_dir=image_dir,
        transform=transform,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    if frame_dataset is not None:
        dataset = ConcatDataset([dataset, frame_dataset])

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=False,
        prefetch_factor=2 if num_workers > 0 else None,
        worker_init_fn=worker_init_fn if num_workers > 0 else None,
        generator=generator,
    )
