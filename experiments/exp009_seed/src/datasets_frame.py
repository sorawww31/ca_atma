"""フレームベースのデータセット

ランダムクロップとソフトラベル計算を行う。
"""

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from src.iou import calculate_hard_label, calculate_soft_labels
from src.transforms import get_train_transform
from src.utils import worker_init_fn
from torch.utils.data import Dataset


class FrameDataset(Dataset):
    """フレームベースのランダムクロップ + ソフト/ハードラベルデータセット"""

    def __init__(
        self,
        metadata_dict: dict,
        crop_dir: Path,
        img_size: int,
        num_classes: int,
        transform=None,
        min_visibility: float = 0.1,
        min_main_visibility: float = 0.5,
        max_retry: int = 10,
        use_hard_label: bool = False,
        seed: int = 42,
    ):
        """
        Args:
            metadata_dict: {frame_key: metadata} の辞書
            crop_dir: クロップ画像が保存されているディレクトリ
            img_size: 出力画像サイズ
            num_classes: クラス数
            transform: augmentation
            min_visibility: bboxの最小可視率（これ以下は無視）
            min_main_visibility: 少なくとも1つのbboxがこの可視率以上である必要
            max_retry: 人が写っていない場合の再クロップ最大試行回数
            use_hard_label: Trueの場合、最大面積のbboxのラベルをハードラベルで返す
            seed: ランダムシード
        """
        self.metadata_list = list(metadata_dict.values())
        self.crop_dir = Path(crop_dir)
        self.img_size = img_size
        self.num_classes = num_classes
        self.transform = transform
        self.min_visibility = min_visibility
        self.min_main_visibility = min_main_visibility
        self.max_retry = max_retry
        self.use_hard_label = use_hard_label
        self.seed = seed

    def __len__(self) -> int:
        return len(self.metadata_list)

    def _get_random_crop(self, img: np.ndarray, metadata: dict):
        """ランダムクロップを行い、ラベルを計算（有効なクロップが見つかるまで再試行）"""
        h, w = img.shape[:2]
        min_area = 7000
        max_area = 25000

        for _ in range(self.max_retry):
            target_area = np.random.randint(min_area, max_area + 1)
            aspect_ratio = np.random.uniform(0.5, 2.0)
            crop_w = min(int(np.sqrt(target_area * aspect_ratio)), w)
            crop_h = min(int(target_area / crop_w), h)

            max_x = max(0, w - crop_w)
            max_y = max(0, h - crop_h)
            crop_x = np.random.randint(0, max_x + 1) if max_x > 0 else 0
            crop_y = np.random.randint(0, max_y + 1) if max_y > 0 else 0

            if self.use_hard_label:
                hard_label, max_visibility = calculate_hard_label(
                    metadata["bboxes"],
                    crop_x,
                    crop_y,
                    crop_w,
                    crop_h,
                    self.num_classes,
                    self.min_visibility,
                )
                if hard_label >= 0 and max_visibility >= self.min_main_visibility:
                    crop = img[crop_y : crop_y + crop_h, crop_x : crop_x + crop_w]
                    return crop, hard_label
            else:
                soft_labels, max_visibility = calculate_soft_labels(
                    metadata["bboxes"],
                    crop_x,
                    crop_y,
                    crop_w,
                    crop_h,
                    self.num_classes,
                    self.min_visibility,
                )
                if soft_labels.sum() > 0 and max_visibility >= self.min_main_visibility:
                    crop = img[crop_y : crop_y + crop_h, crop_x : crop_x + crop_w]
                    return crop, soft_labels

        # フォールバック
        max_x = max(0, w - crop_w)
        max_y = max(0, h - crop_h)
        crop_x = np.random.randint(0, max_x + 1) if max_x > 0 else 0
        crop_y = np.random.randint(0, max_y + 1) if max_y > 0 else 0
        crop = img[crop_y : crop_y + crop_h, crop_x : crop_x + crop_w]

        if self.use_hard_label:
            hard_label, _ = calculate_hard_label(
                metadata["bboxes"],
                crop_x,
                crop_y,
                crop_w,
                crop_h,
                self.num_classes,
                min_visibility=0.0,
            )
            return crop, max(0, hard_label)
        else:
            soft_labels, _ = calculate_soft_labels(
                metadata["bboxes"],
                crop_x,
                crop_y,
                crop_w,
                crop_h,
                self.num_classes,
                min_visibility=0.0,
            )
            return crop, soft_labels

    def __getitem__(self, idx: int) -> dict:
        np.random.seed(self.seed + idx)
        random.seed(self.seed + idx)

        metadata = self.metadata_list[idx]
        frame_key = metadata["frame_key"]

        img_path = self.crop_dir / f"{frame_key}.jpg"
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        crop, label = self._get_random_crop(img, metadata)

        if self.transform:
            transformed = self.transform(image=crop)
            crop = transformed["image"]

        if self.use_hard_label:
            return {
                "image": crop,
                "label": torch.tensor(label, dtype=torch.long),
                "frame_key": frame_key,
            }
        else:
            return {
                "image": crop,
                "label": torch.tensor(label, dtype=torch.float32),
                "frame_key": frame_key,
            }


def load_frame_metadata(metadata_path: Path) -> dict:
    """メタデータJSONを読み込む"""
    with open(metadata_path, "r", encoding="utf-8") as f:
        return json.load(f)


def create_frame_dataloader(
    metadata_dict: dict,
    crop_dir: Path,
    img_size: int,
    num_classes: int,
    batch_size: int,
    num_workers: int,
    is_train: bool = True,
    min_visibility: float = 0.1,
    min_main_visibility: float = 0.5,
    max_retry: int = 10,
    use_hard_label: bool = False,
    seed: int = 42,
) -> torch.utils.data.DataLoader:
    """フレームデータローダーを作成"""
    transform = get_train_transform(img_size, seed=seed) if is_train else None

    dataset = FrameDataset(
        metadata_dict=metadata_dict,
        crop_dir=crop_dir,
        img_size=img_size,
        num_classes=num_classes,
        transform=transform,
        min_visibility=min_visibility,
        min_main_visibility=min_main_visibility,
        max_retry=max_retry,
        use_hard_label=use_hard_label,
        seed=seed,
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
