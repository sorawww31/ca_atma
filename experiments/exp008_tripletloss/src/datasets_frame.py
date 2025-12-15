"""フレームベースのデータセット

ランダムクロップとソフトラベル計算を行う。
"""

import json
import random
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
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


def get_frame_train_transform(img_size: int) -> A.Compose:
    """学習用augmentationを取得（クロップは別途行うのでResize不要）"""
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5
            ),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
            A.CoarseDropout(
                max_holes=1,  # 穴の数（1個で十分効果的）
                max_height=int(img_size * 0.3),  # 画像の30%くらいの大きさを隠す
                max_width=int(img_size * 0.3),
                min_holes=1,
                min_height=int(img_size * 0.1),
                min_width=int(img_size * 0.1),
                fill_value=0,  # 黒色で埋める
                p=0.5,  # 50%の確率で発動
            ),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]
    )


def calculate_soft_labels(
    bboxes: list[dict],
    crop_x: int,
    crop_y: int,
    crop_w: int,
    crop_h: int,
    num_classes: int,
    min_visibility: float = 0.0,
) -> tuple[np.ndarray, float]:
    """クロップ領域内で見えるbbox面積に基づいてソフトラベルを計算

    Args:
        bboxes: 各bboxの座標とラベル [{x, y, w, h, label_id}, ...]
        crop_x: クロップ領域の左上x座標
        crop_y: クロップ領域の左上y座標
        crop_w: クロップ領域の幅
        crop_h: クロップ領域の高さ
        num_classes: クラス数
        min_visibility: bboxの最小IoU（これ以下は無視）

    Returns:
        (ソフトラベル配列 [num_classes], 最大IoU)
    """
    soft_labels = np.zeros(num_classes, dtype=np.float32)
    max_iou = 0.0
    crop_area = crop_w * crop_h

    for bbox in bboxes:
        label_id = bbox["label_id"]
        if label_id < 0 or label_id >= num_classes:
            continue

        # bboxの元の面積
        bbox_area = bbox["w"] * bbox["h"]
        if bbox_area <= 0:
            continue

        # クロップ領域との交差を計算
        x1 = max(bbox["x"], crop_x)
        y1 = max(bbox["y"], crop_y)
        x2 = min(bbox["x"] + bbox["w"], crop_x + crop_w)
        y2 = min(bbox["y"] + bbox["h"], crop_y + crop_h)

        if x2 > x1 and y2 > y1:
            intersection = (x2 - x1) * (y2 - y1)
            # IoU = intersection / union
            union = bbox_area + crop_area - intersection
            iou = intersection / union if union > 0 else 0.0

            # 最大IoUを更新
            max_iou = max(max_iou, iou)

            if iou >= min_visibility:
                # ソフトラベル = IoU
                soft_labels[label_id] += iou

    return soft_labels, max_iou


def calculate_hard_label(
    bboxes: list[dict],
    crop_x: int,
    crop_y: int,
    crop_w: int,
    crop_h: int,
    num_classes: int,
    min_visibility: float = 0.0,
) -> tuple[int, float]:
    """クロップ領域内で最もIoUが高いbboxのラベルをハードラベルとして返す

    Args:
        bboxes: 各bboxの座標とラベル [{x, y, w, h, label_id}, ...]
        crop_x: クロップ領域の左上x座標
        crop_y: クロップ領域の左上y座標
        crop_w: クロップ領域の幅
        crop_h: クロップ領域の高さ
        num_classes: クラス数
        min_visibility: bboxの最小IoU（これ以下は無視）

    Returns:
        (ハードラベル（最大IoUのbboxのlabel_id）, 最大IoU)
        有効なbboxがない場合は (-1, 0.0) を返す
    """
    max_iou = 0.0
    best_label = -1
    crop_area = crop_w * crop_h

    for bbox in bboxes:
        label_id = bbox["label_id"]
        if label_id < 0 or label_id >= num_classes:
            continue

        # bboxの元の面積
        bbox_area = bbox["w"] * bbox["h"]
        if bbox_area <= 0:
            continue

        # クロップ領域との交差を計算
        x1 = max(bbox["x"], crop_x)
        y1 = max(bbox["y"], crop_y)
        x2 = min(bbox["x"] + bbox["w"], crop_x + crop_w)
        y2 = min(bbox["y"] + bbox["h"], crop_y + crop_h)

        if x2 > x1 and y2 > y1:
            intersection = (x2 - x1) * (y2 - y1)
            # IoU = intersection / union
            union = bbox_area + crop_area - intersection
            iou = intersection / union if union > 0 else 0.0

            # 最大IoUを更新し、最大IoUのbboxを選択
            if iou >= min_visibility and iou > max_iou:
                max_iou = iou
                best_label = label_id

    return best_label, max_iou


class FrameDataset(Dataset):
    """フレームベースのランダムクロップ + ソフト/ハードラベルデータセット"""

    def __init__(
        self,
        metadata_dict: dict,
        crop_dir: Path,
        img_size: int,
        num_classes: int,
        transform: A.Compose = None,
        min_visibility: float = 0.1,
        min_main_visibility: float = 0.5,
        max_retry: int = 10,
        use_hard_label: bool = False,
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

    def __len__(self) -> int:
        return len(self.metadata_list)

    def _get_random_crop(self, img: np.ndarray, metadata: dict):
        """ランダムクロップを行い、ラベルを計算（有効なクロップが見つかるまで再試行）

        有効なクロップの条件:
        1. 少なくとも1人は写っている
        2. 少なくとも1つのbboxがmin_main_visibility以上の可視率を持つ

        Returns:
            use_hard_label=False: (crop, soft_labels)
            use_hard_label=True: (crop, hard_label)
        """
        h, w = img.shape[:2]

        # クロップ面積の制約: 7000 <= crop_w * crop_h <= 25000
        min_area = 7000
        max_area = 25000

        for _ in range(self.max_retry):
            # ランダムにクロップ面積を決定
            target_area = np.random.randint(min_area, max_area + 1)

            # ランダムにアスペクト比を決定（0.5 ~ 2.0の範囲）
            aspect_ratio = np.random.uniform(0.5, 2.0)

            # crop_w と crop_h を計算
            crop_w = int(np.sqrt(target_area * aspect_ratio))
            crop_h = int(target_area / crop_w)

            # 画像サイズを超えないよう調整
            crop_w = min(crop_w, w)
            crop_h = min(crop_h, h)

            # クロップ位置を決定
            max_x = max(0, w - crop_w)
            max_y = max(0, h - crop_h)
            crop_x = np.random.randint(0, max_x + 1) if max_x > 0 else 0
            crop_y = np.random.randint(0, max_y + 1) if max_y > 0 else 0

            if self.use_hard_label:
                # ハードラベル計算（最大面積のbbox）
                hard_label, max_visibility = calculate_hard_label(
                    metadata["bboxes"],
                    crop_x,
                    crop_y,
                    crop_w,
                    crop_h,
                    self.num_classes,
                    self.min_visibility,
                )
                # 有効なクロップか確認
                if hard_label >= 0 and max_visibility >= self.min_main_visibility:
                    crop = img[crop_y : crop_y + crop_h, crop_x : crop_x + crop_w]
                    return crop, hard_label
            else:
                # ソフトラベル計算
                soft_labels, max_visibility = calculate_soft_labels(
                    metadata["bboxes"],
                    crop_x,
                    crop_y,
                    crop_w,
                    crop_h,
                    self.num_classes,
                    self.min_visibility,
                )
                # 有効なクロップか確認
                if soft_labels.sum() > 0 and max_visibility >= self.min_main_visibility:
                    crop = img[crop_y : crop_y + crop_h, crop_x : crop_x + crop_w]
                    return crop, soft_labels

        # max_retry回試行しても有効なクロップが見つからなかった場合、
        # 条件を緩和（min_visibility=0, min_main_visibility条件を無視）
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
            # フォールバック: ラベルが見つからなければ0を返す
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
        metadata = self.metadata_list[idx]
        frame_key = metadata["frame_key"]

        # クロップ画像を読み込み
        img_path = self.crop_dir / f"{frame_key}.jpg"
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # ランダムクロップ（有効なクロップが見つかるまで再試行）
        crop, label = self._get_random_crop(img, metadata)

        # Augmentation適用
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
) -> torch.utils.data.DataLoader:
    """フレームデータローダーを作成

    Args:
        use_hard_label: Trueの場合、最大面積のbboxのラベルをハードラベルで返す（ArcFace用）
    """
    transform = get_frame_train_transform(img_size) if is_train else None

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
