"""IoU層別検証用クロップの事前生成

各bboxに対して6つのIoUレベル（1.0, 0.9, 0.8, 0.7, 0.6, 0.5）のクロップを生成。
"""

import json
import random
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def compute_iou(box1: tuple, box2: tuple) -> float:
    """2つのボックス間のIoUを計算"""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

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


def generate_crop_with_target_iou(
    bbox: tuple,
    img_shape: tuple,
    target_iou_min: float,
    target_iou_max: float,
    rng: np.random.Generator,
    max_attempts: int = 100,
) -> tuple:
    """特定のIoU範囲を狙ってbboxを生成"""
    x, y, w, h = bbox
    img_h, img_w = img_shape

    if target_iou_min >= 1.0:
        return (x, y, w, h, 1.0)

    target_iou = (target_iou_min + target_iou_max) / 2
    bbox_area = w * h

    for attempt in range(max_attempts):
        if attempt < 20:
            scale_base = 1.0 + (1.0 - target_iou) * 0.5
            area_scale = rng.uniform(scale_base * 0.9, scale_base * 1.1)
        else:
            area_scale = rng.uniform(0.8, 1.3)

        target_area = bbox_area * area_scale
        orig_aspect = w / h if h > 0 else 1.0
        aspect_scale = rng.uniform(0.95, 1.05)
        new_aspect = orig_aspect * aspect_scale

        new_h = int(np.sqrt(target_area / new_aspect))
        new_w = int(new_h * new_aspect)
        new_w = max(1, min(new_w, img_w))
        new_h = max(1, min(new_h, img_h))

        shift_factor = (1.0 - target_iou) * 0.8
        cx, cy = x + w // 2, y + h // 2
        max_shift_x = max(1, int(w * shift_factor))
        max_shift_y = max(1, int(h * shift_factor))

        shift_x = rng.integers(-max_shift_x, max_shift_x + 1)
        shift_y = rng.integers(-max_shift_y, max_shift_y + 1)

        new_cx = cx + shift_x
        new_cy = cy + shift_y
        new_x = new_cx - new_w // 2
        new_y = new_cy - new_h // 2

        new_x = max(0, min(new_x, img_w - new_w))
        new_y = max(0, min(new_y, img_h - new_h))

        actual_iou = compute_iou(bbox, (new_x, new_y, new_w, new_h))

        if target_iou_min <= actual_iou <= target_iou_max:
            return (new_x, new_y, new_w, new_h, actual_iou)

    # フォールバック
    relaxed_min = max(0.0, target_iou_min - 0.1)
    relaxed_max = min(1.0, target_iou_max + 0.1)
    if relaxed_min <= actual_iou <= relaxed_max:
        return (new_x, new_y, new_w, new_h, actual_iou)

    return (x, y, w, h, 1.0)


IOU_LEVELS = [
    (1.0, 1.0, "iou_1.0"),
    (0.85, 0.95, "iou_0.9"),
    (0.75, 0.85, "iou_0.8"),
    (0.65, 0.75, "iou_0.7"),
    (0.55, 0.65, "iou_0.6"),
    (0.50, 0.55, "iou_0.5"),
]


def preprocess_iou_crops(
    metadata_dict: dict,
    frame_crop_dir: Path,
    output_dir: Path,
    seed: int = 42,
    jpeg_quality: int = 95,
):
    """IoU層別クロップを事前生成

    Args:
        metadata_dict: フレームメタデータ {frame_key: {...}}
        frame_crop_dir: 元のフレームクロップ画像ディレクトリ
        output_dir: 出力ディレクトリ
        seed: ランダムシード（再現性用）
        jpeg_quality: JPEG品質

    出力構造:
        output_dir/
        ├── crops/
        │   ├── {entry_idx}_0.jpg  (IoU 1.0)
        │   ├── {entry_idx}_1.jpg  (IoU 0.9)
        │   ├── ...
        │   └── {entry_idx}_5.jpg  (IoU 0.5)
        └── metadata.json
    """
    output_dir = Path(output_dir)
    crops_dir = output_dir / "val_crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    # 再現性のためのRNG
    rng = np.random.default_rng(seed)
    random.seed(seed)

    # エントリを展開
    entries = []
    for frame_key, meta in metadata_dict.items():
        for bbox_idx, bbox_info in enumerate(meta["bboxes"]):
            entries.append(
                {
                    "entry_idx": len(entries),
                    "frame_key": frame_key,
                    "bbox_idx": bbox_idx,
                    "x": bbox_info["x"],
                    "y": bbox_info["y"],
                    "w": bbox_info["w"],
                    "h": bbox_info["h"],
                    "label_id": bbox_info["label_id"],
                    "img_w": meta["crop_size"]["w"],
                    "img_h": meta["crop_size"]["h"],
                }
            )

    output_metadata = []

    for entry in tqdm(entries, desc="IoUクロップ生成"):
        entry_idx = entry["entry_idx"]
        frame_key = entry["frame_key"]
        bbox = (entry["x"], entry["y"], entry["w"], entry["h"])
        img_shape = (entry["img_h"], entry["img_w"])

        # フレーム画像を読み込み
        img_path = frame_crop_dir / f"{frame_key}.jpg"
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Warning: Image not found: {img_path}")
            continue

        crop_paths = []
        actual_ious = []

        for iou_idx, (iou_min, iou_max, iou_name) in enumerate(IOU_LEVELS):
            # クロップ座標を計算
            crop_x, crop_y, crop_w, crop_h, actual_iou = generate_crop_with_target_iou(
                bbox, img_shape, iou_min, iou_max, rng
            )

            # クロップを切り出し
            crop = img[crop_y : crop_y + crop_h, crop_x : crop_x + crop_w]

            # 保存
            crop_filename = f"{entry_idx}_{iou_idx}.jpg"
            crop_path = crops_dir / crop_filename
            cv2.imwrite(str(crop_path), crop, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])

            crop_paths.append(crop_filename)
            actual_ious.append(actual_iou)

        output_metadata.append(
            {
                "entry_idx": entry_idx,
                "frame_key": frame_key,
                "label_id": entry["label_id"],
                "crop_files": crop_paths,  # ["0_0.jpg", "0_1.jpg", ...]
                "actual_ious": actual_ious,
            }
        )

    # メタデータ保存
    metadata_path = output_dir / "metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(output_metadata, f, ensure_ascii=False, indent=2)

    print(f"Generated {len(output_metadata)} entries with 6 crops each")
    print(f"Saved to: {output_dir}")

    return output_metadata


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--frame_metadata", type=str, required=True)
    parser.add_argument("--frame_crop_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(args.frame_metadata, "r") as f:
        metadata_dict = json.load(f)

    preprocess_iou_crops(
        metadata_dict=metadata_dict,
        frame_crop_dir=Path(args.frame_crop_dir),
        output_dir=Path(args.output_dir),
        seed=args.seed,
    )
