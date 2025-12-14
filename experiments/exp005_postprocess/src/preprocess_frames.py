"""フレームレベルの領域抽出前処理

各フレームから全bboxを含む最小領域をクロップして保存。
"""

import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from src.nms import apply_nms_per_frame
from tqdm import tqdm


def get_image_path(row: pd.Series, image_dir: Path) -> Path:
    """行データから画像パスを生成"""
    fname = f"{row['quarter']}__{row['angle']}__{row['session']:02d}__{row['frame']:02d}.jpg"
    return image_dir / fname


def get_frame_key(row: pd.Series) -> str:
    """フレームを一意に識別するキーを生成"""
    return f"{row['quarter']}__{row['angle']}__{row['session']:02d}__{row['frame']:02d}"


def process_single_frame(args: tuple) -> tuple[str, dict, bool]:
    """単一フレームを処理。(frame_key, metadata, success)を返す"""
    frame_key, frame_df, image_dir, output_dir, min_size, LOGGER = args

    try:
        # フレームの最初の行から画像パスを取得
        first_row = frame_df.iloc[0]
        img_path = get_image_path(first_row, image_dir)
        img = cv2.imread(str(img_path))

        if img is None:
            LOGGER.error(f"Image not found: {img_path}")
            return frame_key, None, False

        img_h, img_w = img.shape[:2]

        # 全bboxを含む最小領域を計算
        x_min = frame_df["x"].min()
        y_min = frame_df["y"].min()
        x_max = (frame_df["x"] + frame_df["w"]).max()
        y_max = (frame_df["y"] + frame_df["h"]).max()

        # 領域のサイズ
        region_w = x_max - x_min
        region_h = y_max - y_min

        # min_sizeより小さい場合はパディング（領域を拡大）
        if region_w < min_size:
            pad_w = (min_size - region_w) // 2
            x_min = max(0, x_min - pad_w)
            x_max = min(img_w, x_min + min_size)
            x_min = max(0, x_max - min_size)  # 右端の場合の調整
            region_w = x_max - x_min

        if region_h < min_size:
            pad_h = (min_size - region_h) // 2
            y_min = max(0, y_min - pad_h)
            y_max = min(img_h, y_min + min_size)
            y_min = max(0, y_max - min_size)  # 下端の場合の調整
            region_h = y_max - y_min

        # 整数に変換
        x_min, y_min = int(x_min), int(y_min)
        x_max, y_max = int(x_max), int(y_max)

        # クロップ
        crop = img[y_min:y_max, x_min:x_max]

        # パディングが必要な場合（画像端で十分な領域がない場合）
        actual_h, actual_w = crop.shape[:2]
        if actual_w < min_size or actual_h < min_size:
            padded = np.zeros((max(actual_h, min_size), max(actual_w, min_size), 3), dtype=np.uint8)
            padded[:actual_h, :actual_w] = crop
            crop = padded

        # クロップを保存
        output_path = output_dir / f"{frame_key}.jpg"
        cv2.imwrite(str(output_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])

        # bboxを相対座標に変換
        bboxes = []
        for _, row in frame_df.iterrows():
            bboxes.append({
                "x": int(row["x"] - x_min),
                "y": int(row["y"] - y_min),
                "w": int(row["w"]),
                "h": int(row["h"]),
                "label_id": int(row["label_id"]),
            })

        # メタデータ
        metadata = {
            "frame_key": frame_key,
            "original_region": {"x": x_min, "y": y_min, "w": int(x_max - x_min), "h": int(y_max - y_min)},
            "crop_size": {"w": crop.shape[1], "h": crop.shape[0]},
            "bboxes": bboxes,
        }

        return frame_key, metadata, True

    except Exception as e:
        LOGGER.error(f"Frame {frame_key} processing error: {e}")
        return frame_key, None, False


def preprocess_frames(
    csv_path: Path,
    image_dir: Path,
    output_dir: Path,
    metadata_path: Path,
    LOGGER,
    min_size: int = 224,
    num_workers: int = None,
    iou_thr: float = 1.0,
):
    """全フレームから領域を抽出して保存"""
    if num_workers is None:
        num_workers = multiprocessing.cpu_count()

    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    original_length = len(df)

    # NMSを適用
    if iou_thr < 1.0:
        df = apply_nms_per_frame(df, iou_thr=iou_thr)
        LOGGER.info(f"After NMS: {len(df)} bboxes (from {original_length})")

    # フレームごとにグループ化
    df["frame_key"] = df.apply(get_frame_key, axis=1)
    grouped = df.groupby("frame_key")
    
    LOGGER.info(f"Processing {len(grouped)} frames with {num_workers} workers...")

    # 並列処理用の引数を準備
    args_list = [
        (frame_key, frame_df.copy(), image_dir, output_dir, min_size, LOGGER)
        for frame_key, frame_df in grouped
    ]

    # 並列処理
    all_metadata = {}
    success_count = 0
    failed_keys = []

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(process_single_frame, args): args[0] for args in args_list
        }

        for future in tqdm(as_completed(futures), total=len(futures), desc="フレーム処理中"):
            frame_key, metadata, success = future.result()
            if success:
                all_metadata[frame_key] = metadata
                success_count += 1
            else:
                failed_keys.append(frame_key)

    # メタデータを保存
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(all_metadata, f, ensure_ascii=False, indent=2)

    LOGGER.info(f"Completed: {success_count}/{len(grouped)} frames saved")
    LOGGER.info(f"Metadata saved to: {metadata_path}")
    
    if failed_keys:
        LOGGER.warning(f"Failed frames: {failed_keys[:10]}...")

    return all_metadata
