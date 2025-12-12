"""学習高速化のための画像事前クロップ処理"""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm


def get_image_path(row: pd.Series, image_dir: Path) -> Path:
    """行データから画像パスを生成"""
    fname = f"{row['quarter']}__{row['angle']}__{row['session']:02d}__{row['frame']:02d}.jpg"
    return image_dir / fname


def process_single_crop(args: tuple) -> tuple[int, bool]:
    """単一クロップを処理。(idx, success)を返す"""
    idx, row, image_dir, output_dir, padding_ratio = args

    try:
        img_path = get_image_path(row, image_dir)
        img = cv2.imread(str(img_path))

        if img is None:
            return idx, False

        # パディング付きでbboxを取得
        x, y, w, h = int(row["x"]), int(row["y"]), int(row["w"]), int(row["h"])
        img_h, img_w = img.shape[:2]

        pad_w = int(w * padding_ratio)
        pad_h = int(h * padding_ratio)

        x1 = max(0, x - pad_w)
        y1 = max(0, y - pad_h)
        x2 = min(img_w, x + w + pad_w)
        y2 = min(img_h, y + h + pad_h)

        crop = img[y1:y2, x1:x2]

        # クロップを保存
        output_path = output_dir / f"{idx}.jpg"
        cv2.imwrite(str(output_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])

        return idx, True
    except Exception as e:
        print(f"idx {idx} の処理中にエラー: {e}")
        return idx, False


def preprocess_crops(
    csv_path: Path,
    image_dir: Path,
    output_dir: Path,
    padding_ratio: float = 0.1,
    num_workers: int = None,
):
    """全バウンディングボックスを事前クロップして保存"""
    if num_workers is None:
        num_workers = multiprocessing.cpu_count()

    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    print(f"{len(df)} サンプルを {num_workers} ワーカーで処理中...")

    # 並列処理用の引数を準備
    args_list = [
        (idx, row, image_dir, output_dir, padding_ratio) for idx, row in df.iterrows()
    ]

    # 並列処理
    success_count = 0
    failed_indices = []

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(process_single_crop, args): args[0] for args in args_list
        }

        for future in tqdm(
            as_completed(futures), total=len(futures), desc="クロップ中"
        ):
            idx, success = future.result()
            if success:
                success_count += 1
            else:
                failed_indices.append(idx)

    print(f"完了: {success_count}/{len(df)} クロップを保存")
    if failed_indices:
        print(f"失敗したインデックス: {failed_indices[:10]}...")
