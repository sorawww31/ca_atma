"""IoU計算ロジック

クロップ領域とbboxのIoU計算、ソフト/ハードラベル生成。
"""

import numpy as np


def calculate_iou(
    bbox: dict,
    crop_x: int,
    crop_y: int,
    crop_w: int,
    crop_h: int,
) -> float:
    """単一bboxとクロップ領域のIoUを計算

    Args:
        bbox: bboxの座標 {x, y, w, h, label_id}
        crop_x: クロップ領域の左上x座標
        crop_y: クロップ領域の左上y座標
        crop_w: クロップ領域の幅
        crop_h: クロップ領域の高さ

    Returns:
        IoU値
    """
    bbox_area = bbox["w"] * bbox["h"]
    if bbox_area <= 0:
        return 0.0

    crop_area = crop_w * crop_h

    # 交差領域
    x1 = max(bbox["x"], crop_x)
    y1 = max(bbox["y"], crop_y)
    x2 = min(bbox["x"] + bbox["w"], crop_x + crop_w)
    y2 = min(bbox["y"] + bbox["h"], crop_y + crop_h)

    if x2 <= x1 or y2 <= y1:
        return 0.0

    intersection = (x2 - x1) * (y2 - y1)
    union = bbox_area + crop_area - intersection
    return intersection / union if union > 0 else 0.0


def calculate_soft_labels(
    bboxes: list[dict],
    crop_x: int,
    crop_y: int,
    crop_w: int,
    crop_h: int,
    num_classes: int,
    min_visibility: float = 0.0,
) -> tuple[np.ndarray, float]:
    """クロップ領域内のIoUに基づいてソフトラベルを計算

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

    for bbox in bboxes:
        label_id = bbox["label_id"]
        if label_id < 0 or label_id >= num_classes:
            continue

        iou = calculate_iou(bbox, crop_x, crop_y, crop_w, crop_h)
        max_iou = max(max_iou, iou)

        if iou >= min_visibility:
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
        (ハードラベル, 最大IoU)
        有効なbboxがない場合は (-1, 0.0)
    """
    max_iou = 0.0
    best_label = -1

    for bbox in bboxes:
        label_id = bbox["label_id"]
        if label_id < 0 or label_id >= num_classes:
            continue

        iou = calculate_iou(bbox, crop_x, crop_y, crop_w, crop_h)

        if iou >= min_visibility and iou > max_iou:
            max_iou = iou
            best_label = label_id

    return best_label, max_iou
