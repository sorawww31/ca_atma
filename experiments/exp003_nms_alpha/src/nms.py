import numpy as np


def xywh_to_xyxy(boxes):
    """
    boxes: (N, 4) ndarray [x, y, w, h]
    return: (N, 4) ndarray [x1, y1, x2, y2]
    """
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 0] + boxes[:, 2]
    y2 = boxes[:, 1] + boxes[:, 3]
    return np.stack([x1, y1, x2, y2], axis=1)


def iou_xyxy(box, boxes):
    """
    box: (4,) [x1, y1, x2, y2]
    boxes: (N,4)
    """
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    inter_w = np.clip(x2 - x1, 0, None)
    inter_h = np.clip(y2 - y1, 0, None)
    inter = inter_w * inter_h

    area_box = (box[2] - box[0]) * (box[3] - box[1])
    area_boxes = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = area_box + area_boxes - inter + 1e-12

    return inter / union


def nms_xywh(bboxes, scores, iou_thr=0.5):
    """
    bboxes: (N,4) ndarray [x, y, w, h]
    scores: (N,) ndarray
    iou_thr: float, IoU閾値
    return: 残すインデックス ndarray
    """
    if len(bboxes) == 0:
        return np.array([], dtype=int)

    boxes_xyxy = xywh_to_xyxy(bboxes)
    order = scores.argsort()[::-1]
    keep = []

    while len(order) > 0:
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break

        ious = iou_xyxy(boxes_xyxy[i], boxes_xyxy[order[1:]])
        remain = np.where(ious <= iou_thr)[0] + 1
        order = order[remain]

    return np.array(sorted(keep))


def apply_nms_per_frame(df, iou_thr=0.8):
    """
    フレームごとにNMSを適用して重複BBoxを削除する関数
    df: pandas.DataFrame
        必須カラム: ['frame', 'x', 'y', 'w', 'h']
    iou_thr: float
        IoU閾値（例: 0.45）
    return: NMS後のDataFrame
    """
    if iou_thr >= 1:
        return df
    keep_indices = []

    # frame ごとにNMSを適用
    for frame_id, frame_df in df.groupby("frame"):
        bboxes = frame_df[["x", "y", "w", "h"]].to_numpy()
        scores = (frame_df["w"] * frame_df["h"]).to_numpy()

        # NMSを実行
        keep = nms_xywh(bboxes, scores, iou_thr=iou_thr)

        # NMSで残ったindexを記録
        keep_indices.extend(frame_df.index[keep])

    # 除外されたフレームを取得
    removed_indices = df.index.difference(keep_indices)
    removed_df = df.loc[removed_indices]

    # 除外されたフレームのDataFrameを10行だけ出力
    if len(removed_df) > 0:
        print("\n=== 除外されたフレーム (最初の10行) ===")
        print(removed_df.head(10))
        print(f"合計除外数: {len(removed_df)}行\n")

    # NMS後のBBoxだけを残す
    return df.loc[keep_indices].reset_index(drop=True)
