"""後処理モジュール

クラス別閾値最適化と空間整合性検証による後処理機能を提供。
"""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score


def find_optimal_thresholds_per_class(
    similarities: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    steps: int = 20,
    fixed_thresholds: dict[int, float] = None,
) -> np.ndarray:
    """OOF類似度と正解ラベルからクラス別最適閾値を探索する。

    One-vs-Rest方式で各クラスの最適閾値を独立に探索。
    各クラスについて、類似度が閾値以上ならそのクラスと予測、
    閾値未満なら他クラスと予測する形でF1スコアを計算し、
    F1が最大となる閾値を選択する。

    fixed_thresholdsで指定されたクラスは探索をスキップし、
    指定された固定値を使用する。

    Args:
        similarities: [N, num_classes] 各サンプルの各クラスへの類似度
        labels: [N] 正解ラベル
        num_classes: クラス数
        steps: 閾値探索のグリッド数
        fixed_thresholds: {label_id: threshold} 形式の固定閾値辞書
                          例: {0: 1.0, 8: 1.0} → ラベル0と8は閾値1.0で固定

    Returns:
        [num_classes] 各クラスの最適閾値
    """
    if fixed_thresholds is None:
        fixed_thresholds = {}

    thresholds = np.linspace(0.0, 1.0, steps)
    optimal_thresholds = np.full(num_classes, 0.5)  # デフォルト値

    for class_idx in range(num_classes):
        # 固定閾値が指定されている場合はスキップ
        if class_idx in fixed_thresholds:
            optimal_thresholds[class_idx] = fixed_thresholds[class_idx]
            continue

        best_f1 = 0.0
        best_thresh = 0.5

        # このクラスの正解サンプル
        true_positive = labels == class_idx

        # このクラスへの類似度が閾値以上かどうかで予測
        for thresh in thresholds:
            # このクラスへの類似度が閾値以上なら正と予測
            pred_positive = similarities[:, class_idx] >= thresh

            # F1スコア計算（0除算回避）
            if pred_positive.sum() == 0 or true_positive.sum() == 0:
                continue

            f1 = f1_score(true_positive, pred_positive, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = thresh

        optimal_thresholds[class_idx] = best_thresh

    return optimal_thresholds


def apply_class_thresholds(
    similarities: np.ndarray,
    thresholds: np.ndarray,
    unknown_label: int = -1,
) -> np.ndarray:
    """クラス別閾値を適用して予測ラベルを生成する。

    各サンプルについて、最も類似度の高いクラスを予測候補とし、
    そのクラスの類似度がクラス固有の閾値未満なら-1（未知）を割り当てる。

    Args:
        similarities: [N, num_classes] 各サンプルの各クラスへの類似度
        thresholds: [num_classes] 各クラスの閾値
        unknown_label: 未知選手に割り当てるラベル（デフォルト: -1）

    Returns:
        [N] 予測ラベル
    """
    # 最も類似度の高いクラスとその類似度を取得
    max_sims = similarities.max(axis=1)
    max_indices = similarities.argmax(axis=1)

    # 予測クラスの閾値を取得
    pred_thresholds = thresholds[max_indices]

    # 閾値未満なら-1を割り当て
    predictions = max_indices.copy()
    predictions[max_sims < pred_thresholds] = unknown_label

    return predictions


def validate_spatial_consistency(
    predictions: np.ndarray,
    similarities: np.ndarray,
    bbox_df: pd.DataFrame,
    distance_threshold: float = 100.0,
    unknown_label: int = -1,
    use_second_best: bool = False,
    thresholds: np.ndarray = None,
) -> np.ndarray:
    """同一フレーム内の空間整合性を検証し、異常予測を修正する。

    同一フレーム内で同じIDが割り振られたbboxの重心間距離が
    閾値を超える場合、低信頼度の予測を修正する。

    Args:
        predictions: [N] 予測ラベル
        similarities: [N, num_classes] 各サンプルの各クラスへの類似度
        bbox_df: x, y, w, h, frame列を含むDataFrame
        distance_threshold: 同一ID bbox間の最大許容距離（ピクセル）
        unknown_label: 未知選手に割り当てるラベル
        use_second_best: Trueの場合、矛盾検出時に2番目に類似度の高いクラスを
                        採用する（閾値を超えていれば）。Falseの場合は-1に変更。
        thresholds: [num_classes] 各クラスの閾値（use_second_best=True時に使用）

    Returns:
        [N] 修正後の予測ラベル
    """
    # bbox_dfのインデックスをリセットして連番にする
    bbox_df = bbox_df.reset_index(drop=True)
    result = predictions.copy()

    # frame列が存在しない場合は何もしない
    if "frame" not in bbox_df.columns:
        return result

    # 重心座標を計算
    centroids_x = bbox_df["x"].values + bbox_df["w"].values / 2
    centroids_y = bbox_df["y"].values + bbox_df["h"].values / 2

    # フレームごとに処理
    for frame_id in bbox_df["frame"].unique():
        frame_mask = bbox_df["frame"].values == frame_id
        frame_indices = np.where(frame_mask)[0]
        frame_preds = predictions[frame_indices]

        # 同じIDを持つbboxのグループを確認
        unique_labels = np.unique(frame_preds)
        for label_id in unique_labels:
            if label_id == unknown_label:
                continue

            same_label_mask = frame_preds == label_id
            same_label_indices = frame_indices[same_label_mask]

            if len(same_label_indices) < 2:
                continue

            # 重心座標を取得
            cx = centroids_x[same_label_indices]
            cy = centroids_y[same_label_indices]

            # 全ペアの距離を計算して最大距離を取得
            max_distance = 0.0
            for i in range(len(cx)):
                for j in range(i + 1, len(cx)):
                    dist = np.sqrt((cx[i] - cx[j]) ** 2 + (cy[i] - cy[j]) ** 2)
                    max_distance = max(max_distance, dist)

            # 距離が閾値を超える場合、最も低い類似度のものを修正
            if max_distance > distance_threshold:
                sims = similarities[same_label_indices, label_id]
                min_sim_local_idx = np.argmin(sims)
                min_sim_idx = same_label_indices[min_sim_local_idx]

                if use_second_best:
                    # 現在のクラス（1位）を除外した類似度を取得
                    sample_sims = similarities[min_sim_idx].copy()
                    sample_sims[label_id] = -1.0  # 現在のクラスを除外

                    # 閾値を超えるクラスを探す
                    if thresholds is not None:
                        # 各クラスで閾値を超えているかチェック
                        above_threshold_mask = sample_sims >= thresholds
                    else:
                        # デフォルト閾値0.5を使用
                        above_threshold_mask = sample_sims >= 0.5

                    if above_threshold_mask.any():
                        # 閾値を超えるクラスの中で最も類似度が高いものを選択
                        masked_sims = np.where(above_threshold_mask, sample_sims, -1.0)
                        best_alternative_class = np.argmax(masked_sims)
                        result[min_sim_idx] = best_alternative_class
                    else:
                        # 閾値を超えるクラスがない場合は-1
                        result[min_sim_idx] = unknown_label
                else:
                    result[min_sim_idx] = unknown_label

    return result


def compute_iou(box1: tuple, box2: tuple) -> float:
    """2つのbboxのIoUを計算する。

    Args:
        box1: (x, y, w, h) 形式のbbox
        box2: (x, y, w, h) 形式のbbox

    Returns:
        IoU値 (0.0 ~ 1.0)
    """
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    # 左上・右下座標に変換
    x1_min, y1_min = x1, y1
    x1_max, y1_max = x1 + w1, y1 + h1
    x2_min, y2_min = x2, y2
    x2_max, y2_max = x2 + w2, y2 + h2

    # 交差領域
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)

    inter_w = max(0, inter_x_max - inter_x_min)
    inter_h = max(0, inter_y_max - inter_y_min)
    inter_area = inter_w * inter_h

    # 各bboxの面積
    area1 = w1 * h1
    area2 = w2 * h2

    # IoU計算
    union_area = area1 + area2 - inter_area
    if union_area == 0:
        return 0.0

    return inter_area / union_area


def validate_iou_consistency(
    predictions: np.ndarray,
    similarities: np.ndarray,
    bbox_df: pd.DataFrame,
    iou_threshold: float = 0.5,
    unknown_label: int = -1,
) -> np.ndarray:
    """IoU整合性を検証し、重複予測を修正する。

    同一フレーム内で同じIDが割り振られたbboxについて、
    最も確信度の高いbboxを基準とし、他のbboxとのIoUを計算。
    IoUが閾値未満の場合、その（低確信度側の）bboxを-1に変更する。

    Args:
        predictions: [N] 予測ラベル
        similarities: [N, num_classes] 各サンプルの各クラスへの類似度
        bbox_df: x, y, w, h, frame列を含むDataFrame
        iou_threshold: 同一ID判定のIoU閾値（これ未満なら別物と判定し-1にする）
        unknown_label: 未知選手に割り当てるラベル

    Returns:
        [N] 修正後の予測ラベル
    """
    # bbox_dfのインデックスをリセットして連番にする
    bbox_df = bbox_df.reset_index(drop=True)
    result = predictions.copy()

    # frame列が存在しない場合は何もしない
    if "frame" not in bbox_df.columns:
        return result

    # bbox座標を取得
    boxes_x = bbox_df["x"].values
    boxes_y = bbox_df["y"].values
    boxes_w = bbox_df["w"].values
    boxes_h = bbox_df["h"].values

    # フレームごとに処理
    for frame_id in bbox_df["frame"].unique():
        frame_mask = bbox_df["frame"].values == frame_id
        frame_indices = np.where(frame_mask)[0]
        frame_preds = result[frame_indices]  # 現在の予測（距離検証後）

        # 同じIDを持つbboxのグループを確認
        unique_labels = np.unique(frame_preds)
        for label_id in unique_labels:
            if label_id == unknown_label:
                continue

            same_label_mask = frame_preds == label_id
            same_label_indices = frame_indices[same_label_mask]

            if len(same_label_indices) < 2:
                continue

            # このラベルに対する確信度（類似度）を取得
            sims = similarities[same_label_indices, label_id]

            # 最も確信度が高いbboxのインデックス
            best_idx_in_group = np.argmax(sims)
            best_global_idx = same_label_indices[best_idx_in_group]

            # 最高確信度のbboxの座標
            best_box = (
                boxes_x[best_global_idx],
                boxes_y[best_global_idx],
                boxes_w[best_global_idx],
                boxes_h[best_global_idx],
            )

            # 他のbboxとのIoUを計算
            for i, global_idx in enumerate(same_label_indices):
                if i == best_idx_in_group:
                    continue  # 最高確信度のbboxはスキップ

                other_box = (
                    boxes_x[global_idx],
                    boxes_y[global_idx],
                    boxes_w[global_idx],
                    boxes_h[global_idx],
                )

                iou = compute_iou(best_box, other_box)

                # IoUが閾値未満なら-1に変更
                if iou < iou_threshold:
                    result[global_idx] = unknown_label

    return result


def run_postprocess_pipeline(
    similarities: np.ndarray,
    bbox_df: pd.DataFrame,
    oof_similarities: np.ndarray = None,
    oof_labels: np.ndarray = None,
    per_class_thresholds: np.ndarray = None,
    fixed_thresholds: dict[int, float] = None,
    use_spatial_validation: bool = True,
    spatial_distance_threshold: float = 100.0,
    use_iou_validation: bool = True,
    iou_threshold: float = 0.5,
    threshold_search_steps: int = 20,
    use_spatial_second_best: bool = False,
    threshold_decay: float = 1.0,
    unknown_label: int = -1,
    logger=None,
) -> tuple[np.ndarray, np.ndarray]:
    """後処理パイプラインを実行する。

    Args:
        similarities: [N, num_classes] テストデータの類似度
        bbox_df: テストデータのbbox情報（x, y, w, h, frame）
        oof_similarities: [N_oof, num_classes] OOF類似度（閾値最適化用）
        oof_labels: [N_oof] OOF正解ラベル
        per_class_thresholds: [num_classes] 事前定義のクラス別閾値（Noneの場合はOOFから計算）
        fixed_thresholds: {label_id: threshold} 固定閾値辞書（一部クラスのみ固定、他は探索）
                          例: {0: 1.0, 8: 1.0}
        use_spatial_validation: 空間整合性検証を使用するか
        spatial_distance_threshold: 空間整合性の距離閾値
        use_iou_validation: IoU整合性検証を使用するか
        iou_threshold: IoU検証の閾値（これ未満なら-1にする）
        threshold_search_steps: 閾値探索のグリッド数
        use_spatial_second_best: 空間整合性検証で矛盾検出時に2番目に類似度の高い
                                クラスを採用するか（Falseの場合は-1に変更）
        threshold_search_steps: 閾値探索のグリッド数（デフォルト: 50 = 0.02刻み）
        threshold_decay: 閾値緩和係数（1.0=そのまま、0.9=10%緩和）。
                        Validationデータで最適化された閾値が厳しすぎる場合に使用。
        unknown_label: 未知選手のラベル
        logger: ロガー

    Returns:
        (predictions, thresholds): 最終予測とクラス別閾値
    """
    num_classes = similarities.shape[1]

    # クラス別閾値の決定
    if per_class_thresholds is not None:
        thresholds = np.array(per_class_thresholds)
        if logger:
            logger.info(f"Using pre-defined thresholds: {thresholds}")
    elif oof_similarities is not None and oof_labels is not None:
        thresholds = find_optimal_thresholds_per_class(
            oof_similarities,
            oof_labels,
            num_classes,
            steps=threshold_search_steps,
            fixed_thresholds=fixed_thresholds,
        )
        if logger:
            logger.info(f"Optimized thresholds per class: {thresholds}")
            if fixed_thresholds:
                logger.info(f"  (fixed labels: {fixed_thresholds})")
            logger.info(
                f"  Mean threshold: {thresholds.mean():.4f}, Std: {thresholds.std():.4f}"
            )

        # 閾値緩和係数を適用
        if threshold_decay < 1.0:
            original_mean = thresholds.mean()
            thresholds = thresholds * threshold_decay
            if logger:
                logger.info(
                    f"Applied threshold_decay={threshold_decay}: mean {original_mean:.4f} -> {thresholds.mean():.4f}"
                )
    else:
        # デフォルト: 全クラス同じ閾値（ただし固定閾値は適用）
        thresholds = np.full(num_classes, 0.5)
        if fixed_thresholds:
            for label_id, thresh in fixed_thresholds.items():
                if 0 <= label_id < num_classes:
                    thresholds[label_id] = thresh
        if logger:
            logger.info(f"Using default threshold 0.5 for all classes")
            if fixed_thresholds:
                logger.info(f"  (fixed labels: {fixed_thresholds})")

    # クラス別閾値を適用
    predictions = apply_class_thresholds(similarities, thresholds, unknown_label)

    unknown_count_before_spatial = (predictions == unknown_label).sum()
    if logger:
        logger.info(
            f"Unknown predictions after threshold: {unknown_count_before_spatial}"
        )

    # 空間整合性検証（距離ベース）
    if use_spatial_validation:
        predictions_before = predictions.copy()
        predictions = validate_spatial_consistency(
            predictions,
            similarities,
            bbox_df,
            distance_threshold=spatial_distance_threshold,
            unknown_label=unknown_label,
            use_second_best=use_spatial_second_best,
            thresholds=thresholds,
        )
        unknown_count_after_spatial = (predictions == unknown_label).sum()
        # 変更された予測の数を計算
        changed_count = (predictions != predictions_before).sum()
        second_best_applied = changed_count - (
            unknown_count_after_spatial - unknown_count_before_spatial
        )
        if logger:
            logger.info(
                f"Unknown predictions after spatial validation: {unknown_count_after_spatial}"
            )
            logger.info(f"  Spatial validation changed {changed_count} predictions")
            if use_spatial_second_best:
                logger.info(f"  Second-best class applied: {second_best_applied}")

    # IoU整合性検証
    if use_iou_validation:
        predictions = validate_iou_consistency(
            predictions,
            similarities,
            bbox_df,
            iou_threshold=iou_threshold,
            unknown_label=unknown_label,
        )
        unknown_count_after_iou = (predictions == unknown_label).sum()
        if logger:
            logger.info(
                f"Unknown predictions after IoU validation: {unknown_count_after_iou}"
            )

    return predictions, thresholds


@torch.no_grad()
def compute_similarities_from_embeddings(
    embeddings: torch.Tensor,
    prototypes: torch.Tensor,
) -> np.ndarray:
    """埋め込みとプロトタイプからコサイン類似度を計算する。

    Args:
        embeddings: [N, embedding_dim] 埋め込みベクトル（正規化済み）
        prototypes: [num_classes, embedding_dim] プロトタイプ（正規化済み）

    Returns:
        [N, num_classes] 類似度行列
    """
    # 正規化を確認
    embeddings = F.normalize(embeddings, p=2, dim=1)
    prototypes = F.normalize(prototypes, p=2, dim=1)

    # コサイン類似度
    similarities = F.linear(embeddings, prototypes)  # [N, num_classes]

    return similarities.cpu().numpy()
