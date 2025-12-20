"""後処理モジュール (Refined)

クラス別閾値最適化と空間整合性検証による後処理機能を提供。
Argmax制約を考慮した厳密な閾値探索を実装。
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
    steps: int = 100,  # 精度向上のためデフォルトを100に変更
    fixed_thresholds: dict[int, float] = None,
) -> np.ndarray:
    """OOF類似度と正解ラベルからクラス別最適閾値を探索する。

    【重要修正】
    推論時の挙動(Argmax -> Threshold)と一致させるため、
    「Argmaxがそのクラスであり、かつスコアが閾値以上」の場合のみを陽性とみなす
    厳密な最適化を行う。

    Args:
        similarities: [N, num_classes] 各サンプルの各クラスへの類似度
        labels: [N] 正解ラベル
        num_classes: クラス数
        steps: 探索グリッド数
        fixed_thresholds: 固定閾値

    Returns:
        optimal_thresholds: [num_classes] 各クラスの最適閾値
    """
    if fixed_thresholds is None:
        fixed_thresholds = {}

    thresholds = np.linspace(0.0, 1.0, steps)
    optimal_thresholds = np.full(num_classes, 0.5)

    # 事前にArgmaxを計算（推論時の挙動をシミュレート）
    # shape: [N]
    pred_classes_argmax = similarities.argmax(axis=1)

    # 各サンプルが「Argmaxでそのクラスを選んでいるか」のマスク
    # shape: [N, num_classes]
    argmax_mask = np.zeros_like(similarities, dtype=bool)
    # 高速化のため、fancy indexingを使用
    rows = np.arange(len(similarities))
    argmax_mask[rows, pred_classes_argmax] = True

    for class_idx in range(num_classes):
        if class_idx in fixed_thresholds:
            optimal_thresholds[class_idx] = fixed_thresholds[class_idx]
            continue

        # このクラスが正解であるフラグ (Ground Truth)
        y_true = labels == class_idx

        # このクラスのスコア抽出
        class_sims = similarities[:, class_idx]

        # このクラスがArgmaxとして選ばれているか
        is_argmax = argmax_mask[:, class_idx]

        best_f1 = -1.0
        best_thresh = 0.5

        for thresh in thresholds:
            # 予測がPositiveになる条件:
            # 1. Argmaxがこのクラスである (推論時の競合に勝っている)
            # 2. そのスコアが閾値以上である
            y_pred = is_argmax & (class_sims >= thresh)

            # すべてNegativeになってしまう場合や、正解がない場合のガード
            if y_pred.sum() == 0 and y_true.sum() == 0:
                f1 = 1.0  # どちらも0なら完璧
            else:
                f1 = f1_score(y_true, y_pred, zero_division=0)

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
    # 1. 最も類似度の高いクラスを選択 (Argmax)
    max_indices = similarities.argmax(axis=1)
    max_sims = similarities.max(axis=1)

    # 2. 選択されたクラスに対応する閾値を取得
    pred_thresholds = thresholds[max_indices]

    # 3. 閾値判定
    predictions = max_indices.copy()
    # 類似度が閾値を下回る場合は Unknown とする
    predictions[max_sims < pred_thresholds] = unknown_label

    return predictions


def validate_spatial_consistency(
    predictions: np.ndarray,
    similarities: np.ndarray,
    bbox_df: pd.DataFrame,
    distance_threshold: float = 100.0,
    unknown_label: int = -1,
) -> np.ndarray:
    """同一フレーム内の空間整合性を検証し、異常予測を修正する。

    同一フレーム内で同じIDが割り振られたbboxの重心間距離が
    閾値を超える場合、低信頼度の予測を-1に変更する。

    【高速化】距離行列を一括計算して効率化。

    Args:
        predictions: [N] 予測ラベル
        similarities: [N, num_classes] 各サンプルの各クラスへの類似度
        bbox_df: x, y, w, h, frame列を含むDataFrame
        distance_threshold: 同一ID bbox間の最大許容距離（ピクセル）
        unknown_label: 未知選手に割り当てるラベル

    Returns:
        [N] 修正後の予測ラベル
    """
    bbox_df = bbox_df.reset_index(drop=True)
    result = predictions.copy()

    if "frame" not in bbox_df.columns:
        return result

    # 重心座標を一括計算
    cx = bbox_df["x"].values + bbox_df["w"].values / 2
    cy = bbox_df["y"].values + bbox_df["h"].values / 2
    coords = np.stack([cx, cy], axis=1)

    # フレームごとに処理
    unique_frames = bbox_df["frame"].unique()

    for frame_id in unique_frames:
        # 現在のフレームに属するインデックスを取得
        frame_mask = bbox_df["frame"].values == frame_id
        frame_indices = np.where(frame_mask)[0]

        if len(frame_indices) < 2:
            continue

        # フレーム内の予測ラベルと座標
        frame_preds = result[frame_indices]
        frame_coords = coords[frame_indices]

        # 重複しているラベル（Unknown以外）を探す
        labels, counts = np.unique(frame_preds, return_counts=True)
        duplicate_labels = labels[(counts > 1) & (labels != unknown_label)]

        for label in duplicate_labels:
            # このラベルを持つbboxのローカルインデックス
            dupe_mask = frame_preds == label
            dupe_local_indices = np.where(dupe_mask)[0]

            # グローバルインデックス
            dupe_global_indices = frame_indices[dupe_local_indices]

            # 対象の座標と類似度
            target_coords = frame_coords[dupe_local_indices]
            target_sims = similarities[dupe_global_indices, label]

            # 距離行列を計算 (N, N)
            # scipy.spatial.distance.pdist でも良いが、Nが小さいのでブロードキャストで十分
            diff = target_coords[:, None, :] - target_coords[None, :, :]
            dists = np.sqrt(np.sum(diff**2, axis=2))

            # 距離が閾値を超えるペアを探して、信頼度が低い方を消去する
            # 三角行列の上側だけ見れば良い
            num_dupes = len(dupe_global_indices)
            for i in range(num_dupes):
                for j in range(i + 1, num_dupes):
                    if dists[i, j] > distance_threshold:
                        # 閾値より遠い場合、矛盾している
                        # スコアが低い方をUnknownにする
                        if target_sims[i] < target_sims[j]:
                            result[dupe_global_indices[i]] = unknown_label
                        else:
                            result[dupe_global_indices[j]] = unknown_label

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
    threshold_search_steps: int = 100,  # デフォルトを100に変更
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
        fixed_thresholds: 固定閾値辞書
        use_spatial_validation: 空間整合性検証を使用するか
        spatial_distance_threshold: 空間整合性の距離閾値
        threshold_search_steps: 閾値探索のグリッド数
        threshold_decay: 閾値緩和係数（1.0=そのまま、0.9=10%緩和）
        unknown_label: 未知選手のラベル
        logger: ロガー

    Returns:
        (predictions, thresholds): 最終予測とクラス別閾値
    """
    num_classes = similarities.shape[1]

    # --- 1. 閾値の決定 ---
    if per_class_thresholds is not None:
        thresholds = np.array(per_class_thresholds)
        if logger:
            logger.info(f"Using pre-defined thresholds: {thresholds}")

    elif oof_similarities is not None and oof_labels is not None:
        # OOFデータを使って最適閾値を計算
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
            logger.info(f"  Mean: {thresholds.mean():.4f}, Std: {thresholds.std():.4f}")

        # 閾値の緩和 (Decay)
        if threshold_decay < 1.0:
            # 固定閾値以外にのみ適用
            mask = np.ones(num_classes, dtype=bool)
            if fixed_thresholds:
                for k in fixed_thresholds:
                    if 0 <= k < num_classes:
                        mask[k] = False

            original_mean = thresholds.mean()
            thresholds[mask] *= threshold_decay

            if logger:
                logger.info(
                    f"Applied decay {threshold_decay}: Mean {original_mean:.4f} -> {thresholds.mean():.4f}"
                )
                if fixed_thresholds:
                    logger.info(f"  (fixed thresholds not decayed: {fixed_thresholds})")

    else:
        # デフォルト
        thresholds = np.full(num_classes, 0.5)
        if fixed_thresholds:
            for k, v in fixed_thresholds.items():
                if 0 <= k < num_classes:
                    thresholds[k] = v
        if logger:
            logger.info("Using default threshold 0.5 for all classes")
            if fixed_thresholds:
                logger.info(f"  (fixed labels: {fixed_thresholds})")

    # --- 2. 閾値適用による予測 ---
    predictions = apply_class_thresholds(similarities, thresholds, unknown_label)

    if logger:
        n_unknown = (predictions == unknown_label).sum()
        logger.info(
            f"Unknown predictions (Thresholding): {n_unknown}/{len(predictions)}"
        )

    # --- 3. 空間整合性検証 ---
    if use_spatial_validation:
        predictions = validate_spatial_consistency(
            predictions,
            similarities,
            bbox_df,
            distance_threshold=spatial_distance_threshold,
            unknown_label=unknown_label,
        )

        if logger:
            n_unknown_spatial = (predictions == unknown_label).sum()
            logger.info(
                f"Unknown predictions (Spatial): {n_unknown_spatial}/{len(predictions)}"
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
    embeddings = F.normalize(embeddings, p=2, dim=1)
    prototypes = F.normalize(prototypes, p=2, dim=1)
    similarities = F.linear(embeddings, prototypes)
    return similarities.cpu().numpy()
