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
    steps: int = 100,  # 精度向上のためデフォルトを100に変更
    fixed_thresholds: dict[int, float] = None,
) -> np.ndarray:
    """OOF類似度と正解ラベルからクラス別最適閾値を探索する。

    One-vs-Rest方式で各クラスの最適閾値を独立に探索。
    各クラスについて、類似度が閾値以上ならそのクラスと予測、
    閾値未満なら他クラスと予測する形でF1スコアを計算し、
    F1が最大となる閾値を選択する。

    Args:
        similarities: [N, num_classes] 各サンプルの各クラスへの類似度
        labels: [N] 正解ラベル
        num_classes: クラス数
        steps: 閾値探索のグリッド数

    Returns:
        [num_classes] 各クラスの最適閾値
    """
    if fixed_thresholds is None:
        fixed_thresholds = {}

    thresholds = np.linspace(0.0, 1.0, steps)
    optimal_thresholds = np.full(num_classes, 0.5)  # デフォルト値

    for class_idx in range(num_classes):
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
) -> np.ndarray:
    """同一フレーム内の空間整合性を検証する（距離依存・重複許容版）。

    ユーザー要件:
    1. 同一フレーム内で同じIDが重複していても、距離が近ければ(<= threshold)許容する。
       (NMSの結果などで複数のbboxに同じIDがつくケースを考慮)
    2. 距離が遠い(> threshold)場合のみ、空間的な矛盾として処理する。
    3. 矛盾がある場合は、類似度(スコア)が低い方をUnknownに変更する。

    Args:
        predictions: [N] 予測ラベル
        similarities: [N, num_classes] 類似度行列
        bbox_df: 'frame', 'x', 'y', 'w', 'h' 列を含むDataFrame
        distance_threshold: 許容する最大距離（ピクセル）
        unknown_label: Unknownラベル

    Returns:
        [N] 修正後の予測ラベル
    """
    # インデックスをリセットして連番にする（result配列との対応用）
    bbox_df = bbox_df.reset_index(drop=True)
    result = predictions.copy()

    if "frame" not in bbox_df.columns:
        return result

    # 重心座標を計算
    cx = bbox_df["x"].values + bbox_df["w"].values / 2
    cy = bbox_df["y"].values + bbox_df["h"].values / 2
    coords = np.stack([cx, cy], axis=1)

    # フレームID
    frames = bbox_df["frame"].values
    unique_frames = np.unique(frames)

    for frame_id in unique_frames:
        # このフレームに属するインデックス
        frame_indices = np.where(frames == frame_id)[0]

        # フレーム内の予測と座標
        frame_preds = result[frame_indices]
        frame_coords = coords[frame_indices]

        # 重複しているラベル（Unknown以外）を抽出
        unique_labels, counts = np.unique(frame_preds, return_counts=True)
        duplicate_labels = unique_labels[
            (counts > 1) & (unique_labels != unknown_label)
        ]

        for label in duplicate_labels:
            # このラベルを持つbboxのローカルインデックス
            # (frame_indices内での位置)
            dupe_mask = frame_preds == label
            local_indices = np.where(dupe_mask)[0]

            # グローバルインデックス（全体での位置）
            global_indices = frame_indices[local_indices]

            # 対象の座標とスコア
            target_coords = frame_coords[local_indices]
            target_scores = similarities[global_indices, label]

            # スコアが高い順にソート
            # argsortは昇順なので [::-1] で降順にする
            sort_order = np.argsort(target_scores)[::-1]
            sorted_global_indices = global_indices[sort_order]
            sorted_coords = target_coords[sort_order]

            # 採用済み（Keep）リスト
            kept_coords = []

            # スコアが高い順に判定
            for i in range(len(sorted_global_indices)):
                current_idx = sorted_global_indices[i]
                current_coord = sorted_coords[i]

                is_far_from_any_kept = False

                # 既に採用された（自分よりスコアが高い）bboxと比較
                for kept_coord in kept_coords:
                    dist = np.sqrt(np.sum((current_coord - kept_coord) ** 2))

                    # どれか一つとでも距離が閾値を超えていたらNG
                    # 「本物（高スコア）」から離れているので偽物とみなす
                    if dist > distance_threshold:
                        is_far_from_any_kept = True
                        break

                if is_far_from_any_kept:
                    # 矛盾（遠い）ので消す
                    result[current_idx] = unknown_label
                else:
                    # 問題ないので採用リストに追加
                    kept_coords.append(current_coord)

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
        use_spatial_validation: 空間整合性検証を使用するか
        spatial_distance_threshold: 空間整合性の距離閾値
        threshold_search_steps: 閾値探索のグリッド数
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
    else:
        # デフォルト: 全クラス同じ閾値
        thresholds = np.full(num_classes, 0.5)
        if logger:
            logger.info(f"Using default threshold 0.5 for all classes")

    # クラス別閾値を適用
    predictions = apply_class_thresholds(similarities, thresholds, unknown_label)

    unknown_count_before_spatial = (predictions == unknown_label).sum()
    if logger:
        logger.info(
            f"Unknown predictions after threshold: {unknown_count_before_spatial}"
        )

    # 空間整合性検証
    if use_spatial_validation:
        predictions = validate_spatial_consistency(
            predictions,
            similarities,
            bbox_df,
            distance_threshold=spatial_distance_threshold,
            unknown_label=unknown_label,
        )
        unknown_count_after_spatial = (predictions == unknown_label).sum()
        if logger:
            logger.info(
                f"Unknown predictions after spatial validation: {unknown_count_after_spatial}"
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
