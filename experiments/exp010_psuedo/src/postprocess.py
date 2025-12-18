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
    thresholds = np.linspace(0.0, 1.0, steps)
    optimal_thresholds = np.full(num_classes, 0.5)  # デフォルト値

    for class_idx in range(num_classes):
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

    各サンプルについて、閾値を超えたクラスの中から最も類似度の高いものを選択。
    どのクラスも閾値を超えない場合は-1（未知）を割り当てる。

    Args:
        similarities: [N, num_classes] 各サンプルの各クラスへの類似度
        thresholds: [num_classes] 各クラスの閾値
        unknown_label: 未知選手に割り当てるラベル（デフォルト: -1）

    Returns:
        [N] 予測ラベル
    """
    n_samples = len(similarities)
    predictions = np.full(n_samples, unknown_label)
    
    # 各クラスが閾値を超えているかどうか
    valid_mask = similarities >= thresholds  # [N, num_classes]
    
    for i in range(n_samples):
        valid_classes = np.where(valid_mask[i])[0]
        if len(valid_classes) > 0:
            # 閾値を超えたクラスの中で最大類似度のものを選択
            best_class = valid_classes[np.argmax(similarities[i, valid_classes])]
            predictions[i] = best_class
    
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

    Args:
        predictions: [N] 予測ラベル
        similarities: [N, num_classes] 各サンプルの各クラスへの類似度
        bbox_df: x, y, w, h, frame列を含むDataFrame
        distance_threshold: 同一ID bbox間の最大許容距離（ピクセル）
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

            # 距離が閾値を超える場合、最も低い類似度のものを-1に
            if max_distance > distance_threshold:
                sims = similarities[same_label_indices, label_id]
                min_sim_idx = same_label_indices[np.argmin(sims)]
                result[min_sim_idx] = unknown_label

    return result


def enforce_play_consistency(
    predictions: np.ndarray,
    similarities: np.ndarray,
    play_ids: np.ndarray,
    max_players_per_play: int = 10,
    unknown_label: int = -1,
    logger=None,
) -> np.ndarray:
    """Play単位でラベル整合性を強制する。

    同一Play内では同じ選手セットがコート上にいるという仮定のもと、
    Play全体で高確信のラベルセットを決定し、各予測をそのセット内に制限する。

    Args:
        predictions: [N] 予測ラベル（初期予測）
        similarities: [N, num_classes] 各サンプルの各クラスへの類似度
        play_ids: [N] 各サンプルのPlay ID（例: "Q001_000"）
        max_players_per_play: Play内の最大選手数
        unknown_label: 未知選手のラベル
        logger: ロガー

    Returns:
        [N] 修正後の予測ラベル
    """
    result = predictions.copy()
    unique_plays = np.unique(play_ids)
    
    for play_id in unique_plays:
        play_mask = play_ids == play_id
        play_indices = np.where(play_mask)[0]
        play_sims = similarities[play_mask]  # [N_play, num_classes]
        
        if len(play_indices) == 0:
            continue
        
        # 各ラベルのPlay全体での確信度（最大類似度を使用）
        label_confidence = play_sims.max(axis=0)  # [num_classes]
        
        # 高確信のラベルセット（top-k）
        top_labels = np.argsort(label_confidence)[-max_players_per_play:]
        top_labels_set = set(top_labels)
        
        # 各サンプルを再予測: top_labels内で最大類似度のものを選択
        modified_count = 0
        for idx in play_indices:
            current_pred = result[idx]
            
            # 現在の予測がtop_labels内にない場合、再予測
            if current_pred not in top_labels_set and current_pred != unknown_label:
                # top_labels内で最大類似度のものを選択
                best_label = top_labels[np.argmax(similarities[idx, top_labels])]
                result[idx] = best_label
                modified_count += 1
        
        if logger and modified_count > 0:
            logger.debug(
                f"[Play {play_id}] Modified {modified_count} predictions for consistency"
            )
    
    return result


def enforce_temporal_continuity(
    predictions: np.ndarray,
    similarities: np.ndarray,
    bbox_df: pd.DataFrame,
    max_movement_per_frame: float = 150.0,
    unknown_label: int = -1,
    logger=None,
) -> np.ndarray:
    """時間的連続性を強制する（超移動禁止）。

    連続フレーム間で同じラベルが割り当てられた場合、
    bbox間の移動距離が閾値を超えていれば低確信度の方を修正する。

    Args:
        predictions: [N] 予測ラベル
        similarities: [N, num_classes] 各サンプルの各クラスへの類似度
        bbox_df: x, y, w, h, frame, play_id列を含むDataFrame
        max_movement_per_frame: 1フレームあたりの最大許容移動距離（ピクセル）
        unknown_label: 未知選手のラベル
        logger: ロガー

    Returns:
        [N] 修正後の予測ラベル
    """
    bbox_df = bbox_df.reset_index(drop=True)
    result = predictions.copy()
    
    if "frame" not in bbox_df.columns:
        return result
    
    # play_id列がなければquarterを使用
    play_col = "play_id" if "play_id" in bbox_df.columns else "quarter"
    if play_col not in bbox_df.columns:
        return result
    
    # 重心座標を計算
    centroids_x = bbox_df["x"].values + bbox_df["w"].values / 2
    centroids_y = bbox_df["y"].values + bbox_df["h"].values / 2
    
    modified_count = 0
    
    # Play単位で処理
    for play_id in bbox_df[play_col].unique():
        play_mask = bbox_df[play_col].values == play_id
        play_indices = np.where(play_mask)[0]
        
        if len(play_indices) == 0:
            continue
        
        # フレーム順にソート
        play_frames = bbox_df.loc[play_indices, "frame"].values
        sorted_frame_order = np.argsort(play_frames)
        sorted_indices = play_indices[sorted_frame_order]
        sorted_frames = play_frames[sorted_frame_order]
        
        # 連続フレームを取得
        unique_frames = np.unique(sorted_frames)
        
        for i in range(len(unique_frames) - 1):
            curr_frame = unique_frames[i]
            next_frame = unique_frames[i + 1]
            
            # フレーム間隔が大きすぎる場合はスキップ（連続性がない）
            if next_frame - curr_frame > 5:
                continue
            
            curr_mask = sorted_frames == curr_frame
            next_mask = sorted_frames == next_frame
            
            curr_indices = sorted_indices[curr_mask]
            next_indices = sorted_indices[next_mask]
            
            # 同じラベルのペアを探す
            for curr_idx in curr_indices:
                curr_label = result[curr_idx]
                if curr_label == unknown_label:
                    continue
                
                for next_idx in next_indices:
                    next_label = result[next_idx]
                    if next_label != curr_label:
                        continue
                    
                    # 同じラベルのペア発見 - 距離を計算
                    dist = np.sqrt(
                        (centroids_x[curr_idx] - centroids_x[next_idx]) ** 2 +
                        (centroids_y[curr_idx] - centroids_y[next_idx]) ** 2
                    )
                    
                    # フレーム間隔を考慮した閾値
                    frame_diff = next_frame - curr_frame
                    threshold = max_movement_per_frame * frame_diff
                    
                    if dist > threshold:
                        # 距離が閾値を超える - 低確信度の方を修正
                        curr_sim = similarities[curr_idx, curr_label]
                        next_sim = similarities[next_idx, next_label]
                        
                        if curr_sim < next_sim:
                            # 現在フレームの方が低確信度 - 次に良いラベルを探す
                            other_labels = [l for l in range(similarities.shape[1]) 
                                          if l != curr_label]
                            if other_labels:
                                new_label = other_labels[
                                    np.argmax(similarities[curr_idx, other_labels])
                                ]
                                result[curr_idx] = new_label
                                modified_count += 1
                        else:
                            # 次フレームの方が低確信度
                            other_labels = [l for l in range(similarities.shape[1]) 
                                          if l != next_label]
                            if other_labels:
                                new_label = other_labels[
                                    np.argmax(similarities[next_idx, other_labels])
                                ]
                                result[next_idx] = new_label
                                modified_count += 1
    
    if logger and modified_count > 0:
        logger.info(f"Temporal continuity: modified {modified_count} predictions")
    
    return result


def run_postprocess_pipeline(
    similarities: np.ndarray,
    bbox_df: pd.DataFrame,
    oof_similarities: np.ndarray = None,
    oof_labels: np.ndarray = None,
    per_class_thresholds: np.ndarray = None,
    use_spatial_validation: bool = True,
    spatial_distance_threshold: float = 100.0,
    use_play_consistency: bool = False,
    max_players_per_play: int = 10,
    use_temporal_continuity: bool = False,
    max_movement_per_frame: float = 150.0,
    threshold_search_steps: int = 20,
    unknown_label: int = -1,
    logger=None,
) -> tuple[np.ndarray, np.ndarray]:
    """後処理パイプラインを実行する。

    Args:
        similarities: [N, num_classes] テストデータの類似度
        bbox_df: テストデータのbbox情報（x, y, w, h, frame, quarter/play_id）
        oof_similarities: [N_oof, num_classes] OOF類似度（閾値最適化用）
        oof_labels: [N_oof] OOF正解ラベル
        per_class_thresholds: [num_classes] 事前定義のクラス別閾値（Noneの場合はOOFから計算）
        use_spatial_validation: 空間整合性検証を使用するか
        spatial_distance_threshold: 空間整合性の距離閾値
        use_play_consistency: Play単位の選手整合性を強制するか
        max_players_per_play: Play内の最大選手数
        use_temporal_continuity: 時間的連続性を強制するか
        max_movement_per_frame: 1フレームあたりの最大許容移動距離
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

    unknown_count_initial = (predictions == unknown_label).sum()
    if logger:
        logger.info(f"Unknown predictions after threshold: {unknown_count_initial}")

    # Play単位の選手整合性
    if use_play_consistency:
        play_col = "play_id" if "play_id" in bbox_df.columns else "quarter"
        if play_col in bbox_df.columns:
            play_ids = bbox_df[play_col].values
            predictions = enforce_play_consistency(
                predictions,
                similarities,
                play_ids,
                max_players_per_play=max_players_per_play,
                unknown_label=unknown_label,
                logger=logger,
            )
            if logger:
                logger.info(f"Applied play consistency enforcement")

    # 時間的連続性（超移動禁止）
    if use_temporal_continuity:
        predictions = enforce_temporal_continuity(
            predictions,
            similarities,
            bbox_df,
            max_movement_per_frame=max_movement_per_frame,
            unknown_label=unknown_label,
            logger=logger,
        )

    # 空間整合性検証（同一フレーム内）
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
            logger.info(f"Unknown predictions after spatial validation: {unknown_count_after_spatial}")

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
