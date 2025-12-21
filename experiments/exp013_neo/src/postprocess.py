"""後処理モジュール

クラス別閾値最適化と空間整合性検証による後処理機能を提供。
"""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

try:
    import pulp

    PULP_AVAILABLE = True
except ImportError:
    PULP_AVAILABLE = False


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


def run_postprocess_pipeline(
    similarities: np.ndarray,
    bbox_df: pd.DataFrame,
    oof_similarities: np.ndarray = None,
    oof_labels: np.ndarray = None,
    per_class_thresholds: np.ndarray = None,
    use_spatial_validation: bool = True,
    spatial_distance_threshold: float = 100.0,
    threshold_search_steps: int = 20,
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
        )
        if logger:
            logger.info(f"Optimized thresholds per class: {thresholds}")
    else:
        # デフォルト: 全クラス同じ閾値
        thresholds = np.full(num_classes, 0.5)
        if logger:
            logger.info("Using default threshold 0.5 for all classes")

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


def prepare_ilp_data(
    similarities: np.ndarray,
    bbox_df: pd.DataFrame,
    normalize_coords: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """ILP用にデータを (T, B, P) 形式に変換する。

    Args:
        similarities: [N, num_classes] 各サンプルの各クラスへの類似度
        bbox_df: x, y, w, h, frame列を含むDataFrame
        normalize_coords: 座標を正規化するか（0-1範囲）

    Returns:
        (probs, bbox_pos, frame_mapping):
            - probs: [T, B, P] 確率行列（P=num_classes+1、0はNO_PERSON）
            - bbox_pos: [T, B, 2] 重心座標（x, y）
            - frame_mapping: {frame_id: (start_idx, end_idx)} 逆変換用マッピング
    """
    bbox_df = bbox_df.reset_index(drop=True)
    num_classes = similarities.shape[1]
    P = num_classes + 1  # NO_PERSON (0) + プレイヤー (1..num_classes)

    if "frame" not in bbox_df.columns:
        raise ValueError("bbox_df must have 'frame' column")

    # フレームごとにグループ化
    frame_groups = bbox_df.groupby("frame")
    frame_ids = sorted(bbox_df["frame"].unique())
    T = len(frame_ids)
    B = frame_groups.size().max()  # 最大bbox数

    # 確率行列を初期化（パディング部分はNO_PERSON=0に設定）
    probs = np.zeros((T, B, P), dtype=np.float32)
    probs[:, :, 0] = 1.0  # デフォルトはNO_PERSON

    # 重心座標を計算
    centroids_x = bbox_df["x"].values + bbox_df["w"].values / 2
    centroids_y = bbox_df["y"].values + bbox_df["h"].values / 2

    # 座標正規化用の最大値（フレームサイズを想定、または実際の最大値を使用）
    if normalize_coords:
        # 画像サイズを想定（実際のフレームサイズが分かればそれを使用）
        max_x = max(bbox_df["x"].max() + bbox_df["w"].max(), 1920)
        max_y = max(bbox_df["y"].max() + bbox_df["h"].max(), 1080)
        centroids_x = centroids_x / max_x
        centroids_y = centroids_y / max_y

    bbox_pos = np.zeros((T, B, 2), dtype=np.float32)
    frame_mapping = {}

    # 各フレームを処理
    for t, frame_id in enumerate(frame_ids):
        frame_mask = bbox_df["frame"].values == frame_id
        frame_indices = np.where(frame_mask)[0]
        num_bboxes = len(frame_indices)

        # 逆変換用マッピング
        frame_mapping[frame_id] = (frame_indices[0], frame_indices[-1] + 1)

        # 確率を設定（NO_PERSON=0は除外、プレイヤー=1..num_classes）
        for b, orig_idx in enumerate(frame_indices):
            # 類似度を確率に変換（softmax風だが、NO_PERSON用に調整）
            sims = similarities[orig_idx, :]  # [num_classes]
            # プレイヤークラス (1..num_classes) に確率を割り当て
            probs[t, b, 1:] = sims
            # NO_PERSONの確率は1 - max(similarities)とする
            probs[t, b, 0] = max(0.0, 1.0 - sims.max())

            # 重心座標
            bbox_pos[t, b, 0] = centroids_x[orig_idx]
            bbox_pos[t, b, 1] = centroids_y[orig_idx]

        # パディング部分の座標は十分離れた値に設定（制約を無効化）
        for b in range(num_bboxes, B):
            bbox_pos[t, b, :] = 10.0  # 正規化後なら十分大きい値

    return probs, bbox_pos, frame_mapping


def post_processing_ilp(
    probs: np.ndarray,  # (T, B, P)
    bbox_pos: np.ndarray,  # (T, B, 2)
    mu: float = 2.0,  # same-time duplicate penalty
    MAX_DIST: float = 1.0,  # 距離閾値
) -> np.ndarray:
    """PuLPを使った整数線形計画法による最適化。

    Args:
        probs: [T, B, P] 確率行列（P=num_classes+1、0はNO_PERSON）
        bbox_pos: [T, B, 2] 重心座標（正規化済み）
        mu: 同時刻重複ペナルティ
        MAX_DIST: 距離閾値（正規化後の距離）

    Returns:
        assignment: [T, B] 予測ラベル（0=NO_PERSON, 1..num_classes=プレイヤー）
    """
    if not PULP_AVAILABLE:
        raise ImportError(
            "pulp is required for ILP post-processing. Install with: pip install pulp"
        )

    T, B, P = probs.shape
    NO_PERSON = 0
    REAL_PLAYERS = range(1, P)  # exclude NO_PERSON

    problem = pulp.LpProblem("Player_Assignment", pulp.LpMaximize)

    # =====================
    # Variables
    # =====================
    x = pulp.LpVariable.dicts(
        "x",
        ((t, b, p) for t in range(T) for b in range(B) for p in range(P)),
        cat="Binary",
    )

    y = pulp.LpVariable.dicts("y", (p for p in REAL_PLAYERS), cat="Binary")

    # same-time duplicate
    w = pulp.LpVariable.dicts(
        "w",
        (
            (t, b1, b2, p)
            for t in range(T)
            for b1 in range(B)
            for b2 in range(b1 + 1, B)
            for p in REAL_PLAYERS
        ),
        cat="Binary",
    )

    # =====================
    # Distances
    # =====================
    dist_same = {}
    for t in range(T):
        for b1 in range(B):
            for b2 in range(b1 + 1, B):
                dist_same[(t, b1, b2)] = np.linalg.norm(
                    bbox_pos[t, b1] - bbox_pos[t, b2]
                )

    # =====================
    # Objective
    # =====================
    problem += pulp.lpSum(
        probs[t, b, p] * x[(t, b, p)]
        for t in range(T)
        for b in range(B)
        for p in range(P)
    ) - mu * pulp.lpSum(
        dist_same[(t, b1, b2)] * w[(t, b1, b2, p)] for (t, b1, b2, p) in w
    )

    # =====================
    # Constraints
    # =====================

    # (1) each bbox gets exactly one label
    for t in range(T):
        for b in range(B):
            problem += pulp.lpSum(x[(t, b, p)] for p in range(P)) == 1

    # (2) x -> y (exclude NO_PERSON)
    for t in range(T):
        for b in range(B):
            for p in REAL_PLAYERS:
                problem += x[(t, b, p)] <= y[p]

    # (3) total number of players <= 10
    problem += pulp.lpSum(y[p] for p in REAL_PLAYERS) <= 10

    # (4) same-time duplicate penalty
    for t, b1, b2, p in w:
        problem += w[(t, b1, b2, p)] <= x[(t, b1, p)]
        problem += w[(t, b1, b2, p)] <= x[(t, b2, p)]
        problem += w[(t, b1, b2, p)] >= x[(t, b1, p)] + x[(t, b2, p)] - 1

        if dist_same[(t, b1, b2)] > MAX_DIST:
            problem += w[(t, b1, b2, p)] == 0

    # =====================
    # Solve
    # =====================
    problem.solve(pulp.PULP_CBC_CMD(msg=False))

    assignment = np.full((T, B), NO_PERSON, dtype=int)
    for t in range(T):
        for b in range(B):
            for p in range(P):
                if pulp.value(x[(t, b, p)]) > 0.5:
                    assignment[t, b] = p

    return assignment


def run_ilp_postprocess_pipeline(
    similarities: np.ndarray,
    bbox_df: pd.DataFrame,
    mu: float = 2.0,
    ilp_max_dist: float = 1.0,
    ilp_normalize_coords: bool = True,
    unknown_label: int = -1,
    logger=None,
) -> np.ndarray:
    """ILP後処理パイプラインを実行する。

    Args:
        similarities: [N, num_classes] テストデータの類似度
        bbox_df: テストデータのbbox情報（x, y, w, h, frame）
        mu: 同時刻重複ペナルティ
        ilp_max_dist: 距離閾値（正規化後の距離）
        ilp_normalize_coords: 座標を正規化するか
        unknown_label: 未知選手のラベル（ILPでは使用されないが互換性のため）
        logger: ロガー

    Returns:
        predictions: [N] 最終予測ラベル
    """
    if not PULP_AVAILABLE:
        if logger:
            logger.error("pulp is not available. Please install with: pip install pulp")
        raise ImportError("pulp is required for ILP post-processing")

    if logger:
        logger.info("Using ILP post-processing pipeline")
        logger.info(
            f"Parameters: mu={mu}, max_dist={ilp_max_dist}, normalize_coords={ilp_normalize_coords}"
        )

    # データ変換
    probs, bbox_pos, frame_mapping = prepare_ilp_data(
        similarities, bbox_df, normalize_coords=ilp_normalize_coords
    )
    T, B, P = probs.shape

    if logger:
        logger.info(f"ILP problem size: T={T}, B={B}, P={P}")

    # ILP最適化実行
    assignment = post_processing_ilp(probs, bbox_pos, mu=mu, MAX_DIST=ilp_max_dist)

    if logger:
        logger.info("ILP optimization completed")

    # 逆変換: assignment [T, B] -> predictions [N]
    bbox_df = bbox_df.reset_index(drop=True)
    predictions = np.full(len(bbox_df), unknown_label, dtype=int)

    for frame_id, (start_idx, end_idx) in frame_mapping.items():
        frame_mask = bbox_df["frame"].values == frame_id
        frame_indices = np.where(frame_mask)[0]
        t = sorted(bbox_df["frame"].unique()).index(frame_id)

        for b, orig_idx in enumerate(frame_indices):
            if b < B:
                pred_label = assignment[t, b]
                # NO_PERSON (0) を unknown_label (-1) に変換
                if pred_label == 0:
                    predictions[orig_idx] = unknown_label
                else:
                    # プレイヤーIDは1-indexedなので、そのまま使用（0-indexedに変換する場合は-1）
                    # ただし、similaritiesは0-indexedなので、pred_label-1が必要
                    predictions[orig_idx] = pred_label - 1

    unknown_count = (predictions == unknown_label).sum()
    if logger:
        logger.info(f"Unknown predictions: {unknown_count}/{len(predictions)}")

    return predictions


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
