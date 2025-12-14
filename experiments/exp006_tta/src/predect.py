"""submission用推論スクリプト（ArcFace対応版）"""

import pathlib

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.utils.data
from src.datasets import create_dataloader
from src.models import create_model



@torch.no_grad()
def predict(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: str,
) -> list[int]:
    """予測を生成"""
    model.eval()
    predictions = []

    for batch in loader:
        images = batch["image"].to(device)
        outputs = model(images)
        _, preds = outputs.max(1)
        predictions.extend(preds.cpu().numpy().tolist())

    return predictions


@torch.no_grad()
def predict_proba(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: str,
) -> np.ndarray:
    """予測確率を生成"""
    model.eval()
    all_probas = []

    for batch in loader:
        images = batch["image"].to(device)
        outputs = model(images)
        probas = F.softmax(outputs, dim=1)
        all_probas.append(probas.cpu().numpy())

    return np.vstack(all_probas)


@torch.no_grad()
def extract_embeddings(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: str,
) -> torch.Tensor:
    """画像から埋め込みベクトルを抽出する。

    埋め込みベクトルは、画像の特徴を高次元空間（通常512次元）で表現したベクトルです。
    同じプレイヤーの画像は類似した埋め込みベクトルを持ち、異なるプレイヤーの画像は
    異なる埋め込みベクトルを持つように学習されています。
    """
    model.eval()
    embeddings = []

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        emb = model.get_embedding(images)
        embeddings.append(emb.cpu())

    return torch.cat(embeddings, dim=0)


def predict_with_prototypes(
    embeddings: torch.Tensor,
    prototypes: torch.Tensor,
    threshold: float = 0.5,
) -> list[int]:
    """プロトタイプとのコサイン類似度でラベルを予測する。

    Args:
        embeddings: テスト埋め込み（正規化済み）[N, embedding_dim]
        prototypes: クラスプロトタイプ（正規化済み）[num_classes, embedding_dim]
        threshold: 最小類似度閾値。最大類似度がこの値未満の場合、
                   -1（訓練データに存在しない不明プレイヤー）を予測する。

    Returns:
        list[int]: 予測ラベルのリスト（不明プレイヤーは-1）
    """
    # コサイン類似度を計算（両方とも既に正規化済み）
    similarities = F.linear(embeddings, prototypes)  # [N, num_classes]
    max_sims, max_indices = similarities.max(dim=1)

    # 最大類似度が閾値未満の場合、-1（不明プレイヤー）を予測
    predictions = []
    for sim, idx in zip(max_sims.tolist(), max_indices.tolist()):
        if sim < threshold:
            predictions.append(-1)
        else:
            predictions.append(idx)

    return predictions


def inference_main(cfg, LOGGER):
    # テストデータ読み込み
    test_df = pd.read_csv(cfg.env.input_dir / "test_meta.csv")
    LOGGER.info(f"Test samples: {len(test_df)}")

    # モデル作成と重み読み込み
    model_paths = list(cfg.env.exp_output_dir.glob("*.pth"))
    if not model_paths:
        LOGGER.error("Models not found")
        LOGGER.error("Please run train.py first!")
        raise ValueError("Models not found")

    # モデルロード
    models = []
    for model_path in model_paths:
        model = create_model(
            model_name=cfg.exp.model_name,
            num_classes=cfg.exp.num_classes,
            pretrained=False,
            img_size=cfg.exp.img_size,
            use_arcface=cfg.exp.use_arcface,
            embedding_dim=cfg.exp.embedding_dim if cfg.exp.use_arcface else 512,
            arcface_s=cfg.exp.arcface_s if cfg.exp.use_arcface else 30.0,
            arcface_m=cfg.exp.arcface_m if cfg.exp.use_arcface else 0.5,
        )
        model.load_state_dict(
            torch.load(model_path, map_location=cfg.exp.device, weights_only=True)
        )
        model.eval()
        model = model.to(cfg.exp.device)
        models.append(model)
        LOGGER.info(f"Model loaded: {model_path.name}")

    # データローダー作成
    test_side_loader = create_dataloader(
        test_df,
        cfg.env.input_dir,
        cfg.exp.img_size,
        cfg.exp.batch_size,
        cfg.exp.num_workers,
        is_train=False,
        is_test=True,
        is_predict=True,
    )

    if cfg.exp.use_arcface:
        # ArcFaceモード: プロトタイプベースの推論
        LOGGER.info("Using ArcFace prototype-based inference")
        
        # プロトタイプを読み込み（全foldの平均を使用）
        prototype_paths = list(cfg.env.exp_output_dir.glob("prototypes_*.pt"))
        if not prototype_paths:
            LOGGER.error("Prototypes not found")
            raise ValueError("Prototypes not found. Please ensure training was completed with ArcFace enabled.")
        
        all_prototypes = []
        for proto_path in prototype_paths:
            proto_data = torch.load(proto_path, map_location="cpu", weights_only=False)
            all_prototypes.append(proto_data["prototypes"])
            LOGGER.info(f"Loaded prototypes: {proto_path.name}")
        
        # 全foldのプロトタイプを平均
        avg_prototypes = torch.stack(all_prototypes).mean(dim=0)
        avg_prototypes = F.normalize(avg_prototypes, p=2, dim=1)
        LOGGER.info(f"Averaged prototypes shape: {avg_prototypes.shape}")

        # 各モデルで埋め込みを抽出して平均
        all_embeddings = []
        for i, model in enumerate(models):
            LOGGER.info(f"Extracting embeddings with model {i + 1}/{len(models)}")
            embeddings = extract_embeddings(model, test_side_loader, cfg.exp.device)
            all_embeddings.append(embeddings)

        # 埋め込みの平均を取る
        avg_embeddings = torch.stack(all_embeddings).mean(dim=0)
        # 再正規化
        avg_embeddings = F.normalize(avg_embeddings, p=2, dim=1)
        LOGGER.info(f"Average embeddings shape: {avg_embeddings.shape}")

        # プロトタイプとの類似度で予測
        preds = predict_with_prototypes(
            avg_embeddings,
            avg_prototypes,
            threshold=cfg.exp.similarity_threshold,
        )
        
        # 未知選手（-1）の数をログ
        unknown_count = sum(1 for p in preds if p == -1)
        LOGGER.info(f"Unknown players detected: {unknown_count}/{len(preds)}")
    else:
        # 従来モード: 確率ベースの予測
        all_probas = []
        for i, model in enumerate(models):
            LOGGER.info(f"Predicting with model {i + 1}/{len(models)}")
            probas_side = predict_proba(model, test_side_loader, cfg.exp.device)
            all_probas.append(probas_side)

        # 各foldの確率の平均を取る
        avg_probas = np.mean(all_probas, axis=0)

        # 最も確率の高いクラスを予測として選ぶ
        preds = np.argmax(avg_probas, axis=1).tolist()

    LOGGER.debug(f"predictions: {len(preds)}")

    # submission作成（sample_submissionに従いsideのみ）
    submission = pd.DataFrame({"label_id": preds})
    submission_path = cfg.env.exp_output_dir / "submission.csv"
    submission.to_csv(submission_path, index=False)
    LOGGER.info(f"submission saved: {submission_path}")
    # 予測分布を表示
    LOGGER.info("Prediction distribution (side):")
    LOGGER.info(pd.Series(preds).value_counts().sort_index())

    if len(submission) != len(test_df):
        raise ValueError("Submission length does not match test data length")

