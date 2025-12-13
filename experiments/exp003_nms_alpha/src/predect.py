"""submission用推論スクリプト"""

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

    models = []
    for model_path in model_paths:
        model = create_model(cfg.exp.model_name, cfg.exp.num_classes, pretrained=False)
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

    # 予測（各foldの確率を累積して平均を取る）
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
