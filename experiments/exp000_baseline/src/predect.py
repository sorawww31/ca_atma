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
    test_side = pd.read_csv(cfg.env.input_dir / "test_meta.csv")
    test_top = pd.read_csv(cfg.env.input_dir / "test_top_meta.csv")

    LOGGER.info(f"Test side samples: {len(test_side)}")
    LOGGER.info(f"Test top samples: {len(test_top)}")

    # モデル作成と重み読み込み
    model_paths = [
        cfg.env.exp_output_dir / f"best_model_{fold}.pth" for fold in cfg.exp.folds
    ]
    model_paths = list(cfg.env.exp_output_dir.glob("*.pth"))
    if not all(model_path.exists() for model_path in model_paths):
        LOGGER.error("Models not found")
        LOGGER.error("Please run train.py first!")
        exit(1)
    models = []
    for model_path in model_paths:
        model = create_model(cfg.exp.model_name, cfg.exp.num_classes, pretrained=False)
        model.load_state_dict(
            torch.load(model_path, map_location=cfg.exp.device, weights_only=True)
        )
        model.eval()
        model = model.to(cfg.exp.device)
        models.append(model)
        LOGGER.info(f"Model loaded: {model_path}")

    # データローダー作成
    test_side_loader = create_dataloader(
        test_side,
        cfg.exp.image_dir,
        cfg.exp.img_size,
        cfg.exp.batch_size,
        cfg.exp.num_workers,
        is_train=False,
        is_test=True,
    )
    test_top_loader = create_dataloader(
        test_top,
        cfg.exp.image_dir,
        cfg.exp.img_size,
        cfg.exp.batch_size,
        cfg.exp.num_workers,
        is_train=False,
        is_test=True,
    )

    # 予測（各foldの確率を累積して平均を取る）
    all_probas_side = []
    all_probas_top = []
    for i, model in enumerate(models):
        LOGGER.info(f"Predicting with model {i + 1}/{len(models)}")
        probas_side = predict_proba(model, test_side_loader, cfg.exp.device)
        probas_top = predict_proba(model, test_top_loader, cfg.exp.device)
        all_probas_side.append(probas_side)
        all_probas_top.append(probas_top)

    # 各foldの確率の平均を取る
    avg_probas_side = np.mean(all_probas_side, axis=0)
    avg_probas_top = np.mean(all_probas_top, axis=0)

    # 最も確率の高いクラスを予測として選ぶ
    preds_side = np.argmax(avg_probas_side, axis=1).tolist()
    preds_top = np.argmax(avg_probas_top, axis=1).tolist()

    LOGGER.debug(f"side predictions: {len(preds_side)}")
    LOGGER.debug(f"top predictions: {len(preds_top)}")

    # submission作成（sample_submissionに従いsideのみ）
    submission = pd.DataFrame({"label_id": preds_side})
    submission_path = cfg.env.exp_output_dir / "submission.csv"
    submission.to_csv(submission_path, index=False)
    LOGGER.info(f"submission saved: {submission_path}")

    # 全予測も保存
    full_submission = pd.DataFrame({"label_id": preds_side + preds_top})
    full_submission.to_csv(cfg.env.exp_output_dir / "submission_full.csv", index=False)

    # 予測分布を表示
    LOGGER.info("\nPrediction distribution (side):")
    LOGGER.info(pd.Series(preds_side).value_counts().sort_index())
