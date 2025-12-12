import os
from pathlib import Path

import lightgbm as lgbm
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def train(cfg, LOGGER) -> None:
    X, y = load_data(cfg, LOGGER)

    skf = StratifiedKFold(
        n_splits=cfg.exp.n_splits, shuffle=True, random_state=cfg.exp.seed
    )
    oof_preds = np.zeros(len(y))  # Out Of Fold Predictions
    models = []  # 学習済みモデルを保存するリスト
    fold_scores = []
    for fold, (train_index, val_index) in enumerate(skf.split(X, y)):
        X_train, X_val = X.iloc[train_index], X.iloc[val_index]
        y_train, y_val = y.iloc[train_index], y.iloc[val_index]

        val_preds, model = model_fit(cfg, LOGGER, X_train, y_train, X_val, y_val)

        # 結果を格納
        oof_preds[val_index] = val_preds
        models.append(model)

        # このFoldのスコアを表示
        fold_score = roc_auc_score(y_val, val_preds)
        fold_scores.append(fold_score)
        LOGGER.info(f"Fold {fold + 1} AUC: {fold_score:.4f}")
    LOGGER.info(f"Mean Fold scores: {np.mean(fold_scores)}")
    LOGGER.info(f"CV AUC: {roc_auc_score(y, oof_preds)}")
    return models


def load_data(cfg, LOGGER):
    LOGGER.info(f"import train.csv from: {cfg.env.input_dir}")
    train_df = pd.read_csv(
        Path(cfg.env.input_dir) / os.getenv("COMPETITION") / "train.csv"
    )

    # カテゴリカル変数を処理
    cat_cols = train_df.select_dtypes(include=["object"]).columns

    for cat_col in cat_cols:
        train_df[cat_col] = train_df[cat_col].astype("category")

    target_col = cfg.exp.target_col
    target_values = train_df[target_col].unique()
    LOGGER.info(f"target_values: {target_values}")

    drop_cols = ["id", target_col]
    feature_cols = [col for col in train_df.columns if col not in drop_cols]
    LOGGER.info(f"feature_cols: {feature_cols}")

    X = train_df[feature_cols]
    y = train_df[target_col]

    LOGGER.info(f"X.shape: {X.shape}")
    LOGGER.info(f"y.shape: {y.shape}")

    return X, y


def model_fit(cfg, LOGGER, X_train, y_train, X_val, y_val):
    if cfg.exp.use_model == "lgbm_classifier":
        lgbm_params = OmegaConf.to_container(cfg.exp.lgbm.params, resolve=True)

        callbacks = [
            lgbm.early_stopping(
                stopping_rounds=cfg.exp.lgbm.early_stopping_rounds, verbose=False
            ),
            lgbm.log_evaluation(period=100),
        ]

        model = lgbm.LGBMClassifier(**lgbm_params, random_state=cfg.exp.seed)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=callbacks,
        )
        val_preds = model.predict_proba(X_val)[:, 1]
        return val_preds, model

    else:
        raise ValueError(f"Invalid model: {cfg.exp.use_model}")
