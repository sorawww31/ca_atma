"""選手再識別の学習スクリプト（ソフトラベル・ArcFace対応版）"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data
import wandb
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from src.datasets_frame import create_frame_dataloader, load_frame_metadata
from src.datasets_player import create_dataloader, create_iou_stratified_val_dataloader
from src.mixup_arcface import LossMixup, train_one_epoch_arcface_mixup
from src.mixup_soft import SoftLabelMixup
from src.models import create_model
from src.nms import apply_nms_per_frame
from timm.utils import ModelEmaV3
from transformers import get_cosine_schedule_with_warmup


def train_one_epoch_soft(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    mixup_fn: SoftLabelMixup,
    device: str,
) -> float:
    """1エポック分の学習（ソフトラベル対応）"""
    model.train()
    total_loss = 0.0
    num_samples = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        if mixup_fn is not None:
            images, labels = mixup_fn(images, labels)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        num_samples += images.size(0)

    return total_loss / num_samples


def train_one_epoch_arcface(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str,
    model_ema: ModelEmaV3 = None,
) -> float:
    """1エポック分の学習（ArcFace対応）

    Args:
        model: ArcFaceモデル
        loader: データローダー
        criterion: 損失関数（CrossEntropyLoss）
        optimizer: オプティマイザ
        device: デバイス
        model_ema: EMAモデル（オプション）

    Returns:
        平均損失
    """
    model.train()
    total_loss = 0.0
    num_samples = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        # ArcFaceモデルはラベルを受け取ってマージン付きロジットを返す
        outputs = model(images, labels)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        # EMAを更新
        if model_ema is not None:
            model_ema.update(model)

        total_loss += loss.item() * images.size(0)
        num_samples += images.size(0)

    return total_loss / num_samples


@torch.no_grad()
def validate_arcface(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: str,
    model_ema: ModelEmaV3 = None,
) -> tuple[float, float, float]:
    """ArcFaceモデルの検証

    Args:
        model: ArcFaceモデル
        loader: データローダー
        criterion: 損失関数
        device: デバイス
        model_ema: EMAモデル（オプション、使用可能な場合はこちらで評価）

    Returns:
        (平均損失, 精度, マクロF1スコア)
    """
    eval_model = model_ema.module if model_ema is not None else model
    eval_model.eval()

    total_loss = 0.0
    correct = 0
    num_samples = 0
    all_preds = []
    all_labels = []

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        # ArcFaceモデルはラベルを渡してマージン付きロジットを取得
        outputs = eval_model(images, labels)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += (preds == labels).sum().item()
        num_samples += images.size(0)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    accuracy = correct / num_samples
    macro_f1 = f1_score(all_labels, all_preds, average="macro")

    return total_loss / num_samples, accuracy, macro_f1


@torch.no_grad()
def validate_arcface_iou_stratified(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: str,
    model_ema: ModelEmaV3 = None,
    epoch_idx: int = None,
) -> tuple[float, float, float]:
    """IoU層別検証: 6つのIoUレベルで個別にF1を計算 + 平均embeddingでも評価

    Args:
        model: ArcFaceモデル
        loader: create_iou_stratified_val_dataloaderで作成したローダー
        criterion: 損失関数
        device: デバイス
        model_ema: EMAモデル（オプション）

    Returns:
        (平均損失, 精度, 平均F1スコア)
    """
    eval_model = model_ema.module if model_ema is not None else model
    eval_model.eval()

    # IoUレベル名
    IOU_LEVEL_NAMES = ["iou_1.0", "iou_0.9", "iou_0.8", "iou_0.7", "iou_0.6", "iou_0.5"]
    NUM_IOU_LEVELS = 6

    total_loss = 0.0
    num_samples = 0

    # 各IoUレベルごとの予測を蓄積
    all_preds_per_iou = [[] for _ in range(NUM_IOU_LEVELS)]
    all_labels = []

    # 平均embedding用
    avg_preds = []

    for batch in loader:
        # images: [B, 6, C, H, W]
        images = batch["images"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        B, num_crops, C, H, W = images.shape

        # 全クロップをフラットにして推論
        images_flat = images.view(B * num_crops, C, H, W)

        # embeddingを取得
        embeddings = eval_model.get_embedding(images_flat)

        # reshapeして [B, 6, dim]
        embeddings = embeddings.view(B, num_crops, -1)

        # 各IoUレベルで個別に予測
        for iou_idx in range(NUM_IOU_LEVELS):
            iou_embeddings = embeddings[:, iou_idx, :]  # [B, dim]
            outputs = eval_model.arcface(iou_embeddings, labels)
            _, preds = outputs.max(1)
            all_preds_per_iou[iou_idx].extend(preds.cpu().numpy())

        # 平均embeddingで予測
        avg_embeddings = embeddings.mean(dim=1)  # [B, dim]
        outputs = eval_model.arcface(avg_embeddings, labels)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * B
        _, preds = outputs.max(1)
        avg_preds.extend(preds.cpu().numpy())
        num_samples += B

        all_labels.extend(labels.cpu().numpy())

    # F1スコアを計算
    # 平均embedding
    avg_f1 = f1_score(all_labels, avg_preds, average="macro")

    # 各IoUレベル
    iou_f1_scores = {}
    for iou_idx, name in enumerate(IOU_LEVEL_NAMES):
        iou_f1 = f1_score(all_labels, all_preds_per_iou[iou_idx], average="macro")
        iou_f1_scores[name] = iou_f1

    # LOGGERで7つのF1を出力
    # LOGGERで7つのF1を出力
    f1_str = f"[Epoch {epoch_idx}] F1: avg={avg_f1:.4f}"
    for name in IOU_LEVEL_NAMES:
        f1_str += f", {name}={iou_f1_scores[name]:.4f}"

    # 精度（平均embeddingベース）
    correct = sum(1 for pred, label in zip(avg_preds, all_labels) if pred == label)
    accuracy = correct / num_samples

    return total_loss / num_samples, accuracy, avg_f1, f1_str


@torch.no_grad()
def compute_prototypes(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    num_classes: int,
    device: str,
    model_ema: ModelEmaV3 = None,
) -> dict:
    """訓練データからクラスプロトタイプ（平均埋め込み）を計算する

    プロトタイプとは、各クラスの代表的な特徴ベクトルのことです。
    具体的には、同じクラスに属する全ての埋め込みベクトルの平均を取り、
    正規化したものがプロトタイプになります。

    Args:
        model: ArcFaceモデル
        loader: データローダー
        num_classes: クラス数
        device: デバイス
        model_ema: EMAモデル（オプション）

    Returns:
        以下を含む辞書:
        - prototypes: [num_classes, embedding_dim] クラス重心のテンソル
        - all_embeddings: [N, embedding_dim] 全埋め込みのテンソル
        - all_labels: [N] 全ラベルのテンソル
    """

    eval_model = model_ema.module if model_ema is not None else model
    eval_model.eval()

    all_embeddings = []
    all_labels = []

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"]

        # 埋め込みを抽出
        embeddings = eval_model.get_embedding(images)
        all_embeddings.append(embeddings.cpu())
        all_labels.append(labels)

    all_embeddings = torch.cat(all_embeddings, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    # クラスプロトタイプを計算（クラスごとの埋め込みの平均）
    embedding_dim = all_embeddings.shape[1]
    prototypes = torch.zeros(num_classes, embedding_dim)

    for c in range(num_classes):
        mask = all_labels == c
        if mask.sum() > 0:
            class_embeddings = all_embeddings[mask]
            # 平均を正規化して単位ベクトルプロトタイプを取得
            prototype = class_embeddings.mean(dim=0)
            prototypes[c] = F.normalize(prototype, p=2, dim=0)

    return {
        "prototypes": prototypes,
        "all_embeddings": all_embeddings,
        "all_labels": all_labels,
    }


@torch.no_grad()
def compute_oof_predictions(
    model: nn.Module,
    val_loader: torch.utils.data.DataLoader,
    prototypes: torch.Tensor,
    device: str,
    model_ema: ModelEmaV3 = None,
    use_multi_crop: bool = False,
) -> dict:
    """検証データのOOF予測（類似度）を計算する。

    クラス別閾値最適化のために、検証データの埋め込みを抽出し、
    プロトタイプとのコサイン類似度を計算して保存する。

    Args:
        model: ArcFaceモデル
        val_loader: 検証データローダー
        prototypes: [num_classes, embedding_dim] クラスプロトタイプ
        device: デバイス
        model_ema: EMAモデル（オプション）
        use_multi_crop: IoU層別マルチクロップを使用するか

    Returns:
        以下を含む辞書:
        - similarities: [N_val, num_classes] 類似度行列
        - labels: [N_val] 正解ラベル
    """
    eval_model = model_ema.module if model_ema is not None else model
    eval_model.eval()

    all_embeddings = []
    all_labels = []

    for batch in val_loader:
        if use_multi_crop:
            # IoU層別ローダー: images [B, 6, C, H, W], labels [B]
            images = batch["images"].to(device, non_blocking=True)
            labels = batch["labels"]
            B, num_crops, C, H, W = images.shape

            # 全クロップをフラットにして推論
            images_flat = images.view(B * num_crops, C, H, W)
            embeddings = eval_model.get_embedding(images_flat)

            # 6クロップの平均embedding [B * 6, dim] -> [B, 6, dim] -> [B, dim]
            embeddings = embeddings.view(B, num_crops, -1).mean(dim=1)
        else:
            # 通常のPlayerDataset: image [B, C, H, W], label [B]
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["label"]
            embeddings = eval_model.get_embedding(images)

        all_embeddings.append(embeddings.cpu())
        all_labels.append(labels)

    all_embeddings = torch.cat(all_embeddings, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    # 埋め込みを正規化
    all_embeddings = F.normalize(all_embeddings, p=2, dim=1)
    prototypes_norm = F.normalize(prototypes, p=2, dim=1)

    # コサイン類似度を計算
    similarities = F.linear(all_embeddings, prototypes_norm)

    return {
        "similarities": similarities.numpy(),
        "labels": all_labels.numpy(),
    }


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: str,
) -> tuple[float, float, float]:
    """モデルの検証（ハードラベル使用）"""
    model.eval()
    total_loss = 0.0
    correct = 0
    num_samples = 0
    all_preds = []
    all_labels = []

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += (preds == labels).sum().item()
        num_samples += images.size(0)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    accuracy = correct / num_samples
    macro_f1 = f1_score(all_labels, all_preds, average="macro")

    return total_loss / num_samples, accuracy, macro_f1


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """
    乱数シードを設定する

    Args:
        seed: シード値（デフォルト: 42）
        deterministic: 決定的モードを有効にするか（再現性重視、若干遅くなる）
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    if deterministic:
        # cuDNNの決定的モードを有効化
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # cuBLAS (CUDA >= 10.2) の決定的動作に必要
        # PyTorch 1.8+の決定的アルゴリズム設定
        torch.use_deterministic_algorithms(True, warn_only=True)


def get_frame_key(row: pd.Series) -> str:
    """フレームを一意に識別するキーを生成"""
    return f"{row['quarter']}__{row['angle']}__{row['session']:02d}__{row['frame']:02d}"


def train_main(cfg, LOGGER):
    # シード設定
    set_seed(cfg.exp.seed)

    # データ読み込み
    train_df = pd.read_csv(cfg.env.input_dir / "train_meta.csv")
    LOGGER.info(f"Train samples: {len(train_df)}")
    train_df = apply_nms_per_frame(train_df, iou_thr=cfg.exp.nms_iou_thr)
    LOGGER.info(f"Train samples after NMS: {len(train_df)}")

    # フレームベースデータセットのメタデータ読み込み
    if cfg.exp.use_frame_dataset:
        frame_metadata = load_frame_metadata(cfg.exp.frame_metadata_path)
        LOGGER.info(f"Loaded frame metadata: {len(frame_metadata)} frames")
        # DataFrameにframe_keyを追加
        train_df["frame_key"] = train_df.apply(get_frame_key, axis=1)

    # quarterでグループ分割（データリーケージ防止のためゲーム単位で分割）
    train_df["group"] = train_df["quarter"]
    sgkf = StratifiedGroupKFold(
        n_splits=cfg.exp.n_splits, shuffle=True, random_state=cfg.exp.seed
    )

    for fold, (train_idx, val_idx) in enumerate(
        sgkf.split(train_df, train_df["label_id"], train_df["group"])
    ):
        if fold not in cfg.exp.folds:
            continue

        train_data = train_df.iloc[train_idx]
        val_data = train_df.iloc[val_idx]

        # train_main関数内のループにて
        train_labels_set = set(train_data["label_id"].unique())
        val_labels_set = set(val_data["label_id"].unique())

        # 検証データの選手が、ちゃんと学習データに含まれているか確認
        unseen_players = val_labels_set - train_labels_set
        if unseen_players:
            LOGGER.warning(
                f"注意: 学習データに含まれない選手が検証データに {len(unseen_players)} 人います。"
            )
        LOGGER.info(
            f"[Fold {fold + 1}] Train: {len(train_data)}, Validation: {len(val_data)}"
        )
        LOGGER.info(f"Validation quarters: {val_data['quarter'].unique()}")

        # データローダー作成
        if cfg.exp.use_frame_dataset:
            # 訓練: フレームベースのソフトラベルデータセット
            train_frame_keys = set(train_data["frame_key"].unique())
            train_metadata = {
                k: v for k, v in frame_metadata.items() if k in train_frame_keys
            }
            LOGGER.info(f"Train frames: {len(train_metadata)}")

            train_loader = create_frame_dataloader(
                metadata_dict=train_metadata,
                crop_dir=cfg.exp.frame_crop_dir,
                img_size=cfg.exp.img_size,
                num_classes=cfg.exp.num_classes,
                batch_size=cfg.exp.batch_size,
                num_workers=cfg.exp.num_workers,
                is_train=True,
                min_visibility=cfg.exp.min_visibility,
                min_main_visibility=cfg.exp.min_main_visibility,
                max_retry=cfg.exp.max_retry,
                use_hard_label=cfg.exp.use_arcface,  # ArcFace使用時はハードラベル
                seed=cfg.exp.seed,
            )
        else:
            # 従来のPlayerDataset
            crop_dir = cfg.exp.crop_dir / "train" if cfg.exp.use_crops else None
            train_loader = create_dataloader(
                train_data,
                cfg.exp.image_dir,
                cfg.exp.img_size,
                cfg.exp.batch_size,
                cfg.exp.num_workers,
                is_train=True,
                crop_dir=crop_dir,
                seed=cfg.exp.seed,
            )

        # 検証データローダー作成
        if cfg.exp.use_multi_crop_val:
            # IoU層別クロップ検証（テストデータとの乖離を減らす）
            # 検証用のframe_keyを抽出
            val_frame_keys = set(val_data["frame_key"].unique())
            val_metadata = {
                k: v for k, v in frame_metadata.items() if k in val_frame_keys
            }
            LOGGER.info(f"Validation frames: {len(val_metadata)}")

            val_loader = create_iou_stratified_val_dataloader(
                metadata_dict=val_metadata,
                crop_dir=cfg.exp.frame_crop_dir,
                img_size=cfg.exp.img_size,
                batch_size=cfg.exp.batch_size,
                num_workers=cfg.exp.num_workers,
                seed=cfg.exp.seed,
            )
            LOGGER.info(
                "Using IoU-stratified validation: 6 IoU levels (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)"
            )
        else:
            # 従来のPlayerDataset
            crop_dir = cfg.exp.crop_dir / "train" if cfg.exp.use_crops else None
            val_loader = create_dataloader(
                val_data,
                cfg.exp.image_dir,
                cfg.exp.img_size,
                cfg.exp.batch_size,
                cfg.exp.num_workers,
                is_train=False,
                crop_dir=crop_dir,
                seed=cfg.exp.seed,
            )

        # モデル作成
        model = create_model(
            model_name=cfg.exp.model_name,
            num_classes=cfg.exp.num_classes,
            pretrained=cfg.exp.pretrained,
            img_size=cfg.exp.img_size,
            use_arcface=cfg.exp.use_arcface,
            embedding_dim=cfg.exp.embedding_dim,
            arcface_s=cfg.exp.arcface_s,
            arcface_m=cfg.exp.arcface_m,
            gem_p=cfg.exp.gem_p,
        )
        model = model.to(cfg.exp.device)
        LOGGER.info(
            f"Using model: {cfg.exp.model_name}, ArcFace: {cfg.exp.use_arcface}"
        )

        # EMAモデル作成（ArcFace使用時のみ）
        model_ema = None
        if cfg.exp.use_arcface and cfg.exp.use_ema:
            model_ema = ModelEmaV3(
                model,
                decay=cfg.exp.ema_decay,
                device=cfg.exp.device,
            )
            LOGGER.info(f"EMA enabled with decay: {cfg.exp.ema_decay}")

        # 損失関数とオプティマイザ
        if cfg.exp.use_arcface:
            # ArcFace用: CrossEntropyLoss
            criterion = nn.CrossEntropyLoss()
            # Loss Mixup/CutMix（ArcFace対応）
            if cfg.exp.mix_prob > 0 and (
                cfg.exp.mixup_alpha > 0 or cfg.exp.cutmix_alpha > 0
            ):
                mixup_fn = LossMixup(
                    mixup_alpha=cfg.exp.mixup_alpha,
                    cutmix_alpha=cfg.exp.cutmix_alpha,
                    prob=cfg.exp.mix_prob,
                    switch_prob=cfg.exp.switch_prob,
                )
                LOGGER.info(
                    "Loss Mixup/CutMix enabled: mixup_alpha=%s, cutmix_alpha=%s, prob=%s, switch_prob=%s",
                    cfg.exp.mixup_alpha,
                    cfg.exp.cutmix_alpha,
                    cfg.exp.mix_prob,
                    cfg.exp.switch_prob,
                )
            else:
                mixup_fn = None
        elif cfg.exp.use_frame_dataset:
            # ソフトラベル用: BCEWithLogitsLoss
            criterion = nn.BCEWithLogitsLoss()
            mixup_fn = SoftLabelMixup(
                mixup_alpha=cfg.exp.mixup_alpha,
                cutmix_alpha=cfg.exp.cutmix_alpha,
                prob=cfg.exp.mix_prob,
                switch_prob=0.5,
            )
        else:
            # 従来のハードラベル用
            from timm.data.mixup import Mixup
            from timm.loss import SoftTargetCrossEntropy

            criterion = SoftTargetCrossEntropy()
            mixup_fn = Mixup(
                mixup_alpha=cfg.exp.mixup_alpha,
                cutmix_alpha=cfg.exp.cutmix_alpha,
                label_smoothing=0.1,
                prob=cfg.exp.mix_prob,
                num_classes=cfg.exp.num_classes,
            )

        val_criterion = nn.CrossEntropyLoss()

        optimizer, scheduler = get_optimizer(
            model,
            cfg.exp.optimizer,
            cfg.exp.scheduler,
            cfg.exp.lr,
            cfg.exp.weight_decay,
            cfg.exp.epochs,
            cfg.exp.num_warmup_steps,
        )

        # 学習ループ
        best_acc = 0.0
        best_f1 = 0.0
        best_model_state = None
        best_model_ema_state = None
        best_epoch = 0

        # AMP用GradScaler
        scaler = torch.amp.GradScaler("cuda")

        for epoch in range(cfg.exp.epochs):
            f1_str = None
            if cfg.exp.use_arcface:
                # ArcFace訓練（Loss Mixup対応 + AMP）
                train_loss = train_one_epoch_arcface_mixup(
                    model,
                    train_loader,
                    criterion,
                    optimizer,
                    mixup_fn,
                    cfg.exp.device,
                    model_ema,
                    scaler,
                )
                if cfg.exp.use_multi_crop_val:
                    val_loss, val_acc, val_f1, f1_str = validate_arcface_iou_stratified(
                        model,
                        val_loader,
                        val_criterion,
                        cfg.exp.device,
                        model_ema,
                        epoch,
                    )
                else:
                    val_loss, val_acc, val_f1 = validate_arcface(
                        model, val_loader, val_criterion, cfg.exp.device, model_ema
                    )
            else:
                # ソフトラベル/従来の訓練
                train_loss = train_one_epoch_soft(
                    model, train_loader, criterion, optimizer, mixup_fn, cfg.exp.device
                )
                val_loss, val_acc, val_f1 = validate(
                    model, val_loader, val_criterion, cfg.exp.device
                )
            scheduler.step()

            wandb_log = {
                "val_acc": val_acc,
                "val_f1": val_f1,
                "val_loss": val_loss,
                "train_loss": train_loss,
                "lr": optimizer.param_groups[0]["lr"],
            }
            wandb.log(wandb_log)
            LOGGER.info(
                f"[Epoch {epoch}] Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}"
            )
            if f1_str is not None:
                LOGGER.info(f1_str)

            if val_f1 > best_f1:
                best_acc = val_acc
                best_f1 = val_f1
                best_model_state = {
                    k: v.cpu().clone() for k, v in model.state_dict().items()
                }
                if model_ema is not None:
                    best_model_ema_state = {
                        k: v.cpu().clone()
                        for k, v in model_ema.module.state_dict().items()
                    }
                best_epoch = epoch

        # ベストモデルの保存
        model_save_path = cfg.env.exp_output_dir / f"{cfg.exp.model_name}_{fold}.pth"
        torch.save(best_model_state, model_save_path)
        LOGGER.info(
            f"[Fold {fold + 1} Epoch {best_epoch}] Best model saved! Acc: {best_acc:.4f}, F1: {best_f1:.4f}"
        )

        # ArcFaceモードの場合、プロトタイプを計算して保存
        if cfg.exp.use_arcface:
            LOGGER.info("Computing prototypes from training data...")

            # ベストモデルを読み込み
            model.load_state_dict(best_model_state)

            # 全訓練データ用のデータローダーを作成（拡張なし）
            crop_dir = cfg.exp.crop_dir / "train" if cfg.exp.use_crops else None
            full_train_loader = create_dataloader(
                train_df,  # 全訓練データ
                cfg.exp.image_dir,
                cfg.exp.img_size,
                cfg.exp.batch_size,
                cfg.exp.num_workers,
                is_train=False,  # 拡張なし
                crop_dir=crop_dir,
                seed=cfg.exp.seed,
            )

            # プロトタイプを計算
            prototype_data = compute_prototypes(
                model,
                full_train_loader,
                cfg.exp.num_classes,
                cfg.exp.device,
                model_ema=None,  # ベストモデルに既に読み込み済み
            )

            # プロトタイプを保存
            prototype_path = cfg.env.exp_output_dir / f"prototypes_{fold}.pt"
            torch.save(prototype_data, prototype_path)
            LOGGER.info(f"Prototypes saved: {prototype_path}")
            LOGGER.info(f"Prototype shape: {prototype_data['prototypes'].shape}")

            # OOF予測を計算（クラス別閾値最適化用）
            LOGGER.info("Computing OOF predictions for threshold optimization...")
            oof_data = compute_oof_predictions(
                model,
                val_loader,
                prototype_data["prototypes"],
                cfg.exp.device,
                model_ema=None,  # ベストモデルに既に読み込み済み
                use_multi_crop=cfg.exp.use_multi_crop_val,
            )

            # OOF予測を保存
            oof_path = cfg.env.exp_output_dir / f"oof_fold_{fold}.pt"
            torch.save(oof_data, oof_path)
            LOGGER.info(f"OOF predictions saved: {oof_path}")
            LOGGER.info(f"OOF similarities shape: {oof_data['similarities'].shape}")

        LOGGER.info(
            f"[Fold {fold + 1}] Training completed. Best accuracy: {best_acc:.4f}, Best F1: {best_f1:.4f}"
        )


def get_optimizer(
    model, optimizer_name, scheduler_name, lr, weight_decay, epochs, num_warmup_steps=0
):
    if optimizer_name == "AdamW":
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
    elif optimizer_name == "Adam":
        optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
    else:
        raise ValueError(f"Invalid optimizer name: {optimizer_name}")

    if scheduler_name == "CosineAnnealingLR":
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=epochs
        )
    else:
        raise ValueError(f"Invalid scheduler name: {scheduler_name}")
    return optimizer, scheduler
