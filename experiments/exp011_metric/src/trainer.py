"""訓練パイプライン管理クラス

train.pyから抽出した訓練/検証/プロトタイプ計算ロジック。
"""

import random

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from src.datasets_frame import create_frame_dataloader, load_frame_metadata
from src.datasets_player import (
    create_dataloader,
    create_preprocessed_iou_val_dataloader,
)
from src.mixup_arcface import (
    LossMixup,
    train_one_epoch_arcface_mixup,
    train_one_epoch_arcface_mixup_with_sam,
)
from src.models import create_model
from src.nms import apply_nms_per_frame
from src.utils import (
    get_frame_key,
    get_optimizer,
    set_seed,
)
from timm.utils import ModelEmaV3

import wandb


class Trainer:
    """訓練パイプラインを管理するクラス"""

    IOU_LEVEL_NAMES = ["iou_1.0", "iou_0.9", "iou_0.8", "iou_0.7", "iou_0.6", "iou_0.5"]
    NUM_IOU_LEVELS = 6

    def __init__(self, cfg, logger):
        self.cfg = cfg
        self.logger = logger
        self.device = cfg.exp.device

    def run(self):
        """訓練メインループ"""
        set_seed(self.cfg.exp.seed)

        # データ読み込み
        train_df = pd.read_csv(self.cfg.env.input_dir / "train_meta.csv")
        self.logger.info(f"Train samples: {len(train_df)}")
        train_df = apply_nms_per_frame(train_df, iou_thr=self.cfg.exp.nms_iou_thr)
        self.logger.info(f"Train samples after NMS: {len(train_df)}")

        # フレームメタデータ
        if self.cfg.exp.use_frame_dataset:
            self.frame_metadata = load_frame_metadata(self.cfg.exp.frame_metadata_path)
            self.logger.info(
                f"Loaded frame metadata: {len(self.frame_metadata)} frames"
            )
            train_df["frame_key"] = train_df.apply(get_frame_key, axis=1)

        # Cross-validation
        train_df["group"] = train_df["quarter"]
        sgkf = StratifiedGroupKFold(
            n_splits=self.cfg.exp.n_splits, shuffle=True, random_state=self.cfg.exp.seed
        )

        # 各Foldのスコアを収集
        fold_results = []

        for fold, (train_idx, val_idx) in enumerate(
            sgkf.split(train_df, train_df["label_id"], train_df["group"])
        ):
            if fold not in self.cfg.exp.folds:
                continue

            fold_acc, fold_f1 = self._train_fold(train_df, train_idx, val_idx, fold)
            fold_results.append({"fold": fold, "acc": fold_acc, "f1": fold_f1})

        # Custom folds (6, 7) for TTA/post-processing evaluation
        for fold in self.cfg.exp.folds:
            if fold < 5:
                continue
            train_idx, val_idx = self._get_custom_fold_splits(train_df, fold)
            fold_acc, fold_f1 = self._train_fold(train_df, train_idx, val_idx, fold)
            fold_results.append({"fold": fold, "acc": fold_acc, "f1": fold_f1})
            # Comprehensive post-processing evaluation
            self._evaluate_postprocess_comprehensive(
                fold, train_df.iloc[train_idx], train_df.iloc[val_idx]
            )

        self._output_train_summary(fold_results)

    def _train_fold(self, train_df, train_idx, val_idx, fold):
        """単一foldの訓練

        Returns:
            tuple: (best_acc, best_f1) - このFoldのベストスコア
        """
        train_data = train_df.iloc[train_idx]
        val_data = train_df.iloc[val_idx]

        self._log_fold_info(train_data, val_data, fold)

        # データローダー
        train_loader = self._create_train_loader(train_data)
        val_loader = self._create_val_loader(val_data)

        # モデル
        model = self._create_model()
        model_ema = self._create_ema(model)

        # 損失・オプティマイザ
        criterion = nn.CrossEntropyLoss(label_smoothing=self.cfg.exp.label_smoothing)
        mixup_fn = self._create_mixup()
        optimizer, scheduler = get_optimizer(
            model,
            self.cfg.exp.optimizer,
            self.cfg.exp.scheduler,
            self.cfg.exp.lr,
            self.cfg.exp.weight_decay,
            self.cfg.exp.epochs,
            self.cfg.exp.num_warmup_steps,
            self.cfg.exp.use_sam,
            self.cfg.exp.sam_rho,
            self.cfg.exp.sam_adaptive,
        )

        # 訓練ループ
        best_f1 = 0.0
        best_acc = 0.0
        best_model_state = None
        best_epoch = 0
        best_preds = None
        best_labels = None
        scaler = torch.amp.GradScaler("cuda")

        for epoch in range(self.cfg.exp.epochs):
            if self.cfg.exp.use_sam:
                train_loss = train_one_epoch_arcface_mixup_with_sam(
                    model,
                    train_loader,
                    criterion,
                    optimizer,
                    mixup_fn,
                    self.device,
                    model_ema,
                    scaler,
                )
            else:
                train_loss = train_one_epoch_arcface_mixup(
                    model,
                    train_loader,
                    criterion,
                    optimizer,
                    mixup_fn,
                    self.device,
                    model_ema,
                    scaler,
                )
            val_loss, val_acc, val_f1, f1_str, all_preds, all_labels = (
                self._validate_iou_stratified(
                    model,
                    val_loader,
                    criterion,
                    model_ema,
                    epoch,
                )
            )
            scheduler.step()

            self._log_epoch(
                epoch, train_loss, val_loss, val_acc, val_f1, f1_str, optimizer
            )

            if val_f1 > best_f1:
                best_f1 = val_f1
                best_acc = val_acc
                best_model_state = {
                    k: v.cpu().clone() for k, v in model.state_dict().items()
                }
                best_epoch = epoch
                best_preds = all_preds
                best_labels = all_labels

        # エラー分析（通常のFold 0-4のみ）
        if fold < 5:
            self._log_per_label_error_analysis(best_preds, best_labels, fold)

        # 保存
        self._save_model(best_model_state, fold, best_acc, best_f1, best_epoch)
        model.load_state_dict(best_model_state)
        self._save_prototypes(model, train_df, fold)
        self._save_oof(model, val_loader, fold)

        self.logger.info(
            f"[Fold {fold + 1}] Training completed. Best accuracy: {best_acc:.4f}, Best F1: {best_f1:.4f}"
        )

        return best_acc, best_f1

    def _log_fold_info(self, train_data, val_data, fold):
        """Fold情報をログ"""
        train_labels = set(train_data["label_id"].unique())
        val_labels = set(val_data["label_id"].unique())
        all_labels = set(range(self.cfg.exp.num_classes))

        unseen = val_labels - train_labels
        missing_in_train = all_labels - train_labels

        if missing_in_train:
            self.logger.warning(
                f"[Fold {fold + 1}] 訓練データに欠損ラベル: {sorted(missing_in_train)}。"
                f"これらはゼロプロトタイプとして扱われます。"
            )
        if unseen:
            self.logger.warning(
                f"[Fold {fold + 1}] 検証データの未見ラベル: {sorted(unseen)}。"
                f"後処理で -1 に分類されるべきです。"
            )

        self.logger.info(
            f"[Fold {fold + 1}] Train: {len(train_data)}, Validation: {len(val_data)}"
        )
        self.logger.info(f"Validation quarters: {val_data['quarter'].unique()}")

    def _get_custom_fold_splits(self, train_df, fold):
        """Custom fold splits for TTA/post-processing evaluation.

        Fold 6: Q1 as validation, Q2 for training
        Fold 7: Q2 as validation, Q1 for training
        """
        if fold == 5:
            val_mask = train_df["quarter"].str.startswith("Q1")
            train_mask = train_df["quarter"].str.startswith("Q2")
        elif fold == 6:
            val_mask = train_df["quarter"].str.startswith("Q2")
            train_mask = train_df["quarter"].str.startswith("Q1")
        else:
            raise ValueError(f"Custom fold {fold} is not supported")

        train_idx = train_df.index[train_mask].tolist()
        val_idx = train_df.index[val_mask].tolist()
        return train_idx, val_idx

    def _evaluate_postprocess_comprehensive(self, fold, train_data, val_data):
        """カスタムFold (5, 6) の包括的評価

        1. 未見ラベル（訓練に存在せず検証に存在）を特定
        2. 見たラベルのみで閾値を最適化（データリーク防止）
        3. 全データに閾値を適用し、未見ラベル → -1 を検証
        4. 全ラベル（-1 から num_classes-1）のマクロF1を計算
        """
        import numpy as np
        from sklearn.metrics import f1_score as sklearn_f1_score
        from src.postprocess import (
            apply_class_thresholds,
            validate_spatial_consistency,
        )

        oof_path = self.cfg.env.exp_output_dir / f"oof_fold_{fold}.pt"
        oof_data = torch.load(oof_path, map_location="cpu", weights_only=False)

        similarities = oof_data["similarities"]
        labels = oof_data["labels"]
        valid_mask = oof_data.get("valid_mask", None)
        unknown_label = self.cfg.exp.unknown_label

        # 訓練/検証ラベルの特定
        train_labels = set(train_data["label_id"].unique())
        val_labels = set(val_data["label_id"].unique())
        unseen_labels = val_labels - train_labels

        self.logger.info("=" * 70)
        self.logger.info(f"[Fold {fold + 1}] Post-processing Comprehensive Evaluation")
        self.logger.info(f"Train labels ({len(train_labels)}): {sorted(train_labels)}")
        self.logger.info(f"Val labels ({len(val_labels)}): {sorted(val_labels)}")
        self.logger.info(f"Unseen labels: {sorted(unseen_labels)}")

        # valid_maskがない場合は訓練ラベルから作成（後方互換性）
        if valid_mask is None:
            valid_mask = np.array(
                [i in train_labels for i in range(self.cfg.exp.num_classes)]
            )
            self.logger.info("valid_mask not found in OOF, computing from train_labels")

        self.logger.info(
            f"Valid prototype classes: {valid_mask.sum()}/{len(valid_mask)}"
        )

        # Step 1: 見たサンプル（訓練ラベルのサンプル）のみで閾値を最適化
        seen_sample_mask = np.array([l in train_labels for l in labels])

        if self.cfg.exp.per_class_thresholds is not None:
            # 事前定義の閾値を使用
            thresholds = np.array(self.cfg.exp.per_class_thresholds)
        else:
            # OOFデータから閾値を最適化
            from src.postprocess import find_optimal_thresholds_per_class

            seen_similarities = similarities[seen_sample_mask]
            seen_labels_array = labels[seen_sample_mask]

            thresholds = find_optimal_thresholds_per_class(
                seen_similarities,
                seen_labels_array,
                self.cfg.exp.num_classes,
                steps=self.cfg.exp.threshold_search_steps,
                fixed_thresholds=self.cfg.exp.fixed_thresholds,
            )

        # 未見クラスの閾値を1.0に設定（常に-1になる）
        if unseen_labels:
            for ul in unseen_labels:
                thresholds[ul] = 1.0

        self.logger.info(f"Optimized thresholds: {thresholds}")

        # Step 2: 全データに閾値を適用
        preds = apply_class_thresholds(similarities, thresholds, unknown_label)

        # 空間検証（オプション）
        if self.cfg.exp.use_spatial_validation:
            preds = validate_spatial_consistency(
                preds,
                similarities,
                val_data.reset_index(drop=True),
                distance_threshold=self.cfg.exp.spatial_distance_threshold,
                unknown_label=unknown_label,
            )

        # Step 3: 未見ラベル → -1 の正解率を計算
        self.logger.info("-" * 40)
        self.logger.info("Unseen label detection:")
        total_unseen_correct = 0
        total_unseen_count = 0
        for ul in sorted(unseen_labels):
            mask = labels == ul
            correct = (preds[mask] == unknown_label).sum()
            total = mask.sum()
            total_unseen_correct += correct
            total_unseen_count += total
            pct = 100 * correct / total if total > 0 else 0
            self.logger.info(
                f"  label_id={ul}: {correct}/{total} correctly → -1 ({pct:.1f}%)"
            )

        if total_unseen_count > 0:
            overall_unseen_pct = 100 * total_unseen_correct / total_unseen_count
            self.logger.info(
                f"  Total unseen: {total_unseen_correct}/{total_unseen_count} ({overall_unseen_pct:.1f}%)"
            )

        # Step 4: マクロF1計算（-1含む）
        # Ground truth: 未見ラベルは-1であるべき
        gt_with_unknown = labels.copy()
        for ul in unseen_labels:
            gt_with_unknown[labels == ul] = unknown_label

        all_labels_list = list(range(-1, self.cfg.exp.num_classes))
        macro_f1 = sklearn_f1_score(
            gt_with_unknown, preds, average="macro", labels=all_labels_list
        )

        # 見たラベルのみのF1も計算
        seen_gt = gt_with_unknown[seen_sample_mask]
        seen_preds = preds[seen_sample_mask]
        seen_f1 = sklearn_f1_score(
            seen_gt, seen_preds, average="macro", labels=all_labels_list
        )

        self.logger.info("-" * 40)
        self.logger.info(
            f"Overall Macro F1 (labels -1 to {self.cfg.exp.num_classes - 1}): {macro_f1:.4f}"
        )
        self.logger.info(f"Seen labels Macro F1: {seen_f1:.4f}")
        self.logger.info(
            f"Unknown predictions: {(preds == unknown_label).sum()}/{len(preds)}"
        )
        self.logger.info("=" * 70)

        # Post-processing後のエラー分析（-1も含む）
        self._log_per_label_error_analysis_with_unknown(preds, gt_with_unknown, fold)

    def _log_per_label_error_analysis(self, preds, labels, fold):
        """Per-Label エラー分析をログ出力"""
        import numpy as np

        preds = np.array(preds)
        labels = np.array(labels)

        self.logger.info(f"\n[Fold {fold + 1}] Per-Label Error Analysis:")
        self.logger.info("-" * 80)
        self.logger.info(
            f"{'Label':>6} | {'n_true':>8} | {'n_pred':>8} | {'n_correct':>10} | {'Precision':>10} | {'Recall':>10}"
        )
        self.logger.info("-" * 80)

        for label_id in range(self.cfg.exp.num_classes):
            n_true = (labels == label_id).sum()
            n_pred = (preds == label_id).sum()
            n_correct = ((preds == label_id) & (labels == label_id)).sum()

            precision = n_correct / n_pred if n_pred > 0 else 0.0
            recall = n_correct / n_true if n_true > 0 else 0.0

            self.logger.info(
                f"{label_id:>6} | {n_true:>8} | {n_pred:>8} | {n_correct:>10} | {precision:>10.4f} | {recall:>10.4f}"
            )

        self.logger.info("-" * 80)

    def _log_per_label_error_analysis_with_unknown(self, preds, labels, fold):
        """Per-Label エラー分析をログ出力（-1を含む）"""
        import numpy as np

        preds = np.array(preds)
        labels = np.array(labels)

        self.logger.info(
            f"\n[Fold {fold + 1}] Per-Label Error Analysis (Post-processing):"
        )
        self.logger.info("-" * 80)
        self.logger.info(
            f"{'Label':>6} | {'n_true':>8} | {'n_pred':>8} | {'n_correct':>10} | {'Precision':>10} | {'Recall':>10}"
        )
        self.logger.info("-" * 80)

        # -1 (unknown) から始める
        for label_id in range(-1, self.cfg.exp.num_classes):
            n_true = (labels == label_id).sum()
            n_pred = (preds == label_id).sum()
            n_correct = ((preds == label_id) & (labels == label_id)).sum()

            precision = n_correct / n_pred if n_pred > 0 else 0.0
            recall = n_correct / n_true if n_true > 0 else 0.0

            self.logger.info(
                f"{label_id:>6} | {n_true:>8} | {n_pred:>8} | {n_correct:>10} | {precision:>10.4f} | {recall:>10.4f}"
            )

        self.logger.info("-" * 80)

    def _create_train_loader(self, train_data):
        """訓練ローダー作成"""
        train_frame_keys = set(train_data["frame_key"].unique())
        train_metadata = {
            k: v for k, v in self.frame_metadata.items() if k in train_frame_keys
        }
        self.logger.info(f"Train frames: {len(train_metadata)}")
        dataloader, _ = create_frame_dataloader(
            metadata_dict=train_metadata,
            crop_dir=self.cfg.exp.frame_crop_dir,
            img_size=self.cfg.exp.img_size,
            num_classes=self.cfg.exp.num_classes,
            batch_size=self.cfg.exp.batch_size,
            num_workers=self.cfg.exp.num_workers,
            is_train=True,
            min_visibility=self.cfg.exp.min_visibility,
            min_main_visibility=self.cfg.exp.min_main_visibility,
            max_retry=self.cfg.exp.max_retry,
            use_hard_label=self.cfg.exp.use_arcface,
            seed=self.cfg.exp.seed,
        )
        return dataloader

    def _create_val_loader(self, val_data):
        """検証ローダー作成"""
        if self.cfg.exp.preprocessed_iou_dir is None:
            raise ValueError("use_multi_crop_val=True requires preprocessed_iou_dir.")

        self.logger.info(
            f"Using preprocessed IoU crops from: {self.cfg.exp.preprocessed_iou_dir}"
        )
        return create_preprocessed_iou_val_dataloader(
            df=val_data,
            preprocessed_dir=self.cfg.exp.preprocessed_iou_dir,
            img_size=self.cfg.exp.img_size,
            batch_size=self.cfg.exp.batch_size,
            num_workers=self.cfg.exp.num_workers,
            seed=self.cfg.exp.seed,
        )

    def _create_model(self):
        """モデル作成"""
        model = create_model(
            model_name=self.cfg.exp.model_name,
            num_classes=self.cfg.exp.num_classes,
            pretrained=self.cfg.exp.pretrained,
            img_size=self.cfg.exp.img_size,
            use_arcface=self.cfg.exp.use_arcface,
            embedding_dim=self.cfg.exp.embedding_dim,
            arcface_s=self.cfg.exp.arcface_s,
            arcface_m=self.cfg.exp.arcface_m,
            gem_p=self.cfg.exp.gem_p,
        )
        model = model.to(self.device)
        self.logger.info(
            f"Using model: {self.cfg.exp.model_name}, ArcFace: {self.cfg.exp.use_arcface}"
        )
        return model

    def _create_ema(self, model):
        """EMA作成"""
        if self.cfg.exp.use_arcface and self.cfg.exp.use_ema:
            model_ema = ModelEmaV3(
                model, decay=self.cfg.exp.ema_decay, device=self.device
            )
            self.logger.info(f"EMA enabled with decay: {self.cfg.exp.ema_decay}")
            return model_ema
        return None

    def _create_mixup(self):
        """Mixup作成"""
        if self.cfg.exp.mix_prob > 0 and (
            self.cfg.exp.mixup_alpha > 0 or self.cfg.exp.cutmix_alpha > 0
        ):
            mixup_fn = LossMixup(
                mixup_alpha=self.cfg.exp.mixup_alpha,
                cutmix_alpha=self.cfg.exp.cutmix_alpha,
                prob=self.cfg.exp.mix_prob,
                switch_prob=self.cfg.exp.switch_prob,
            )
            self.logger.info(
                f"Loss Mixup/CutMix enabled: mixup={self.cfg.exp.mixup_alpha}, "
                f"cutmix={self.cfg.exp.cutmix_alpha}, prob={self.cfg.exp.mix_prob}"
            )
            return mixup_fn
        return None

    @torch.no_grad()
    def _validate_iou_stratified(self, model, loader, criterion, model_ema, epoch_idx):
        """IoU層別検証"""
        eval_model = model_ema.module if model_ema is not None else model
        eval_model.eval()

        total_loss = 0.0
        num_samples = 0
        all_preds_per_iou = [[] for _ in range(self.NUM_IOU_LEVELS)]
        all_labels = []
        avg_preds = []

        for batch in loader:
            images = batch["images"].to(self.device, non_blocking=True)
            labels = batch["labels"].to(self.device, non_blocking=True)
            B, num_crops, C, H, W = images.shape

            images_flat = images.view(B * num_crops, C, H, W)
            embeddings = eval_model.get_embedding(images_flat)
            embeddings = embeddings.view(B, num_crops, -1)

            for iou_idx in range(self.NUM_IOU_LEVELS):
                iou_embeddings = embeddings[:, iou_idx, :]
                outputs = eval_model.arcface(iou_embeddings, labels)
                _, preds = outputs.max(1)
                all_preds_per_iou[iou_idx].extend(preds.cpu().numpy())

            avg_embeddings = embeddings.mean(dim=1)
            outputs = eval_model.arcface(avg_embeddings, labels)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * B
            _, preds = outputs.max(1)
            avg_preds.extend(preds.cpu().numpy())
            num_samples += B
            all_labels.extend(labels.cpu().numpy())

        avg_f1 = f1_score(all_labels, avg_preds, average="macro")
        iou_f1_scores = {
            name: f1_score(all_labels, all_preds_per_iou[i], average="macro")
            for i, name in enumerate(self.IOU_LEVEL_NAMES)
        }

        f1_str = f"[Epoch {epoch_idx}] F1: avg={avg_f1:.4f}"
        for name in self.IOU_LEVEL_NAMES:
            f1_str += f", {name}={iou_f1_scores[name]:.4f}"

        correct = sum(1 for p, l in zip(avg_preds, all_labels) if p == l)
        accuracy = correct / num_samples

        return total_loss / num_samples, accuracy, avg_f1, f1_str, avg_preds, all_labels

    def _log_epoch(
        self, epoch, train_loss, val_loss, val_acc, val_f1, f1_str, optimizer
    ):
        """エポックログ"""
        wandb.log(
            {
                "val_acc": val_acc,
                "val_f1": val_f1,
                "val_loss": val_loss,
                "train_loss": train_loss,
                "lr": optimizer.param_groups[0]["lr"],
            }
        )
        self.logger.info(
            f"[Epoch {epoch}] Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
            f"Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}"
        )
        if f1_str:
            self.logger.info(f1_str)

    def _save_model(self, state, fold, acc, f1, epoch):
        """モデル保存"""
        path = self.cfg.env.exp_output_dir / f"{self.cfg.exp.model_name}_{fold}.pth"
        torch.save(state, path)
        self.logger.info(
            f"[Fold {fold + 1} Epoch {epoch}] Best model saved! Acc: {acc:.4f}, F1: {f1:.4f}"
        )

    def _save_prototypes(self, model, train_df, fold):
        """プロトタイプ保存"""
        self.logger.info("Computing prototypes from training data...")

        crop_dir = self.cfg.exp.crop_dir / "train" if self.cfg.exp.use_crops else None
        full_train_loader = create_dataloader(
            train_df,
            self.cfg.exp.image_dir,
            self.cfg.exp.img_size,
            self.cfg.exp.batch_size,
            self.cfg.exp.num_workers,
            is_train=False,
            crop_dir=crop_dir,
            seed=self.cfg.exp.seed,
        )

        prototype_data = self._compute_prototypes(model, full_train_loader)
        path = self.cfg.env.exp_output_dir / f"prototypes_{fold}.pt"
        torch.save(prototype_data, path)
        self.logger.info(f"Prototypes saved: {path}")
        self.logger.info(f"Prototype shape: {prototype_data['prototypes'].shape}")

        valid_mask = prototype_data.get("valid_mask", None)
        if valid_mask is not None:
            n_valid = valid_mask.sum().item()
            self.logger.info(f"Valid prototype classes: {n_valid}/{len(valid_mask)}")

    @torch.no_grad()
    def _compute_prototypes(self, model, loader):
        """プロトタイプ計算

        Returns:
            dict: prototypes, valid_mask, all_embeddings, all_labels を含む辞書。
                  valid_mask は訓練データに存在するラベルを示すブールマスク。
        """
        model.eval()
        all_embeddings = []
        all_labels = []

        for batch in loader:
            images = batch["image"].to(self.device, non_blocking=True)
            labels = batch["label"]
            embeddings = model.get_embedding(images)
            all_embeddings.append(embeddings.cpu())
            all_labels.append(labels)

        all_embeddings = torch.cat(all_embeddings, dim=0)
        all_labels = torch.cat(all_labels, dim=0)

        embedding_dim = all_embeddings.shape[1]
        prototypes = torch.zeros(self.cfg.exp.num_classes, embedding_dim)
        valid_mask = torch.zeros(self.cfg.exp.num_classes, dtype=torch.bool)

        for c in range(self.cfg.exp.num_classes):
            mask = all_labels == c
            if mask.sum() > 0:
                prototype = all_embeddings[mask].mean(dim=0)
                prototypes[c] = F.normalize(prototype, p=2, dim=0)
                valid_mask[c] = True
            # else: prototypes[c]はゼロベクトル、valid_mask[c]=False

        return {
            "prototypes": prototypes,
            "valid_mask": valid_mask,
            "all_embeddings": all_embeddings,
            "all_labels": all_labels,
        }

    def _save_oof(self, model, val_loader, fold):
        """OOF予測保存"""
        self.logger.info("Computing OOF predictions for threshold optimization...")

        prototype_path = self.cfg.env.exp_output_dir / f"prototypes_{fold}.pt"
        prototype_data = torch.load(
            prototype_path, map_location="cpu", weights_only=False
        )

        # valid_maskを取得（後方互換性のためNoneの場合もある）
        valid_mask = prototype_data.get("valid_mask", None)

        oof_data = self._compute_oof(
            model, val_loader, prototype_data["prototypes"], valid_mask=valid_mask
        )
        path = self.cfg.env.exp_output_dir / f"oof_fold_{fold}.pt"
        torch.save(oof_data, path)
        self.logger.info(f"OOF predictions saved: {path}")
        self.logger.info(f"OOF similarities shape: {oof_data['similarities'].shape}")

        if valid_mask is not None:
            n_valid = valid_mask.sum().item()
            self.logger.info(
                f"Valid classes for similarity: {n_valid}/{len(valid_mask)}"
            )

    @torch.no_grad()
    def _compute_oof(self, model, val_loader, prototypes, valid_mask=None):
        """OOF予測計算

        Args:
            prototypes: [num_classes, embedding_dim] プロトタイプ
            valid_mask: [num_classes] 有効なクラスを示すブールマスク（Tensorまたはnumpy配列）
        """
        model.eval()
        all_embeddings = []
        all_labels = []

        for batch in val_loader:
            images = batch["images"].to(self.device, non_blocking=True)
            labels = batch["labels"]
            B, num_crops, C, H, W = images.shape

            images_flat = images.view(B * num_crops, C, H, W)
            embeddings = model.get_embedding(images_flat)
            embeddings = embeddings.view(B, num_crops, -1).mean(dim=1)

            all_embeddings.append(embeddings.cpu())
            all_labels.append(labels)

        all_embeddings = torch.cat(all_embeddings, dim=0)
        all_labels = torch.cat(all_labels, dim=0)

        all_embeddings = F.normalize(all_embeddings, p=2, dim=1)
        prototypes_norm = F.normalize(prototypes, p=2, dim=1)
        similarities = F.linear(all_embeddings, prototypes_norm)

        # 未見クラスの類似度を-infに設定（argmaxで選択されないようにする）
        if valid_mask is not None:
            # valid_maskがTensorの場合はそのまま使用、numpyの場合は変換
            if isinstance(valid_mask, torch.Tensor):
                mask = valid_mask
            else:
                mask = torch.tensor(valid_mask, dtype=torch.bool)
            similarities[:, ~mask] = float("-inf")

        return {
            "similarities": similarities.numpy(),
            "labels": all_labels.numpy(),
            "valid_mask": valid_mask.numpy()
            if isinstance(valid_mask, torch.Tensor)
            else valid_mask,
        }

    def _output_train_summary(self, fold_results):
        """訓練要約出力"""
        # 全Fold終了後に平均スコアを計算
        if len(fold_results) > 1:
            avg_acc = sum(r["acc"] for r in fold_results) / len(fold_results)
            avg_f1 = sum(r["f1"] for r in fold_results) / len(fold_results)

            self.logger.info("=" * 100)
            self.logger.info("Cross-Validation Results Summary")
            self.logger.info("=" * 100)
            for r in fold_results:
                self.logger.info(
                    f"  Fold {r['fold'] + 1}: Acc={r['acc']:.4f}, F1={r['f1']:.4f}"
                )
            self.logger.info("-" * 100)
            self.logger.info(f"  Average: Acc={avg_acc:.4f}, F1={avg_f1:.4f}")
            self.logger.info("=" * 100)

            # wandbに平均スコアを記録
            wandb.log({"cv_avg_acc": avg_acc, "cv_avg_f1": avg_f1})
            wandb.summary["cv_avg_acc"] = avg_acc
            wandb.summary["cv_avg_f1"] = avg_f1


def train_main(cfg, logger):
    """訓練メイン関数（後方互換性のため維持）"""
    trainer = Trainer(cfg, logger)
    trainer.run()


class PseudoLabelTrainer(Trainer):
    """擬似ラベルを用いた訓練パイプライン

    Fold Kの学習時は、Fold K以外のモデルで生成した擬似ラベルのみを使用し、
    データリークを防止する。
    """

    def __init__(self, cfg, logger):
        super().__init__(cfg, logger)
        self.test_df = None
        self.fold_splits = {}  # {fold: (train_idx, val_idx)}

    def run(self):
        """擬似ラベル付き訓練メインループ"""
        set_seed(self.cfg.exp.seed)

        # データ読み込み
        train_df = pd.read_csv(self.cfg.env.input_dir / "train_meta.csv")
        self.logger.info(f"Train samples: {len(train_df)}")
        train_df = apply_nms_per_frame(train_df, iou_thr=self.cfg.exp.nms_iou_thr)
        self.logger.info(f"Train samples after NMS: {len(train_df)}")

        # テストデータ読み込み
        self.test_df = pd.read_csv(self.cfg.env.input_dir / "test_meta.csv")
        self.logger.info(f"Test samples: {len(self.test_df)}")

        # フレームメタデータ
        if self.cfg.exp.use_frame_dataset:
            self.frame_metadata = load_frame_metadata(self.cfg.exp.frame_metadata_path)
            self.logger.info(
                f"Loaded frame metadata: {len(self.frame_metadata)} frames"
            )
            train_df["frame_key"] = train_df.apply(get_frame_key, axis=1)

        # Cross-validation split（事前に計算して保持）
        train_df["group"] = train_df["quarter"]
        sgkf = StratifiedGroupKFold(
            n_splits=self.cfg.exp.n_splits, shuffle=True, random_state=self.cfg.exp.seed
        )
        for fold, (train_idx, val_idx) in enumerate(
            sgkf.split(train_df, train_df["label_id"], train_df["group"])
        ):
            self.fold_splits[fold] = (train_idx, val_idx)

        # Iteration 0: 通常学習（擬似ラベルなし）
        self.logger.info("=" * 100)
        self.logger.info("Iteration 0: Normal training (no pseudo-labels)")
        self.logger.info("=" * 100)
        fold_results_iter0 = self._run_all_folds(train_df, iteration=0)
        self._output_train_summary(fold_results_iter0)

        # Iteration 1+: 擬似ラベル付き学習
        for iteration in range(1, self.cfg.exp.pseudo_label_iterations + 1):
            self.logger.info("=" * 100)
            self.logger.info(f"Iteration {iteration}: Training with pseudo-labels")
            self.logger.info("=" * 100)
            fold_results = self._run_all_folds_with_pseudo(train_df, iteration)
            self._output_train_summary(fold_results)

    def _run_all_folds(self, train_df, iteration):
        """全Foldを通常学習"""
        fold_results = []
        for fold in self.cfg.exp.folds:
            train_idx, val_idx = self.fold_splits[fold]
            fold_acc, fold_f1 = self._train_fold(train_df, train_idx, val_idx, fold)
            fold_results.append({"fold": fold, "acc": fold_acc, "f1": fold_f1})
        return fold_results

    def _run_all_folds_with_pseudo(self, train_df, iteration):
        """全Foldを擬似ラベル付きで学習（事前生成方式）

        訓練前に全Foldの擬似ラベルを事前生成することで、
        全Foldで同じIterationのモデルを使用してバランスを保つ。
        """
        # Step 1: 全Foldの擬似ラベルを事前生成（現在のモデルで）
        self.logger.info("=" * 50)
        self.logger.info(
            f"Pre-generating pseudo-labels for all folds using Iteration {iteration - 1} models"
        )
        self.logger.info("=" * 50)
        pseudo_labels_all_folds = self._generate_all_pseudo_labels()

        for fold in self.cfg.exp.folds:
            self.logger.info(
                f"[Fold {fold + 1}] Pre-generated {len(pseudo_labels_all_folds[fold])} pseudo-labels "
                f"(threshold={self.cfg.exp.pseudo_label_threshold})"
            )

        # Step 2: 各Foldを訓練
        self.logger.info("=" * 50)
        self.logger.info("Starting training with pre-generated pseudo-labels")
        self.logger.info("=" * 50)
        fold_results = []
        for fold in self.cfg.exp.folds:
            train_idx, val_idx = self.fold_splits[fold]
            pseudo_df = pseudo_labels_all_folds[fold]

            # 擬似ラベル付き学習
            fold_acc, fold_f1 = self._train_fold_with_pseudo(
                train_df, train_idx, val_idx, fold, pseudo_df, iteration
            )
            fold_results.append({"fold": fold, "acc": fold_acc, "f1": fold_f1})
        return fold_results

    def _generate_all_pseudo_labels(self) -> dict:
        """全Foldの擬似ラベルを事前生成

        データリーク防止: 各Foldの擬似ラベルは、そのFold以外のモデルで生成。

        Returns:
            {fold: pseudo_df} の辞書
        """
        # 1. 全Foldのモデルとプロトタイプをロード
        all_models = {}
        all_prototypes = {}
        for fold in self.cfg.exp.folds:
            all_models[fold] = self._load_model_for_fold(fold)
            proto_path = self.cfg.env.exp_output_dir / f"prototypes_{fold}.pt"
            proto_data = torch.load(proto_path, map_location="cpu", weights_only=False)
            all_prototypes[fold] = proto_data["prototypes"]

        # 2. テストデータローダー作成
        test_loader = create_dataloader(
            self.test_df,
            self.cfg.env.input_dir,
            self.cfg.exp.img_size,
            self.cfg.exp.batch_size,
            self.cfg.exp.num_workers,
            is_train=False,
            is_test=True,
            is_predict=True,
            seed=self.cfg.exp.seed,
        )

        # 3. 全モデルの埋め込みを事前計算
        all_embeddings = {}
        for fold in self.cfg.exp.folds:
            all_embeddings[fold] = self._extract_embeddings(
                all_models[fold], test_loader
            )
            self.logger.info(f"Extracted embeddings for Fold {fold + 1}")

        # 4. 各Foldの擬似ラベルを生成（そのFold以外のモデルで）
        pseudo_labels_all_folds = {}
        for target_fold in self.cfg.exp.folds:
            other_folds = [f for f in self.cfg.exp.folds if f != target_fold]
            self.logger.info(
                f"[Fold {target_fold + 1}] Generating pseudo-labels using folds: {[f + 1 for f in other_folds]}"
            )

            # プロトタイプを平均（target_fold以外）
            avg_prototypes = F.normalize(
                torch.stack([all_prototypes[f] for f in other_folds]).mean(dim=0),
                p=2,
                dim=1,
            ).to(self.device)

            # 埋め込みを平均（target_fold以外）
            avg_embeddings = F.normalize(
                torch.stack([all_embeddings[f] for f in other_folds]).mean(dim=0),
                p=2,
                dim=1,
            )

            # 類似度計算
            similarities = F.linear(avg_embeddings, avg_prototypes)
            max_sims, max_indices = similarities.max(dim=1)

            # 閾値以上のサンプルを選択
            mask = max_sims >= self.cfg.exp.pseudo_label_threshold

            # 除外ラベルをフィルタリング
            exclude_labels = self.cfg.exp.pseudo_label_exclude_labels or []
            if exclude_labels:
                for exclude_label in exclude_labels:
                    mask = mask & (max_indices != exclude_label)

            # 擬似ラベルDataFrame作成
            pseudo_df = self.test_df[mask.cpu().numpy()].copy()
            pseudo_df["label_id"] = max_indices[mask].cpu().numpy()
            pseudo_df["pseudo_similarity"] = max_sims[mask].cpu().numpy()
            pseudo_df["is_pseudo"] = True

            pseudo_labels_all_folds[target_fold] = pseudo_df

            # ラベル分布ログ
            if len(pseudo_df) > 0:
                label_counts = pseudo_df["label_id"].value_counts()
                self.logger.info(
                    f"[Fold {target_fold + 1}] Pseudo-labels: {len(pseudo_df)} samples, "
                    f"{len(label_counts)} unique labels"
                )

        # 5. クリーンアップ
        for model in all_models.values():
            del model
        torch.cuda.empty_cache()

        return pseudo_labels_all_folds

    def _generate_pseudo_labels_for_fold(self, target_fold: int) -> pd.DataFrame:
        """Fold K以外のモデルを使って擬似ラベルを生成

        データリーク防止: target_foldのモデルは使用しない
        """
        other_folds = [f for f in self.cfg.exp.folds if f != target_fold]
        self.logger.info(
            f"[Fold {target_fold + 1}] Generating pseudo-labels using folds: {[f + 1 for f in other_folds]}"
        )

        # 他Foldのモデルとプロトタイプをロード
        models = []
        prototypes_list = []
        for fold in other_folds:
            model = self._load_model_for_fold(fold)
            models.append(model)

            proto_path = self.cfg.env.exp_output_dir / f"prototypes_{fold}.pt"
            proto_data = torch.load(proto_path, map_location="cpu", weights_only=False)
            prototypes_list.append(proto_data["prototypes"])

        # プロトタイプを平均
        avg_prototypes = F.normalize(
            torch.stack(prototypes_list).mean(dim=0), p=2, dim=1
        ).to(self.device)

        # テストデータローダー作成
        test_loader = create_dataloader(
            self.test_df,
            self.cfg.env.input_dir,
            self.cfg.exp.img_size,
            self.cfg.exp.batch_size,
            self.cfg.exp.num_workers,
            is_train=False,
            is_test=True,
            is_predict=True,
            seed=self.cfg.exp.seed,
        )

        # 埋め込み抽出（アンサンブル）
        all_embeddings = []
        for model in models:
            embeddings = self._extract_embeddings(model, test_loader)
            all_embeddings.append(embeddings)

        # 平均埋め込み
        avg_embeddings = F.normalize(
            torch.stack(all_embeddings).mean(dim=0), p=2, dim=1
        )

        # 類似度計算
        similarities = F.linear(avg_embeddings, avg_prototypes)
        max_sims, max_indices = similarities.max(dim=1)

        # 閾値以上のサンプルを選択
        mask = max_sims >= self.cfg.exp.pseudo_label_threshold

        # 擬似ラベルDataFrame作成
        pseudo_df = self.test_df[mask.cpu().numpy()].copy()
        pseudo_df["label_id"] = max_indices[mask].cpu().numpy()
        pseudo_df["pseudo_similarity"] = max_sims[mask].cpu().numpy()
        pseudo_df["is_pseudo"] = True

        # クリーンアップ
        for model in models:
            del model
        torch.cuda.empty_cache()

        # ラベル分布ログ
        if len(pseudo_df) > 0:
            label_dist = pseudo_df["label_id"].value_counts().sort_index()
            self.logger.info(f"Pseudo-label distribution:\n{label_dist}")

        return pseudo_df

    def _load_model_for_fold(self, fold: int):
        """指定Foldのモデルをロード"""
        model_path = (
            self.cfg.env.exp_output_dir / f"{self.cfg.exp.model_name}_{fold}.pth"
        )
        model = create_model(
            model_name=self.cfg.exp.model_name,
            num_classes=self.cfg.exp.num_classes,
            pretrained=False,
            img_size=self.cfg.exp.img_size,
            use_arcface=self.cfg.exp.use_arcface,
            embedding_dim=self.cfg.exp.embedding_dim,
            arcface_s=self.cfg.exp.arcface_s,
            arcface_m=self.cfg.exp.arcface_m,
            gem_p=self.cfg.exp.gem_p,
        )
        model.load_state_dict(
            torch.load(model_path, map_location=self.device, weights_only=True)
        )
        model.eval()
        model = model.to(self.device)
        return model

    @torch.no_grad()
    def _extract_embeddings(self, model, loader):
        """埋め込み抽出"""
        model.eval()
        embeddings = []
        for batch in loader:
            images = batch["image"].to(self.device, non_blocking=True)
            emb = model.get_embedding(images)
            embeddings.append(emb.cpu())
        return torch.cat(embeddings, dim=0).to(self.device)

    def _train_fold_with_pseudo(
        self, train_df, train_idx, val_idx, fold, pseudo_df, iteration
    ):
        """擬似ラベル付きの単一Fold訓練"""
        train_data = train_df.iloc[train_idx].copy()
        val_data = train_df.iloc[val_idx]

        # 擬似ラベルデータを訓練データに追加
        train_data["is_pseudo"] = False
        if len(pseudo_df) > 0:
            combined_train = pd.concat([train_data, pseudo_df], ignore_index=True)
        else:
            combined_train = train_data

        self.logger.info(
            f"[Fold {fold + 1}] Training data: {len(train_data)} original + "
            f"{len(pseudo_df)} pseudo = {len(combined_train)} total"
        )

        self._log_fold_info(train_data, val_data, fold)

        # データローダー（擬似ラベル込み）
        train_loader = self._create_train_loader_with_pseudo(combined_train)
        val_loader = self._create_val_loader(val_data)

        # モデル
        model = self._create_model()
        model_ema = self._create_ema(model)

        # 損失・オプティマイザ
        criterion = nn.CrossEntropyLoss(label_smoothing=self.cfg.exp.label_smoothing)
        mixup_fn = self._create_mixup()
        optimizer, scheduler = get_optimizer(
            model,
            self.cfg.exp.optimizer,
            self.cfg.exp.scheduler,
            self.cfg.exp.lr,
            self.cfg.exp.weight_decay,
            self.cfg.exp.epochs,
            self.cfg.exp.num_warmup_steps,
            self.cfg.exp.use_sam,
            self.cfg.exp.sam_rho,
            self.cfg.exp.sam_adaptive,
        )

        # 訓練ループ
        best_f1 = 0.0
        best_acc = 0.0
        best_model_state = None
        best_epoch = 0
        scaler = torch.amp.GradScaler("cuda")

        for epoch in range(self.cfg.exp.epochs):
            if self.cfg.exp.use_sam:
                train_loss = train_one_epoch_arcface_mixup_with_sam(
                    model,
                    train_loader,
                    criterion,
                    optimizer,
                    mixup_fn,
                    self.device,
                    model_ema,
                    scaler,
                )
            else:
                train_loss = train_one_epoch_arcface_mixup(
                    model,
                    train_loader,
                    criterion,
                    optimizer,
                    mixup_fn,
                    self.device,
                    model_ema,
                    scaler,
                )
            val_loss, val_acc, val_f1, f1_str, all_preds, all_labels = (
                self._validate_with_error_analysis(
                    model, val_loader, criterion, model_ema, epoch
                )
            )
            scheduler.step()

            self._log_epoch(
                epoch, train_loss, val_loss, val_acc, val_f1, f1_str, optimizer
            )

            if val_f1 > best_f1:
                best_f1 = val_f1
                best_acc = val_acc
                best_model_state = {
                    k: v.cpu().clone() for k, v in model.state_dict().items()
                }
                best_epoch = epoch
                best_preds = all_preds
                best_labels = all_labels

        # エラー分析（ベストエポック時）
        self._log_per_label_error_analysis(best_preds, best_labels, fold)

        # 保存
        self._save_model(best_model_state, fold, best_acc, best_f1, best_epoch)
        model.load_state_dict(best_model_state)
        self._save_prototypes(model, train_df, fold)
        self._save_oof(model, val_loader, fold)

        self.logger.info(
            f"[Fold {fold + 1}] Training completed. Best accuracy: {best_acc:.4f}, Best F1: {best_f1:.4f}"
        )

        return best_acc, best_f1

    def _create_train_loader_with_pseudo(self, combined_train):
        """擬似ラベル込みの訓練ローダー作成"""
        # フレームベースではなく、プレイヤーベースのデータセットを使用
        # 擬似ラベルデータはテスト画像から来るため

        if self.cfg.exp.use_frame_dataset:
            # 通常の訓練データ（フレームベース）
            train_frame_keys = set(
                combined_train[~combined_train.get("is_pseudo", False)][
                    "frame_key"
                ].unique()
            )
            train_metadata = {
                k: v for k, v in self.frame_metadata.items() if k in train_frame_keys
            }
            self.logger.info(f"Train frames (without pseudo): {len(train_metadata)}")

            # フレームデータローダー（擬似ラベルなしの部分）
            _, frame_dataset = create_frame_dataloader(
                metadata_dict=train_metadata,
                crop_dir=self.cfg.exp.frame_crop_dir,
                img_size=self.cfg.exp.img_size,
                num_classes=self.cfg.exp.num_classes,
                batch_size=self.cfg.exp.batch_size,
                num_workers=self.cfg.exp.num_workers,
                is_train=True,
                min_visibility=self.cfg.exp.min_visibility,
                min_main_visibility=self.cfg.exp.min_main_visibility,
                max_retry=self.cfg.exp.max_retry,
                use_hard_label=self.cfg.exp.use_arcface,
                seed=self.cfg.exp.seed,
            )

            # 擬似ラベルありの場合、結合データセットを作成
            pseudo_data = combined_train[combined_train.get("is_pseudo", False)]
            if len(pseudo_data) > 0:
                from src.datasets_player import create_pseudo_label_dataloader

                pseudo_loader = create_pseudo_label_dataloader(
                    pseudo_data,
                    self.cfg.env.input_dir,
                    self.cfg.exp.img_size,
                    self.cfg.exp.batch_size,
                    self.cfg.exp.num_workers,
                    seed=self.cfg.exp.seed,
                    frame_dataset=frame_dataset,
                )
                return pseudo_loader
        else:
            crop_dir = (
                self.cfg.exp.crop_dir / "train" if self.cfg.exp.use_crops else None
            )
            return create_dataloader(
                combined_train,
                self.cfg.exp.image_dir,
                self.cfg.exp.img_size,
                self.cfg.exp.batch_size,
                self.cfg.exp.num_workers,
                is_train=True,
                crop_dir=crop_dir,
                seed=self.cfg.exp.seed,
            )

    @torch.no_grad()
    def _validate_with_error_analysis(
        self, model, loader, criterion, model_ema, epoch_idx
    ):
        """IoU層別検証 + エラー分析用のpreds/labels返却"""
        eval_model = model_ema.module if model_ema is not None else model
        eval_model.eval()

        total_loss = 0.0
        num_samples = 0
        all_preds_per_iou = [[] for _ in range(self.NUM_IOU_LEVELS)]
        all_labels = []
        avg_preds = []

        for batch in loader:
            images = batch["images"].to(self.device, non_blocking=True)
            labels = batch["labels"].to(self.device, non_blocking=True)
            B, num_crops, C, H, W = images.shape

            images_flat = images.view(B * num_crops, C, H, W)
            embeddings = eval_model.get_embedding(images_flat)
            embeddings = embeddings.view(B, num_crops, -1)

            for iou_idx in range(self.NUM_IOU_LEVELS):
                iou_embeddings = embeddings[:, iou_idx, :]
                outputs = eval_model.arcface(iou_embeddings, labels)
                _, preds = outputs.max(1)
                all_preds_per_iou[iou_idx].extend(preds.cpu().numpy())

            avg_embeddings = embeddings.mean(dim=1)
            outputs = eval_model.arcface(avg_embeddings, labels)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * B
            _, preds = outputs.max(1)
            avg_preds.extend(preds.cpu().numpy())
            num_samples += B
            all_labels.extend(labels.cpu().numpy())

        avg_f1 = f1_score(all_labels, avg_preds, average="macro")
        iou_f1_scores = {
            name: f1_score(all_labels, all_preds_per_iou[i], average="macro")
            for i, name in enumerate(self.IOU_LEVEL_NAMES)
        }

        f1_str = f"[Epoch {epoch_idx}] F1: avg={avg_f1:.4f}"
        for name in self.IOU_LEVEL_NAMES:
            f1_str += f", {name}={iou_f1_scores[name]:.4f}"

        correct = sum(1 for p, l in zip(avg_preds, all_labels) if p == l)
        accuracy = correct / num_samples

        return total_loss / num_samples, accuracy, avg_f1, f1_str, avg_preds, all_labels

    def _log_per_label_error_analysis(self, preds, labels, fold):
        """Per-Label エラー分析をログ出力"""
        import numpy as np

        preds = np.array(preds)
        labels = np.array(labels)

        self.logger.info(f"\n[Fold {fold + 1}] Per-Label Error Analysis:")
        self.logger.info("-" * 80)
        self.logger.info(
            f"{'Label':>6} | {'n_true':>8} | {'n_pred':>8} | {'n_correct':>10} | {'Precision':>10} | {'Recall':>10}"
        )
        self.logger.info("-" * 80)

        for label_id in range(self.cfg.exp.num_classes):
            n_true = (labels == label_id).sum()
            n_pred = (preds == label_id).sum()
            n_correct = ((preds == label_id) & (labels == label_id)).sum()

            precision = n_correct / n_pred if n_pred > 0 else 0.0
            recall = n_correct / n_true if n_true > 0 else 0.0

            self.logger.info(
                f"{label_id:>6} | {n_true:>8} | {n_pred:>8} | {n_correct:>10} | {precision:>10.4f} | {recall:>10.4f}"
            )

        self.logger.info("-" * 80)


def pseudo_label_train_main(cfg, logger):
    """擬似ラベル訓練メイン関数"""
    trainer = PseudoLabelTrainer(cfg, logger)
    trainer.run()
