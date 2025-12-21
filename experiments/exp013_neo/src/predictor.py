"""推論パイプライン管理クラス

predect.pyから抽出した推論/TTA/後処理ロジック。
"""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.utils.data
from src.datasets_player import create_dataloader
from src.models import create_model
from src.postprocess import (
    compute_similarities_from_embeddings,
    run_ilp_postprocess_pipeline,
    run_postprocess_pipeline,
)


class Predictor:
    """推論パイプラインを管理するクラス"""

    def __init__(self, cfg, logger):
        self.cfg = cfg
        self.logger = logger
        self.device = cfg.exp.device
        self.models = []
        self.prototypes = None

    def run(self):
        """推論メインループ"""
        test_df = pd.read_csv(self.cfg.env.input_dir / "test_meta.csv")
        self.logger.info(f"Test samples: {len(test_df)}")

        self._load_models()
        self._load_prototypes()

        test_loader = create_dataloader(
            test_df,
            self.cfg.env.input_dir,
            self.cfg.exp.img_size,
            self.cfg.exp.batch_size,
            self.cfg.exp.num_workers,
            is_train=False,
            is_test=True,
            is_predict=True,
        )

        if self.cfg.exp.use_arcface:
            preds = self._predict_arcface(test_loader, test_df)
        else:
            preds = self._predict_softmax(test_loader)

        self._save_submission(preds, test_df)

    def _load_models(self):
        """モデル読み込み"""
        model_paths = list(self.cfg.env.exp_output_dir.glob("*.pth"))
        if not model_paths:
            raise ValueError("Models not found. Please run train.py first!")

        for model_path in model_paths:
            model = create_model(
                model_name=self.cfg.exp.model_name,
                num_classes=self.cfg.exp.num_classes,
                pretrained=False,
                img_size=self.cfg.exp.img_size,
                use_arcface=self.cfg.exp.use_arcface,
                embedding_dim=self.cfg.exp.embedding_dim
                if self.cfg.exp.use_arcface
                else 512,
                arcface_s=self.cfg.exp.arcface_s if self.cfg.exp.use_arcface else 30.0,
                arcface_m=self.cfg.exp.arcface_m if self.cfg.exp.use_arcface else 0.5,
                gem_p=self.cfg.exp.gem_p,
            )
            model.load_state_dict(
                torch.load(model_path, map_location=self.device, weights_only=True)
            )
            model.eval()
            model = model.to(self.device)
            self.models.append(model)
            self.logger.info(f"Model loaded: {model_path.name}")

    def _load_prototypes(self):
        """プロトタイプ読み込み"""
        if not self.cfg.exp.use_arcface:
            return

        prototype_paths = list(self.cfg.env.exp_output_dir.glob("prototypes_*.pt"))
        if not prototype_paths:
            raise ValueError("Prototypes not found.")

        all_prototypes = []
        for proto_path in prototype_paths:
            proto_data = torch.load(proto_path, map_location="cpu", weights_only=False)
            all_prototypes.append(proto_data["prototypes"])
            self.logger.info(f"Loaded prototypes: {proto_path.name}")

        self.prototypes = F.normalize(
            torch.stack(all_prototypes).mean(dim=0), p=2, dim=1
        )
        self.logger.info(f"Averaged prototypes shape: {self.prototypes.shape}")

    def _predict_arcface(self, loader, test_df):
        """ArcFaceモード推論"""
        self.logger.info("Using ArcFace prototype-based inference")

        # 埋め込み抽出
        all_embeddings = []
        for i, model in enumerate(self.models):
            if self.cfg.exp.use_tta:
                self.logger.info(
                    f"Extracting embeddings with TTA (model {i + 1}/{len(self.models)})"
                )
                embeddings = self._extract_embeddings_tta(model, loader)
            else:
                self.logger.info(
                    f"Extracting embeddings (model {i + 1}/{len(self.models)})"
                )
                embeddings = self._extract_embeddings(model, loader)
            all_embeddings.append(embeddings)

        avg_embeddings = F.normalize(
            torch.stack(all_embeddings).mean(dim=0), p=2, dim=1
        )
        self.logger.info(f"Average embeddings shape: {avg_embeddings.shape}")

        # 類似度計算
        similarities = compute_similarities_from_embeddings(
            avg_embeddings, self.prototypes
        )
        self.logger.info(f"Similarities shape: {similarities.shape}")

        if self.cfg.exp.use_postprocess:
            preds = self._run_postprocess(similarities, test_df)
        else:
            preds = self._predict_with_threshold(avg_embeddings)

        unknown_count = sum(1 for p in preds if p == self.cfg.exp.unknown_label)
        self.logger.info(f"Unknown players detected: {unknown_count}/{len(preds)}")

        return preds

    def _predict_softmax(self, loader):
        """ソフトマックス推論"""
        all_probas = []
        for i, model in enumerate(self.models):
            self.logger.info(f"Predicting with model {i + 1}/{len(self.models)}")
            probas = self._predict_proba(model, loader)
            all_probas.append(probas)

        avg_probas = np.mean(all_probas, axis=0)
        return np.argmax(avg_probas, axis=1).tolist()

    @torch.no_grad()
    def _extract_embeddings(self, model, loader):
        """埋め込み抽出"""
        model.eval()
        embeddings = []
        for batch in loader:
            images = batch["image"].to(self.device, non_blocking=True)
            emb = model.get_embedding(images)
            embeddings.append(emb.cpu())
        return torch.cat(embeddings, dim=0)

    @torch.no_grad()
    def _extract_embeddings_tta(self, model, loader):
        """TTA付き埋め込み抽出"""
        model.eval()
        scales = self.cfg.exp.tta_scales or [1.0]
        all_embeddings = []

        for batch in loader:
            images = batch["image"].to(self.device, non_blocking=True)
            tta_embeddings = []

            for scale in scales:
                if scale != 1.0:
                    orig_size = images.shape[-2:]
                    new_size = (int(orig_size[0] * scale), int(orig_size[1] * scale))
                    scaled = F.interpolate(
                        images, size=new_size, mode="bilinear", align_corners=False
                    )
                    scaled = F.interpolate(
                        scaled, size=orig_size, mode="bilinear", align_corners=False
                    )
                else:
                    scaled = images

                tta_embeddings.append(model.get_embedding(scaled))

                if self.cfg.exp.tta_hflip:
                    flipped = torch.flip(scaled, dims=[-1])
                    tta_embeddings.append(model.get_embedding(flipped))

            avg_emb = torch.stack(tta_embeddings, dim=0).mean(dim=0)
            all_embeddings.append(avg_emb.cpu())

        return torch.cat(all_embeddings, dim=0)

    @torch.no_grad()
    def _predict_proba(self, model, loader):
        """確率予測"""
        model.eval()
        all_probas = []
        for batch in loader:
            images = batch["image"].to(self.device)
            outputs = model(images)
            probas = F.softmax(outputs, dim=1)
            all_probas.append(probas.cpu().numpy())
        return np.vstack(all_probas)

    def _predict_with_threshold(self, embeddings):
        """閾値付き予測"""
        similarities = F.linear(embeddings, self.prototypes)
        max_sims, max_indices = similarities.max(dim=1)

        predictions = []
        for sim, idx in zip(max_sims.tolist(), max_indices.tolist()):
            if sim < self.cfg.exp.similarity_threshold:
                predictions.append(-1)
            else:
                predictions.append(idx)
        return predictions

    def _run_postprocess(self, similarities, test_df):
        """後処理パイプライン実行"""
        if self.cfg.exp.use_ilp_postprocess:
            # ILP後処理を使用
            preds = run_ilp_postprocess_pipeline(
                similarities=similarities,
                bbox_df=test_df,
                mu=self.cfg.exp.ilp_mu,
                ilp_max_dist=self.cfg.exp.ilp_max_dist,
                ilp_normalize_coords=self.cfg.exp.ilp_normalize_coords,
                unknown_label=self.cfg.exp.unknown_label,
                logger=self.logger,
            )
            return preds.tolist()
        else:
            # 既存の後処理パイプライン
            self.logger.info("Using post-processing pipeline")

            oof_paths = list(self.cfg.env.exp_output_dir.glob("oof_fold_*.pt"))
            oof_similarities = None
            oof_labels = None

            if oof_paths:
                all_oof_sims = []
                all_oof_labels = []
                for oof_path in oof_paths:
                    oof_data = torch.load(
                        oof_path, map_location="cpu", weights_only=False
                    )
                    all_oof_sims.append(oof_data["similarities"])
                    all_oof_labels.append(oof_data["labels"])
                    self.logger.info(f"Loaded OOF: {oof_path.name}")

                oof_similarities = np.concatenate(all_oof_sims, axis=0)
                oof_labels = np.concatenate(all_oof_labels, axis=0)
                self.logger.info(f"OOF data: {oof_similarities.shape[0]} samples")
            else:
                self.logger.warning("OOF files not found, using default thresholds")

            preds, _ = run_postprocess_pipeline(
                similarities=similarities,
                bbox_df=test_df,
                oof_similarities=oof_similarities,
                oof_labels=oof_labels,
                per_class_thresholds=self.cfg.exp.per_class_thresholds,
                use_spatial_validation=self.cfg.exp.use_spatial_validation,
                spatial_distance_threshold=self.cfg.exp.spatial_distance_threshold,
                threshold_search_steps=self.cfg.exp.threshold_search_steps,
                unknown_label=self.cfg.exp.unknown_label,
                logger=self.logger,
            )
            return preds.tolist()

    def _save_submission(self, preds, test_df):
        """submission保存"""
        self.logger.info(f"predictions: {len(preds)}")

        submission = pd.DataFrame({"label_id": preds})
        submission_path = self.cfg.env.exp_output_dir / "submission.csv"
        submission.to_csv(submission_path, index=False)
        self.logger.info(f"submission saved: {submission_path}")

        self.logger.info("Prediction distribution (side):")
        self.logger.info(pd.Series(preds).value_counts().sort_index())

        if len(submission) != len(test_df):
            raise ValueError("Submission length does not match test data length")


def inference_main(cfg, logger):
    """推論メイン関数（後方互換性のため維持）"""
    predictor = Predictor(cfg, logger)
    predictor.run()


class EnsemblePredictor:
    """複数モデルディレクトリからのconcat/averageアンサンブル推論

    ensemble_dirsで指定された各ディレクトリから:
    - 全Foldのmodel (*.pth) をロード
    - 全Foldのprototypes (prototypes_*.pt) をロード

    Concat mode:
    - 各dir内: 全Foldで埋め込み抽出 → Fold間平均
    - dir間: 平均埋め込みをconcat → 正規化 → 類似度計算

    Average mode:
    - 全dir・全Foldの埋め込みとプロトタイプを平均
    """

    def __init__(self, cfg, logger):
        self.cfg = cfg
        self.logger = logger
        self.device = cfg.exp.device
        # {dir_path: [model1, model2, ...]} dir毎に複数モデル
        self.models_per_dir = {}
        # {dir_path: averaged_prototype} dir毎に平均済みプロトタイプ
        self.prototypes_per_dir = {}
        self.model_names = {}

    def run(self):
        """アンサンブル推論メインループ"""
        test_df = pd.read_csv(self.cfg.env.input_dir / "test_meta.csv")
        self.logger.info(f"Test samples: {len(test_df)}")

        self._load_ensemble_models()

        test_loader = create_dataloader(
            test_df,
            self.cfg.env.input_dir,
            self.cfg.exp.img_size,
            self.cfg.exp.batch_size,
            self.cfg.exp.num_workers,
            is_train=False,
            is_test=True,
            is_predict=True,
        )

        if self.cfg.exp.ensemble_mode == "concat":
            preds = self._predict_concat(test_loader, test_df)
        else:
            preds = self._predict_average(test_loader, test_df)

        self._save_submission(preds, test_df)

    def _load_ensemble_models(self):
        """ensemble_dirsから各ディレクトリの全Foldモデルをロード"""
        from pathlib import Path

        import yaml

        ensemble_dirs = self.cfg.exp.ensemble_dirs
        if not ensemble_dirs:
            raise ValueError(
                "ensemble_dirs is empty. Please specify model directories."
            )

        self.logger.info(f"Loading models from {len(ensemble_dirs)} directories...")

        for dir_path_str in ensemble_dirs:
            dir_path = Path(dir_path_str)
            if not dir_path.exists():
                self.logger.warning(f"Directory not found: {dir_path}")
                continue

            # model_name と embedding_dim を config.yaml から取得
            config_path = dir_path / "config.yaml"
            if config_path.exists():
                with open(config_path) as f:
                    dir_config = yaml.safe_load(f)
                model_name = dir_config.get("model_name", self.cfg.exp.model_name)
                embedding_dim = dir_config.get(
                    "embedding_dim", self.cfg.exp.embedding_dim
                )
                gem_p = dir_config.get("gem_p", self.cfg.exp.gem_p)
            else:
                model_name = self.cfg.exp.model_name
                embedding_dim = self.cfg.exp.embedding_dim
                gem_p = self.cfg.exp.gem_p

            self.model_names[str(dir_path)] = model_name
            self.logger.info(
                f"Config for {dir_path.name}: model={model_name}, embedding_dim={embedding_dim}"
            )

            # 全Foldのモデルファイルをロード
            pth_files = sorted(dir_path.glob("*.pth"))
            if not pth_files:
                self.logger.warning(f"No model found in: {dir_path}")
                continue

            models = []
            for model_path in pth_files:
                model = create_model(
                    model_name=model_name,
                    num_classes=self.cfg.exp.num_classes,
                    pretrained=False,
                    img_size=self.cfg.exp.img_size,
                    use_arcface=self.cfg.exp.use_arcface,
                    embedding_dim=embedding_dim,
                    arcface_s=self.cfg.exp.arcface_s,
                    arcface_m=self.cfg.exp.arcface_m,
                    gem_p=gem_p,
                )
                model.load_state_dict(
                    torch.load(model_path, map_location=self.device, weights_only=True)
                )
                model.eval()
                model = model.to(self.device)
                models.append(model)
                self.logger.info(
                    f"  Loaded: {model_path.name} (emb_dim={embedding_dim})"
                )

            self.models_per_dir[str(dir_path)] = models

            # プロトタイプロード（Fold平均）
            proto_files = sorted(dir_path.glob("prototypes_*.pt"))
            if proto_files:
                protos = []
                for pf in proto_files:
                    pd_data = torch.load(pf, map_location="cpu", weights_only=False)
                    protos.append(pd_data["prototypes"])
                prototype = F.normalize(torch.stack(protos).mean(dim=0), p=2, dim=1)
            else:
                # 単一prototypes.ptがある場合
                single_proto = dir_path / "prototypes.pt"
                if single_proto.exists():
                    pd_data = torch.load(
                        single_proto, map_location="cpu", weights_only=False
                    )
                    prototype = F.normalize(pd_data["prototypes"], p=2, dim=1)
                else:
                    self.logger.warning(f"No prototypes found in: {dir_path}")
                    continue

            self.prototypes_per_dir[str(dir_path)] = prototype
            self.logger.info(
                f"Loaded {len(models)} models from {dir_path.name}, "
                f"prototype shape: {prototype.shape}"
            )

        self.logger.info(f"Total directories loaded: {len(self.models_per_dir)}")

    def _predict_concat(self, loader, test_df):
        """Concat方式: 各dir内でFold平均 → dir間でconcat"""
        self.logger.info(
            f"Using concat ensemble: {len(self.models_per_dir)} directories"
        )

        dir_embeddings = []  # 各dirの平均埋め込み
        dir_prototypes = []  # 各dirのプロトタイプ

        for key in sorted(self.models_per_dir.keys()):
            models = self.models_per_dir[key]
            self.logger.info(f"Processing {key} ({len(models)} fold models)...")

            # 各Foldで埋め込み抽出
            fold_embeddings = []
            for i, model in enumerate(models):
                if self.cfg.exp.use_tta:
                    emb = self._extract_embeddings_tta(model, loader)
                else:
                    emb = self._extract_embeddings(model, loader)
                fold_embeddings.append(emb)

            # Fold間で平均
            avg_emb = F.normalize(torch.stack(fold_embeddings).mean(dim=0), p=2, dim=1)
            dir_embeddings.append(avg_emb)
            dir_prototypes.append(self.prototypes_per_dir[key])

            self.logger.info(f"  Averaged embeddings shape: {avg_emb.shape}")

        # Dir間でconcat
        concat_emb = torch.cat(dir_embeddings, dim=1)
        concat_proto = torch.cat(dir_prototypes, dim=1)

        self.logger.info(f"Concat embeddings shape: {concat_emb.shape}")
        self.logger.info(f"Concat prototypes shape: {concat_proto.shape}")

        # 正規化して類似度計算
        concat_emb = F.normalize(concat_emb, p=2, dim=1)
        concat_proto = F.normalize(concat_proto, p=2, dim=1)
        similarities = F.linear(concat_emb, concat_proto).numpy()

        self.logger.info(f"Similarities shape: {similarities.shape}")

        # 後処理
        if self.cfg.exp.use_postprocess:
            preds = self._run_postprocess(similarities, test_df)
        else:
            max_indices = similarities.argmax(axis=1)
            preds = max_indices.tolist()

        unknown_count = sum(1 for p in preds if p == self.cfg.exp.unknown_label)
        self.logger.info(f"Unknown players detected: {unknown_count}/{len(preds)}")

        return preds

    def _predict_average(self, loader, test_df):
        """Average方式: 全dir・全Foldの埋め込みとプロトタイプを平均"""
        self.logger.info(
            f"Using average ensemble: {len(self.models_per_dir)} directories"
        )

        all_embeddings = []
        all_prototypes = []

        for key in sorted(self.models_per_dir.keys()):
            models = self.models_per_dir[key]
            for model in models:
                if self.cfg.exp.use_tta:
                    emb = self._extract_embeddings_tta(model, loader)
                else:
                    emb = self._extract_embeddings(model, loader)
                all_embeddings.append(emb)
            all_prototypes.append(self.prototypes_per_dir[key])

        # 全て平均
        avg_emb = F.normalize(torch.stack(all_embeddings).mean(dim=0), p=2, dim=1)
        avg_proto = F.normalize(torch.stack(all_prototypes).mean(dim=0), p=2, dim=1)

        similarities = F.linear(avg_emb, avg_proto).numpy()

        if self.cfg.exp.use_postprocess:
            preds = self._run_postprocess(similarities, test_df)
        else:
            max_indices = similarities.argmax(axis=1)
            preds = max_indices.tolist()

        return preds

    @torch.no_grad()
    def _extract_embeddings(self, model, loader):
        """埋め込み抽出"""
        model.eval()
        embeddings = []
        for batch in loader:
            images = batch["image"].to(self.device, non_blocking=True)
            emb = model.get_embedding(images)
            embeddings.append(emb.cpu())
        return torch.cat(embeddings, dim=0)

    @torch.no_grad()
    def _extract_embeddings_tta(self, model, loader):
        """TTA付き埋め込み抽出"""
        model.eval()
        scales = self.cfg.exp.tta_scales or [1.0]
        all_embeddings = []

        for batch in loader:
            images = batch["image"].to(self.device, non_blocking=True)
            tta_embeddings = []

            for scale in scales:
                if scale != 1.0:
                    orig_size = images.shape[-2:]
                    new_size = (int(orig_size[0] * scale), int(orig_size[1] * scale))
                    scaled = F.interpolate(
                        images, size=new_size, mode="bilinear", align_corners=False
                    )
                    scaled = F.interpolate(
                        scaled, size=orig_size, mode="bilinear", align_corners=False
                    )
                else:
                    scaled = images

                tta_embeddings.append(model.get_embedding(scaled))

                if self.cfg.exp.tta_hflip:
                    flipped = torch.flip(scaled, dims=[-1])
                    tta_embeddings.append(model.get_embedding(flipped))

            avg_emb = torch.stack(tta_embeddings, dim=0).mean(dim=0)
            all_embeddings.append(avg_emb.cpu())

        return torch.cat(all_embeddings, dim=0)

    def _run_postprocess(self, similarities, test_df):
        """後処理パイプライン（OOFはoof_source_dirsから取得）"""
        if self.cfg.exp.use_ilp_postprocess:
            # ILP後処理を使用
            preds = run_ilp_postprocess_pipeline(
                similarities=similarities,
                bbox_df=test_df,
                mu=self.cfg.exp.ilp_mu,
                ilp_max_dist=self.cfg.exp.ilp_max_dist,
                ilp_normalize_coords=self.cfg.exp.ilp_normalize_coords,
                unknown_label=self.cfg.exp.unknown_label,
                logger=self.logger,
            )
            return preds.tolist()
        else:
            # 既存の後処理パイプライン
            self.logger.info("Using post-processing pipeline")

            oof_similarities = None
            oof_labels = None

            oof_dirs = self.cfg.exp.oof_source_dirs or []

            if oof_dirs:
                all_oof_sims = []
                all_oof_labels = []
                for oof_dir_str in oof_dirs:
                    from pathlib import Path

                    oof_dir = Path(oof_dir_str)
                    oof_files = list(oof_dir.glob("oof_fold_*.pt"))
                    for oof_path in oof_files:
                        oof_data = torch.load(
                            oof_path, map_location="cpu", weights_only=False
                        )
                        all_oof_sims.append(oof_data["similarities"])
                        all_oof_labels.append(oof_data["labels"])
                        self.logger.info(f"Loaded OOF: {oof_path}")

                if all_oof_sims:
                    oof_similarities = np.concatenate(all_oof_sims, axis=0)
                    oof_labels = np.concatenate(all_oof_labels, axis=0)
                    self.logger.info(f"OOF data: {oof_similarities.shape[0]} samples")

            if oof_similarities is None:
                self.logger.warning("OOF files not found, using default thresholds")

            preds, _ = run_postprocess_pipeline(
                similarities=similarities,
                bbox_df=test_df,
                oof_similarities=oof_similarities,
                oof_labels=oof_labels,
                per_class_thresholds=self.cfg.exp.per_class_thresholds,
                use_spatial_validation=self.cfg.exp.use_spatial_validation,
                spatial_distance_threshold=self.cfg.exp.spatial_distance_threshold,
                threshold_search_steps=self.cfg.exp.threshold_search_steps,
                unknown_label=self.cfg.exp.unknown_label,
                logger=self.logger,
            )
            return preds.tolist()

    def _save_submission(self, preds, test_df):
        """submission保存"""
        self.logger.info(f"predictions: {len(preds)}")

        submission = pd.DataFrame({"label_id": preds})
        submission_path = self.cfg.env.exp_output_dir / "submission.csv"
        submission.to_csv(submission_path, index=False)
        self.logger.info(f"submission saved: {submission_path}")

        self.logger.info("Prediction distribution:")
        self.logger.info(pd.Series(preds).value_counts().sort_index())

        if len(submission) != len(test_df):
            raise ValueError("Submission length does not match test data length")


def ensemble_inference_main(cfg, logger):
    """アンサンブル推論メイン関数"""
    predictor = EnsemblePredictor(cfg, logger)
    predictor.run()
