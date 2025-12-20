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

        # まず prototypes.pt（Full-data training用）を確認
        single_proto_path = self.cfg.env.exp_output_dir / "prototypes.pt"
        if single_proto_path.exists():
            proto_data = torch.load(
                single_proto_path, map_location="cpu", weights_only=False
            )
            self.prototypes = F.normalize(proto_data["prototypes"], p=2, dim=1)
            self.logger.info(f"Loaded prototypes: {single_proto_path.name}")
            self.logger.info(f"Prototypes shape: {self.prototypes.shape}")
            return

        # Fold形式のプロトタイプを探す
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
        self.logger.info("Using post-processing pipeline")

        # まず現在のexp_output_dirを確認
        oof_paths = list(self.cfg.env.exp_output_dir.glob("oof_fold_*.pt"))

        # なければphase1_output_dirを確認
        if not oof_paths and self.cfg.exp.phase1_output_dir:
            from pathlib import Path

            phase1_dir = Path(self.cfg.exp.phase1_output_dir)
            if phase1_dir.exists():
                oof_paths = list(phase1_dir.glob("oof_fold_*.pt"))
                if oof_paths:
                    self.logger.info(
                        f"Using OOF files from phase1_output_dir: {phase1_dir}"
                    )

        oof_similarities = None
        oof_labels = None

        if oof_paths:
            all_oof_sims = []
            all_oof_labels = []
            for oof_path in oof_paths:
                oof_data = torch.load(oof_path, map_location="cpu", weights_only=False)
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
    - model.pth (または *.pth) をロード
    - prototypes.pt (または prototypes_*.pt) をロード

    各モデルでTTA付き埋め込みを抽出し、concat/averageして推論。
    """

    def __init__(self, cfg, logger):
        self.cfg = cfg
        self.logger = logger
        self.device = cfg.exp.device
        self.models = {}  # {dir_path: model}
        self.prototypes = {}  # {dir_path: prototypes}
        self.model_names = {}  # {dir_path: model_name}

    def run(self):
        """アンサンブル推論メインループ"""
        test_df = pd.read_csv(self.cfg.env.input_dir / "test_meta.csv")
        self.logger.info(f"Test samples: {len(test_df)}")

        # ensemble_dirsからモデルとプロトタイプをロード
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

        # Concat/Averageアンサンブル
        if self.cfg.exp.ensemble_mode == "concat":
            preds = self._predict_concat(test_loader, test_df)
            self.logger.info(f"preds dim: {len(preds)}")
        else:
            preds = self._predict_average(test_loader, test_df)
            self.logger.info(f"preds dim: {len(preds)}")

        self._save_submission(preds, test_df)

    def _load_ensemble_models(self):
        """ensemble_dirsから各モデルをロード"""
        from pathlib import Path

        import yaml

        ensemble_dirs = self.cfg.exp.ensemble_dirs
        if not ensemble_dirs:
            raise ValueError(
                "ensemble_dirs is empty. Please specify model directories."
            )

        self.logger.info(f"Loading {len(ensemble_dirs)} models for ensemble...")

        for dir_path_str in ensemble_dirs:
            dir_path = Path(dir_path_str)
            if not dir_path.exists():
                self.logger.warning(f"Directory not found: {dir_path}")
                continue

            # model_nameをconfig.yamlから取得（存在する場合）
            config_path = dir_path / "config.yaml"
            if config_path.exists():
                with open(config_path) as f:
                    dir_config = yaml.safe_load(f)
                model_name = dir_config.get("model_name", self.cfg.exp.model_name)
            else:
                model_name = self.cfg.exp.model_name

            self.model_names[str(dir_path)] = model_name

            # モデルファイル検索
            model_path = dir_path / "model.pth"
            if not model_path.exists():
                # Fold形式のモデルを探す
                pth_files = list(dir_path.glob("*.pth"))
                if pth_files:
                    model_path = pth_files[0]  # 最初の1つを使用
                else:
                    self.logger.warning(f"No model found in: {dir_path}")
                    continue

            # モデル作成・ロード
            from src.models import create_model

            model = create_model(
                model_name=model_name,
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
            self.models[str(dir_path)] = model

            # プロトタイプロード
            proto_path = dir_path / "prototypes.pt"
            if not proto_path.exists():
                proto_files = list(dir_path.glob("prototypes_*.pt"))
                if proto_files:
                    # 複数Foldの場合は平均
                    protos = []
                    for pf in proto_files:
                        pd_data = torch.load(pf, map_location="cpu", weights_only=False)
                        protos.append(pd_data["prototypes"])
                    prototype = F.normalize(torch.stack(protos).mean(dim=0), p=2, dim=1)
                else:
                    self.logger.warning(f"No prototypes found in: {dir_path}")
                    continue
            else:
                pd_data = torch.load(proto_path, map_location="cpu", weights_only=False)
                prototype = pd_data["prototypes"]

            self.prototypes[str(dir_path)] = prototype
            self.logger.info(f"Loaded: {dir_path.name} (model: {model_name})")

        self.logger.info(f"Total models loaded: {len(self.models)}")

    def _predict_concat(self, loader, test_df):
        """Concat方式のアンサンブル推論"""
        self.logger.info(f"Using concat ensemble mode with {len(self.models)} models")

        # 各モデルの埋め込みを抽出
        all_embeddings = []
        all_prototypes = []

        for key in sorted(self.models.keys()):
            model = self.models[key]
            if self.cfg.exp.use_tta:
                emb = self._extract_embeddings_tta(model, loader)
            else:
                emb = self._extract_embeddings(model, loader)
            all_embeddings.append(emb)
            all_prototypes.append(self.prototypes[key])
            self.logger.info(f"Extracted embeddings from {key}: shape={emb.shape}")

        # Concat
        concat_emb = torch.cat(all_embeddings, dim=1)
        concat_proto = torch.cat(all_prototypes, dim=1)

        self.logger.info(f"Concat embeddings shape: {concat_emb.shape}")
        self.logger.info(f"Concat prototypes shape: {concat_proto.shape}")

        # 類似度計算
        concat_emb = F.normalize(concat_emb, p=2, dim=1)
        concat_proto = F.normalize(concat_proto, p=2, dim=1)
        similarities = F.linear(concat_emb, concat_proto)

        self.logger.info(f"Similarities shape: {similarities.shape}")

        # 後処理
        if self.cfg.exp.use_postprocess:
            preds = self._run_postprocess(similarities.numpy(), test_df)
        else:
            max_sims, max_indices = similarities.max(dim=1)
            preds = max_indices.tolist()

        unknown_count = sum(1 for p in preds if p == self.cfg.exp.unknown_label)
        self.logger.info(f"Unknown players detected: {unknown_count}/{len(preds)}")

        return preds

    def _predict_average(self, loader, test_df):
        """Average方式のアンサンブル推論"""
        self.logger.info(f"Using average ensemble mode with {len(self.models)} models")

        all_embeddings = []
        all_prototypes = []

        for key in sorted(self.models.keys()):
            model = self.models[key]
            if self.cfg.exp.use_tta:
                emb = self._extract_embeddings_tta(model, loader)
            else:
                emb = self._extract_embeddings(model, loader)
            all_embeddings.append(emb)
            all_prototypes.append(self.prototypes[key])

        # Average
        avg_emb = F.normalize(torch.stack(all_embeddings).mean(dim=0), p=2, dim=1)
        avg_proto = F.normalize(torch.stack(all_prototypes).mean(dim=0), p=2, dim=1)

        similarities = F.linear(avg_emb, avg_proto)

        if self.cfg.exp.use_postprocess:
            preds = self._run_postprocess(similarities.numpy(), test_df)
        else:
            max_sims, max_indices = similarities.max(dim=1)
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
        """後処理パイプライン（OOFはoof_source_dirsまたはphase1_output_dirから取得）"""
        self.logger.info("Using post-processing pipeline")

        oof_similarities = None
        oof_labels = None

        # oof_source_dirsからOOFを読み込み
        oof_dirs = self.cfg.exp.oof_source_dirs or []

        # oof_source_dirsがなく、phase1_output_dirがあればそれを使用
        if not oof_dirs and self.cfg.exp.phase1_output_dir:
            from pathlib import Path

            phase1_dir = Path(self.cfg.exp.phase1_output_dir)
            if phase1_dir.exists():
                oof_dirs = [str(phase1_dir)]
                self.logger.info(f"Using OOF from phase1_output_dir: {phase1_dir}")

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
