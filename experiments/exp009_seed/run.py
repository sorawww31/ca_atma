import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import hydra
import wandb
from dotenv import load_dotenv
from hydra.core.config_store import ConfigStore
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from src.config import ExpConfig
from src.predect import inference_main
from src.preprocess import preprocess_crops
from src.preprocess_frames import preprocess_frames
from src.train import train_main

from utils.env import EnvConfig
from utils.logger import get_logger

load_dotenv()
import json

LOGGER = None


####################
# Config 設定
####################


@dataclass
class Config:
    env: EnvConfig = field(default_factory=EnvConfig)
    exp: ExpConfig = field(default_factory=ExpConfig)


# hydra用にdefaultを設定
cs = ConfigStore.instance()
cs.store(name="default", group="env", node=EnvConfig)
cs.store(name="default", group="exp", node=ExpConfig)


####################
# 実験用コード
####################
def log_config(cfg: Config) -> None:
    LOGGER.info(
        "Config: %s",
        json.dumps(
            OmegaConf.to_container(cfg.exp, resolve=True), indent=4, default=str
        ),
    )


def init_directories(cfg: Config):
    cfg.env.input_dir = cfg.env.input_dir / "atmacup22"

    this_file_path = Path(__file__).resolve()
    cfg.env.output_dir = this_file_path.parent / "output"
    cfg.env.exp_output_dir = cfg.env.output_dir / HydraConfig.get().runtime.choices.exp
    output_dir = cfg.env.exp_output_dir
    os.makedirs(output_dir, exist_ok=True)

    cfg.exp.image_dir = cfg.env.input_dir / "images"
    cfg.exp.crop_dir = cfg.env.input_dir / "train_crops"

    # Frame-based dataset paths
    cfg.exp.frame_crop_dir = cfg.env.input_dir / "frame_crops"
    cfg.exp.frame_metadata_path = cfg.exp.frame_crop_dir / "frame_metadata.json"

    # IoU層別検証クロップのパス
    cfg.exp.preprocessed_iou_dir = cfg.exp.crop_dir / "val_iou"

    return cfg


def debug_cfg(cfg):
    if cfg.exp.debug:
        cfg.exp.epochs = 3
        cfg.exp.model_name = "resnet18"
        cfg.exp.batch_size = 16
        cfg.exp.mix_prob = 0
        cfg.exp.folds = [0]
        cfg.exp.use_wandb = False
    return cfg


@hydra.main(version_base=None, config_path=".", config_name="config")
def main(
    cfg: Config,
) -> None:  # Duck typing: cfgは実際にはDictConfigだが、Configクラスのように扱える
    global LOGGER

    exp_name = f"{Path(sys.argv[0]).parent.name}/{HydraConfig.get().runtime.choices.exp}"  # e.g. 000_sample/default

    cfg = init_directories(cfg)
    if cfg.exp.debug:
        cfg = debug_cfg(cfg)

    output_dir = cfg.env.exp_output_dir
    LOGGER = get_logger(__name__, output_dir)
    log_config(cfg)

    wandb.init(
        project=cfg.exp.wandb_project_name,
        name=exp_name,
        notes=", ".join(HydraConfig.get().overrides.task),  # オーバーライドの内容
        config=OmegaConf.to_container(cfg.exp, resolve=True),
        mode="disabled" if cfg.exp.debug or not cfg.exp.use_wandb else "online",
    )

    if not cfg.exp.only_predict:
        # 従来のbbox単位クロップ（検証データ用に必要）
        if cfg.exp.use_crops and not cfg.exp.skip_preprocess:
            preprocess_crops(
                csv_path=cfg.env.input_dir / "train_meta.csv",
                image_dir=cfg.exp.image_dir,
                output_dir=cfg.exp.crop_dir / "train",
                LOGGER=LOGGER,
                num_workers=cfg.exp.num_workers,
                iou_thr=cfg.exp.nms_iou_thr,
            )

        # フレームベースのクロップ（訓練データ用）
        if cfg.exp.use_frame_dataset and not cfg.exp.skip_preprocess:
            preprocess_frames(
                csv_path=cfg.env.input_dir / "train_meta.csv",
                image_dir=cfg.exp.image_dir,
                output_dir=cfg.exp.frame_crop_dir,
                metadata_path=cfg.exp.frame_metadata_path,
                LOGGER=LOGGER,
                min_size=cfg.exp.img_size,
                num_workers=cfg.exp.num_workers,
                iou_thr=cfg.exp.nms_iou_thr,
            )

        # IoU層別検証用クロップ（事前生成で高速化）
        if cfg.exp.use_multi_crop_val and not cfg.exp.skip_preprocess:
            from src.datasets_frame import load_frame_metadata
            from src.preprocess_iou_crops import preprocess_iou_crops

            # 出力ディレクトリ設定
            cfg.exp.preprocessed_iou_dir = cfg.exp.crop_dir / "val_6Iou"

            # frame_metadataを読み込み
            frame_metadata = load_frame_metadata(cfg.exp.frame_metadata_path)
            LOGGER.info(f"Preprocessing IoU crops to: {cfg.exp.preprocessed_iou_dir}")

            preprocess_iou_crops(
                metadata_dict=frame_metadata,
                frame_crop_dir=cfg.exp.frame_crop_dir,
                output_dir=cfg.exp.preprocessed_iou_dir,
                seed=cfg.exp.seed,
            )

        train_main(cfg, LOGGER)
    else:
        LOGGER.info("Only predict mode is enabled")
    inference_main(cfg, LOGGER)


if __name__ == "__main__":
    main()
