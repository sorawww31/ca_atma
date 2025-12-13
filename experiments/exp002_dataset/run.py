import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import hydra
from dotenv import load_dotenv
from hydra.core.config_store import ConfigStore
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from src.config import ExpConfig
from src.predect import inference_main
from src.preprocess import preprocess_crops
from src.train import train_main

import wandb
from utils.env import EnvConfig
from utils.logger import get_logger

load_dotenv()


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
    LOGGER.info("Config: %s", cfg)


def init_directories(cfg: Config):
    cfg.env.input_dir = cfg.env.input_dir / "atmacup22"

    this_file_path = Path(__file__).resolve()
    cfg.env.output_dir = this_file_path.parent / "output"
    cfg.env.exp_output_dir = cfg.env.output_dir / HydraConfig.get().runtime.choices.exp
    output_dir = cfg.env.exp_output_dir
    os.makedirs(output_dir, exist_ok=True)

    cfg.exp.image_dir = cfg.env.input_dir / "images"
    cfg.exp.crop_dir = cfg.env.input_dir / "train_crops"
    cfg.exp.test_crop_dir = cfg.env.input_dir / "crops"
    return cfg


@hydra.main(version_base=None, config_path=".", config_name="config")
def main(
    cfg: Config,
) -> None:  # Duck typing: cfgは実際にはDictConfigだが、Configクラスのように扱える
    global LOGGER

    exp_name = f"{Path(sys.argv[0]).parent.name}/{HydraConfig.get().runtime.choices.exp}"  # e.g. 000_sample/default

    cfg = init_directories(cfg)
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
    if cfg.exp.use_crops and not cfg.exp.crop_dir.exists():
        preprocess_crops(
            csv_path=cfg.env.input_dir / "train_meta.csv",
            image_dir=cfg.exp.image_dir,
            output_dir=cfg.exp.crop_dir / "train",
            LOGGER=LOGGER,
            num_workers=cfg.exp.num_workers,
        )

        # テストデータが存在する場合は処理
        test_csv = cfg.env.input_dir / "test_meta.csv"
        if test_csv.exists():
            preprocess_crops(
                csv_path=test_csv,
                image_dir=cfg.exp.image_dir,
                output_dir=cfg.exp.crop_dir / "test",
                LOGGER=LOGGER,
                num_workers=cfg.exp.num_workers,
            )

    if not cfg.exp.only_predict:
        train_main(cfg, LOGGER)
    else:
        LOGGER.info("Only predict mode is enabled")
    inference_main(cfg, LOGGER)


if __name__ == "__main__":
    main()
