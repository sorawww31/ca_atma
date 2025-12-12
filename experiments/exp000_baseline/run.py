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
from src.config import LgbmConfig
from src.train import train

from utils.env import EnvConfig
from utils.logger import get_logger

load_dotenv()


LOGGER = None


####################
# Config 設定
####################
@dataclass
class ExpConfig:
    # パス設定
    data_dir: str = "/kaggle/input/atmacup22"
    image_dir: str = "/kaggle/input/atmacup22/images"
    crop_dir: str = "/kaggle/dataset/crops"  # 事前クロップ済み画像
    output_dir: str = "/kaggle/output"
    use_crops: bool = True  # 事前クロップ済み画像を使用（高速化）

    # モデル設定
    model_name: str = "resnet18"
    num_classes: int = 11  # label_id 0-10
    pretrained: bool = True
    img_size: int = 224

    # 学習設定
    batch_size: int = 128
    num_workers: int = 8
    epochs: int = 20
    lr: float = 1e-3
    weight_decay: float = 1e-4

    # 検証設定
    val_ratio: float = 0.2
    seed: int = 42

    # デバイス
    device: str = "cuda"

    debug: bool = False
    seed: int = 42
    folds: list = field(default_factory=lambda: [0, 1, 2, 3, 4])
    n_splits: int = 5
    wandb_project_name: str = os.getenv("COMPETITION")
    use_wandb: bool = True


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


@hydra.main(version_base=None, config_path=".", config_name="config")
def main(
    cfg: Config,
) -> None:  # Duck typing: cfgは実際にはDictConfigだが、Configクラスのように扱える
    print(cfg)

    if os.getenv("EXPNUM") is None:
        exp_name = f"{Path(sys.argv[0]).parent.name}/{HydraConfig.get().runtime.choices.exp}"  # e.g. exp000_sample/default
    else:
        exp_name = f"{os.getenv('EXPNUM')}/{HydraConfig.get().runtime.choices.exp}"  # e.g. exp000/default
    output_dir = Path(cfg.env.exp_output_dir) / exp_name
    os.makedirs(output_dir, exist_ok=True)
    print(f"output_dir: {output_dir}")

    global LOGGER
    LOGGER = get_logger(__name__, output_dir)
    LOGGER.info("Start")

    log_config(cfg)

    wandb.init(
        project=cfg.exp.wandb_project_name,
        name=exp_name,
        notes=", ".join(HydraConfig.get().overrides.task),  # オーバーライドの内容
        config=OmegaConf.to_container(cfg.exp, resolve=True),
        mode="disabled" if cfg.exp.debug or not cfg.exp.use_wandb else "online",
    )

    models = train(cfg, LOGGER)


if __name__ == "__main__":
    main()
