"""共通ユーティリティ関数

重複コードを統合:
- worker_init_fn: DataLoaderワーカー初期化
- set_seed: 乱数シード設定
- get_frame_key: フレーム識別キー生成
- get_image_path: 画像パス生成
- load_image: キャッシュ付き画像読み込み
"""

import os
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.nn.modules.batchnorm import _BatchNorm


def worker_init_fn(worker_id: int) -> None:
    """DataLoaderのワーカー初期化関数（再現性確保用）

    各ワーカーで異なるが決定的なシードを設定する。
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """乱数シードを設定する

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
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # torch.use_deterministic_algorithms(True, warn_only=True)


def get_frame_key(row: pd.Series) -> str:
    """フレームを一意に識別するキーを生成"""
    return f"{row['quarter']}__{row['angle']}__{row['session']:02d}__{row['frame']:02d}"


def get_image_path(row: pd.Series, image_dir: Path) -> Path:
    """行データから画像パスを生成（訓練用）"""
    fname = f"{row['quarter']}__{row['angle']}__{row['session']:02d}__{row['frame']:02d}.jpg"
    return image_dir / fname


def get_image_path_from_rel(row: pd.Series, image_dir: Path) -> Path:
    """行データから画像パスを生成（推論用、rel_path使用）"""
    return image_dir / row["rel_path"]


def load_image(img_path: Path, cache: dict = None) -> np.ndarray:
    """キャッシュ付き画像読み込み

    Args:
        img_path: 画像パス
        cache: 画像キャッシュ辞書（オプション）

    Returns:
        RGB画像のnumpy配列
    """
    path_str = str(img_path)
    if cache is not None and path_str in cache:
        return cache[path_str]

    img = cv2.imread(path_str)
    if img is None:
        raise FileNotFoundError(f"画像を読み込めませんでした: {img_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    if cache is not None:
        cache[path_str] = img

    return img


def get_optimizer(
    model,
    optimizer_name: str,
    scheduler_name: str,
    lr: float,
    weight_decay: float,
    epochs: int,
    num_warmup_steps: int = 0,
    use_sam: bool = False,
    sam_rho: float = 0.05,
    sam_adaptive: bool = False,
):
    """オプティマイザとスケジューラを作成

    Args:
        model: PyTorchモデル
        optimizer_name: オプティマイザ名 ("AdamW" or "Adam")
        scheduler_name: スケジューラ名 ("CosineAnnealingLR")
        lr: 学習率
        weight_decay: 重み減衰
        epochs: エポック数
        num_warmup_steps: ウォームアップステップ数

    Returns:
        (optimizer, scheduler) タプル
    """
    from transformers import get_cosine_schedule_with_warmup

    if optimizer_name == "AdamW":
        base_optimizer = torch.optim.AdamW
    elif optimizer_name == "Adam":
        base_optimizer = torch.optim.Adam
    else:
        raise ValueError(f"Invalid optimizer name: {optimizer_name}")

    if use_sam:
        optimizer = SAM(
            model.parameters(),
            base_optimizer,
            rho=sam_rho,
            adaptive=sam_adaptive,
            lr=lr,
            weight_decay=weight_decay,
        )
    else:
        optimizer = base_optimizer(model.parameters(), lr=lr, weight_decay=weight_decay)
    if scheduler_name == "CosineAnnealingLR":
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=epochs
        )
    else:
        raise ValueError(f"Invalid scheduler name: {scheduler_name}")

    return optimizer, scheduler


class SAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        assert rho >= 0.0, f"Invalid rho, should be non-negative: {rho}"

        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super(SAM, self).__init__(params, defaults)

        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)

            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = (
                    (torch.pow(p, 2) if group["adaptive"] else 1.0)
                    * p.grad
                    * scale.to(p)
                )
                p.add_(e_w)  # climb to the local maximum "w + e(w)"

        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.data = self.state[p]["old_p"]  # get back to "w" from "w + e(w)"

        self.base_optimizer.step()  # do the actual "sharpness-aware" update

        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is not None, (
            "Sharpness Aware Minimization requires closure, but it was not provided"
        )
        closure = torch.enable_grad()(
            closure
        )  # the closure should do a full forward-backward pass

        self.first_step(zero_grad=True)
        closure()
        self.second_step()

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][
            0
        ].device  # put everything on the same device, in case of model parallelism
        norm = torch.norm(
            torch.stack(
                [
                    ((torch.abs(p) if group["adaptive"] else 1.0) * p.grad)
                    .norm(p=2)
                    .to(shared_device)
                    for group in self.param_groups
                    for p in group["params"]
                    if p.grad is not None
                ]
            ),
            p=2,
        )
        return norm

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups


def disable_running_stats(model):
    def _disable(module):
        if isinstance(module, _BatchNorm):
            module.backup_momentum = module.momentum
            module.momentum = 0

    model.apply(_disable)


def enable_running_stats(model):
    def _enable(module):
        if isinstance(module, _BatchNorm) and hasattr(module, "backup_momentum"):
            module.momentum = module.backup_momentum

    model.apply(_enable)
