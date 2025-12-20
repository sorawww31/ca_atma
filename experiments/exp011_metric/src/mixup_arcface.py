"""ArcFace用のLoss Mixup/CutMix実装

Loss Mixupは画像を線形に混合し、ArcFace出力の損失を混合比率で加重平均する。
Loss CutMixは矩形領域を入れ替えて同様に2つの損失を重み付けして計算する。
どちらもArcFaceのようにラベルを必要とする損失に適用できる。
"""

import numpy as np
import torch
import torch.nn as nn
from src.utils import SAM, disable_running_stats, enable_running_stats


class LossMixup:
    """ArcFace用のLoss Mixup/CutMixクラス"""

    def __init__(
        self,
        mixup_alpha: float = 1.0,
        cutmix_alpha: float = 0.0,
        prob: float = 1.0,
        switch_prob: float = 0.0,
    ):
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.prob = prob
        self.switch_prob = switch_prob

    def __call__(
        self, images: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """画像をMixup/CutMixし、両方のラベルと混合比率を返す

        Args:
            images: 入力画像 [batch_size, C, H, W]
            labels: ハードラベル [batch_size]

        Returns:
            mixed_images: Mixup後の画像 [batch_size, C, H, W]
            labels_a: 元のラベル [batch_size]
            labels_b: シャッフルされたラベル [batch_size]
            lam: 混合比率（float）
        """
        use_mixup = self.mixup_alpha > 0
        use_cutmix = self.cutmix_alpha > 0

        if np.random.random() > self.prob or (not use_mixup and not use_cutmix):
            return images, labels, labels, 1.0

        apply_cutmix = False
        if use_cutmix and (not use_mixup or np.random.rand() < self.switch_prob):
            apply_cutmix = True

        if apply_cutmix:
            return self._apply_cutmix(images, labels)

        return self._apply_mixup(images, labels)

    def _apply_mixup(
        self, images: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        lam = (
            np.random.beta(self.mixup_alpha, self.mixup_alpha)
            if self.mixup_alpha > 0
            else 1.0
        )
        indices = torch.randperm(images.size(0), device=images.device)
        mixed_images = lam * images + (1 - lam) * images[indices]
        labels_a = labels
        labels_b = labels[indices]
        return mixed_images, labels_a, labels_b, float(lam)

    def _apply_cutmix(
        self, images: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        batch_size = images.size(0)
        # ランダムに並び替えたインデックスを取得
        indices = torch.randperm(batch_size, device=images.device)
        # 混合比率を計算
        lam = (
            np.random.beta(self.cutmix_alpha, self.cutmix_alpha)
            if self.cutmix_alpha > 0
            else 1.0
        )
        bbx1, bby1, bbx2, bby2 = self._rand_bbox(images.size(), lam)
        mixed_images = images.clone()
        mixed_images[:, :, bby1:bby2, bbx1:bbx2] = images[
            indices, :, bby1:bby2, bbx1:bbx2
        ]
        h, w = images.size(2), images.size(3)
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (h * w))
        labels_a = labels
        labels_b = labels[indices]
        return mixed_images, labels_a, labels_b, float(lam)

    @staticmethod
    def _rand_bbox(size: torch.Size, lam: float) -> tuple[int, int, int, int]:
        _, _, h, w = size
        cut_rat = np.sqrt(max(0.0, 1.0 - lam))
        cut_w = max(1, int(w * cut_rat))
        cut_h = max(1, int(h * cut_rat))
        cx = np.random.randint(w)
        cy = np.random.randint(h)
        bbx1 = np.clip(cx - cut_w // 2, 0, w)
        bby1 = np.clip(cy - cut_h // 2, 0, h)
        bbx2 = np.clip(cx + cut_w // 2, 0, w)
        bby2 = np.clip(cy + cut_h // 2, 0, h)
        return int(bbx1), int(bby1), int(bbx2), int(bby2)


def train_one_epoch_arcface_mixup(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    mixup_fn: LossMixup,
    device: str,
    model_ema=None,
    scaler: torch.amp.GradScaler = None,
) -> float:
    """1エポック分の学習（ArcFace + Loss Mixup/CutMix対応 + AMP）

    Mixup/CutMix後の画像に対して2つのラベルでArcFace出力を計算し、
    損失を混合比率で加重平均する。

    Args:
        model: ArcFaceモデル
        loader: データローダー
        criterion: 損失関数（CrossEntropyLoss）
        optimizer: オプティマイザ
        mixup_fn: Loss Mixup/CutMix関数
        device: デバイス
        model_ema: EMAモデル（オプション）
        scaler: GradScaler（AMP用、Noneの場合はAMP無効）

    Returns:
        平均損失
    """
    model.train()
    total_loss = 0.0
    num_samples = 0
    use_amp = scaler is not None

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        # Mixupを適用
        if mixup_fn is not None:
            mixed_images, labels_a, labels_b, lam = mixup_fn(images, labels)
        else:
            mixed_images, labels_a, labels_b, lam = images, labels, labels, 1.0

        optimizer.zero_grad(set_to_none=True)

        # AMP: autocastでFP16計算
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            if lam == 1.0:
                # Mixupなし：標準のArcFace forward
                outputs = model(mixed_images, labels_a)
                loss = criterion(outputs, labels_a)
            else:
                # Loss Mixup: 2つのラベルでそれぞれ損失を計算し、加重平均
                outputs_a = model(mixed_images, labels_a)
                outputs_b = model(mixed_images, labels_b)
                loss = lam * criterion(outputs_a, labels_a) + (1 - lam) * criterion(
                    outputs_b, labels_b
                )

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        # EMAを更新
        if model_ema is not None:
            model_ema.update(model)

        total_loss += loss.item() * images.size(0)
        num_samples += images.size(0)

    return total_loss / num_samples


def train_one_epoch_arcface_mixup_with_sam(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    mixup_fn: LossMixup,
    device: str,
    model_ema=None,
    scaler: torch.amp.GradScaler = None,
) -> float:
    """1エポック分の学習（ArcFace + Loss Mixup/CutMix対応 + SAM + AMP）

    SAM使用時は2ステップ構造で学習する：
    1. enable_running_stats → forward-backward → first_step
    2. disable_running_stats → forward-backward → second_step

    Mixup/CutMix後の画像に対して2つのラベルでArcFace出力を計算し、
    損失を混合比率で加重平均する。

    Args:
        model: ArcFaceモデル
        loader: データローダー
        criterion: 損失関数（CrossEntropyLoss）
        optimizer: オプティマイザ（SAMまたは通常のオプティマイザ）
        mixup_fn: Loss Mixup/CutMix関数
        device: デバイス
        model_ema: EMAモデル（オプション）
        scaler: GradScaler（AMP用、Noneの場合はAMP無効）

    Returns:
        平均損失
    """
    model.train()
    total_loss = 0.0
    num_samples = 0
    use_amp = scaler is not None
    use_sam = isinstance(optimizer, SAM)

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        # Mixupを適用（最初のステップで1回だけ適用）
        if mixup_fn is not None:
            mixed_images, labels_a, labels_b, lam = mixup_fn(images, labels)
        else:
            mixed_images, labels_a, labels_b, lam = images, labels, labels, 1.0

        if use_sam:
            # SAM 1st step: enable running stats
            enable_running_stats(model)
            optimizer.zero_grad(set_to_none=True)
            # first_stepを動的に設定（scaler.stepが呼び出す）
            optimizer.step = optimizer.first_step

            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                if lam == 1.0:
                    # Mixupなし：標準のArcFace forward
                    outputs = model(mixed_images, labels_a)
                    loss = criterion(outputs, labels_a)
                else:
                    # Loss Mixup: 2つのラベルでそれぞれ損失を計算し、加重平均
                    outputs_a = model(mixed_images, labels_a)
                    outputs_b = model(mixed_images, labels_b)
                    loss = lam * criterion(outputs_a, labels_a) + (1 - lam) * criterion(
                        outputs_b, labels_b
                    )

            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            # SAM 2nd step: disable running stats
            optimizer.zero_grad(set_to_none=True)
            disable_running_stats(model)
            # second_stepを動的に設定（scaler.stepが呼び出す）
            optimizer.step = optimizer.second_step

            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                if lam == 1.0:
                    # Mixupなし：標準のArcFace forward
                    outputs = model(mixed_images, labels_a)
                    loss = criterion(outputs, labels_a)
                else:
                    # Loss Mixup: 2つのラベルでそれぞれ損失を計算し、加重平均
                    outputs_a = model(mixed_images, labels_a)
                    outputs_b = model(mixed_images, labels_b)
                    loss = lam * criterion(outputs_a, labels_a) + (1 - lam) * criterion(
                        outputs_b, labels_b
                    )

            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
        else:
            # 通常のオプティマイザの場合
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                if lam == 1.0:
                    # Mixupなし：標準のArcFace forward
                    outputs = model(mixed_images, labels_a)
                    loss = criterion(outputs, labels_a)
                else:
                    # Loss Mixup: 2つのラベルでそれぞれ損失を計算し、加重平均
                    outputs_a = model(mixed_images, labels_a)
                    outputs_b = model(mixed_images, labels_b)
                    loss = lam * criterion(outputs_a, labels_a) + (1 - lam) * criterion(
                        outputs_b, labels_b
                    )

            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

        # EMAを更新
        if model_ema is not None:
            model_ema.update(model)

        # 損失の記録（最初のステップの損失を使用）
        total_loss += loss.item() * images.size(0)
        num_samples += images.size(0)

    return total_loss / num_samples
