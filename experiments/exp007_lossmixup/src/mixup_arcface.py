"""ArcFace用のLoss Mixup実装

Loss Mixupは、画像のMixupを行い、損失を混合比率で加重平均して計算する手法。
ArcFaceのように、モデルがラベルを必要とする場合に使用できる。

通常のMixupでは:
    mixed_image = λ * image_a + (1-λ) * image_b
    mixed_label = λ * one_hot_a + (1-λ) * one_hot_b  # ソフトラベル

Loss Mixupでは:
    mixed_image = λ * image_a + (1-λ) * image_b
    logits_a = model(mixed_image, labels_a)  # マージンはlabels_aに適用
    logits_b = model(mixed_image, labels_b)  # マージンはlabels_bに適用
    loss = λ * CE(logits_a, labels_a) + (1-λ) * CE(logits_b, labels_b)

これにより、ArcFaceのハードラベル要件を維持しながらMixupの正則化効果を得られる。
"""

import numpy as np
import torch
import torch.nn as nn


class LossMixup:
    """ArcFace用のLoss Mixup実装クラス

    Args:
        alpha: Mixupのベータ分布パラメータ（デフォルト: 1.0）
        prob: Mixupを適用する確率（デフォルト: 1.0）
    """

    def __init__(
        self,
        alpha: float = 1.0,
        prob: float = 1.0,
    ):
        self.alpha = alpha
        self.prob = prob

    def __call__(
        self, images: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """画像をMixupし、両方のラベルと混合比率を返す

        Args:
            images: 入力画像 [batch_size, C, H, W]
            labels: ハードラベル [batch_size]

        Returns:
            mixed_images: Mixup後の画像 [batch_size, C, H, W]
            labels_a: 元のラベル [batch_size]
            labels_b: シャッフルされたラベル [batch_size]
            lam: 混合比率（float）
        """
        batch_size = images.size(0)

        # Mixupを適用するかどうか
        if np.random.random() > self.prob:
            # Mixupを適用しない場合
            return images, labels, labels, 1.0

        # 混合比率をベータ分布からサンプリング
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1.0

        # ランダムな順序のインデックスを生成
        indices = torch.randperm(batch_size, device=images.device)

        # 画像をMixup
        mixed_images = lam * images + (1 - lam) * images[indices]

        # ラベルを取得
        labels_a = labels
        labels_b = labels[indices]

        return mixed_images, labels_a, labels_b, lam


def train_one_epoch_arcface_mixup(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    mixup_fn: LossMixup,
    device: str,
    model_ema=None,
) -> float:
    """1エポック分の学習（ArcFace + Loss Mixup対応）

    Loss Mixupでは、Mixupされた画像に対して2つのラベルでそれぞれ
    ArcFaceの出力を計算し、損失を混合比率で加重平均する。

    Args:
        model: ArcFaceモデル
        loader: データローダー
        criterion: 損失関数（CrossEntropyLoss）
        optimizer: オプティマイザ
        mixup_fn: Loss Mixup関数
        device: デバイス
        model_ema: EMAモデル（オプション）

    Returns:
        平均損失
    """
    model.train()
    total_loss = 0.0
    num_samples = 0

    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        # Mixupを適用
        if mixup_fn is not None:
            mixed_images, labels_a, labels_b, lam = mixup_fn(images, labels)
        else:
            mixed_images, labels_a, labels_b, lam = images, labels, labels, 1.0

        optimizer.zero_grad()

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

        loss.backward()
        optimizer.step()

        # EMAを更新
        if model_ema is not None:
            model_ema.update(model)

        total_loss += loss.item() * images.size(0)
        num_samples += images.size(0)

    return total_loss / num_samples
