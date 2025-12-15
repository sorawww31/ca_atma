"""ソフトラベル対応のMixup/CutMix

timm.data.mixup.Mixupはハードラベル専用のため、
既にソフトラベル（float tensor）の場合はこちらを使用。
"""

import numpy as np
import torch


class SoftLabelMixup:
    """ソフトラベル対応のMixup/CutMix"""

    def __init__(
        self,
        mixup_alpha: float = 0.8,
        cutmix_alpha: float = 1.0,
        prob: float = 1.0,
        switch_prob: float = 0.5,
    ):
        """
        Args:
            mixup_alpha: Mixup用のBeta分布パラメータ
            cutmix_alpha: CutMix用のBeta分布パラメータ
            prob: Mixup/CutMixを適用する確率
            switch_prob: CutMixを選択する確率（残りはMixup）
        """
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.prob = prob
        self.switch_prob = switch_prob

    def __call__(
        self, images: torch.Tensor, soft_labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            images: [B, C, H, W] バッチ画像
            soft_labels: [B, num_classes] ソフトラベル

        Returns:
            mixed_images, mixed_labels
        """
        if np.random.rand() > self.prob:
            return images, soft_labels

        batch_size = images.size(0)
        indices = torch.randperm(batch_size, device=images.device)

        if np.random.rand() < self.switch_prob:
            # CutMix
            lam = np.random.beta(self.cutmix_alpha, self.cutmix_alpha)
            mixed_images, lam = self._cutmix(images, indices, lam)
        else:
            # Mixup
            lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
            mixed_images = lam * images + (1 - lam) * images[indices]

        # ラベルのミックス
        mixed_labels = lam * soft_labels + (1 - lam) * soft_labels[indices]

        return mixed_images, mixed_labels

    def _cutmix(
        self, images: torch.Tensor, indices: torch.Tensor, lam: float
    ) -> tuple[torch.Tensor, float]:
        """CutMix処理"""
        _, _, h, w = images.shape

        # カットする領域のサイズを計算
        cut_rat = np.sqrt(1.0 - lam)
        cut_w = int(w * cut_rat)
        cut_h = int(h * cut_rat)

        # カット領域の中心座標をランダムに決定
        cx = np.random.randint(w)
        cy = np.random.randint(h)

        # カット領域の境界
        bbx1 = np.clip(cx - cut_w // 2, 0, w)
        bby1 = np.clip(cy - cut_h // 2, 0, h)
        bbx2 = np.clip(cx + cut_w // 2, 0, w)
        bby2 = np.clip(cy + cut_h // 2, 0, h)

        # 画像のコピーと領域の置換
        mixed_images = images.clone()
        mixed_images[:, :, bby1:bby2, bbx1:bbx2] = images[indices, :, bby1:bby2, bbx1:bbx2]

        # 実際のλを再計算（カット領域の面積に基づく）
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (w * h))

        return mixed_images, lam
