import timm
import torch
import torch.nn as nn


class PlayerClassifier(nn.Module):
    """選手再識別用CNN分類器"""

    def __init__(
        self,
        model_name: str = "resnet18",
        num_classes: int = 11,
        pretrained: bool = True,
    ):
        super().__init__()
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def create_model(
    model_name: str = "resnet18",
    num_classes: int = 11,
    pretrained: bool = True,
) -> PlayerClassifier:
    """モデルインスタンスを作成"""
    return PlayerClassifier(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained,
    )
