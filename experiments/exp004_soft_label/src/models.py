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
        img_size: int = 224,
    ):
        super().__init__()
        try:
            self.backbone = timm.create_model(
                model_name,
                pretrained=pretrained,
                num_classes=num_classes,
                img_size=img_size,
            )
        except (TypeError, Exception) as e:
            # img_sizeがサポートされていないモデルの場合、img_sizeなしで再試行
            if "img_size" in str(e) or "unexpected keyword argument" in str(e):
                self.backbone = timm.create_model(
                    model_name,
                    pretrained=pretrained,
                    num_classes=num_classes,
                )
            else:
                # その他の例外は再発生
                raise

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def create_model(
    model_name: str = "resnet18",
    num_classes: int = 11,
    pretrained: bool = True,
    img_size: int = 224,
) -> PlayerClassifier:
    """モデルインスタンスを作成"""
    return PlayerClassifier(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained,
        img_size=img_size,
    )
