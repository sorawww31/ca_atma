"""選手再識別用モデル（ArcFace対応版）"""

import math
from typing import Optional

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcFaceHead(nn.Module):
    """メトリック学習のためのArcFaceヘッド。

    ArcFaceとは、顔認識や人物再識別などのタスクで使用される損失関数の一種です。
    正式名称は「Additive Angular Margin Loss」で、特徴量空間において
    クラス間の分離をより明確にするために角度マージンを導入します。

    主な特徴:
    1. 特徴量とクラス重みを単位球面上に正規化
    2. コサイン類似度ベースの分類
    3. 正解クラスに対してのみ角度マージン（m）を追加
    4. スケールファクター（s）で勾配の大きさを調整

    これにより、同じクラスの特徴量は密集し、異なるクラス間の特徴量は
    より大きな角度で分離されるため、識別性能が向上します。

    参考文献: ArcFace: Additive Angular Margin Loss for Deep Face Recognition
    https://arxiv.org/abs/1801.07698
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        s: float = 30.0,
        m: float = 0.5,
        easy_margin: bool = False,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m
        self.easy_margin = easy_margin

        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, x: torch.Tensor, labels: torch.Tensor = None) -> torch.Tensor:
        # 特徴量と重みを正規化
        x_norm = F.normalize(x, p=2, dim=1)
        w_norm = F.normalize(self.weight, p=2, dim=1)

        # コサイン類似度
        cosine = F.linear(x_norm, w_norm)

        if labels is None:
            # 推論モード: コサイン類似度を返す
            return cosine * self.s

        # 訓練モード: 角度マージンを適用
        sine = torch.sqrt(1.0 - torch.clamp(cosine * cosine, 0, 1))
        phi = cosine * self.cos_m - sine * self.sin_m  # cos(theta + m)

        if self.easy_margin:
            phi = torch.where(cosine > 0, phi, cosine)
        else:
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        # ワンホットエンコーディング
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1)

        # ターゲットクラスにのみマージンを適用
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output *= self.s

        return output


class PlayerEmbeddingModel(nn.Module):
    """プレイヤー再識別のための埋め込みヘッド付きCNNモデル。

    このモデルは、プレイヤーの画像から特徴的な埋め込みベクトルを抽出し、
    同じプレイヤーの画像同士は近い埋め込みを、異なるプレイヤーの画像同士は
    遠い埋め込みを生成するように学習されます。

    アーキテクチャ:
    1. バックボーン（CNN）: 画像から高次元特徴量を抽出
    2. 埋め込み層: 特徴量を固定次元の埋め込みベクトルに変換
    3. ArcFaceヘッド: 訓練時に角度マージンを用いた分類損失を計算

    推論時は埋め込みベクトル同士のコサイン類似度を計算して
    プレイヤーの同一性を判定します。

    Args:
        model_name (str): 使用するバックボーンモデル名（timmライブラリ）
        embedding_dim (int): 埋め込みベクトルの次元数
        num_classes (int): 訓練データに含まれるプレイヤー数
        pretrained (bool): ImageNet事前訓練重みを使用するか
        arcface_s (float): ArcFaceのスケールパラメータ
        arcface_m (float): ArcFaceの角度マージンパラメータ
    """

    def __init__(
        self,
        model_name: str = "resnet18",
        embedding_dim: int = 512,
        num_classes: int = 11,
        pretrained: bool = True,
        arcface_s: float = 30.0,
        arcface_m: float = 0.5,
        img_size: int = 224,
        gem_p=None,
    ):
        super().__init__()

        try:
            self.backbone = timm.create_model(
                model_name,
                pretrained=pretrained,
                num_classes=0,
                img_size=img_size,
                drop_rate=0.3,
                drop_path_rate=0.2,
            )
        except (TypeError, Exception) as e:
            # img_sizeがサポートされていないモデルの場合、img_sizeなしで再試行
            if "img_size" in str(e) or "unexpected keyword argument" in str(e):
                self.backbone = timm.create_model(
                    model_name,
                    pretrained=pretrained,
                    num_classes = 0,
                    drop_rate=0.3,
                    drop_path_rate=0.2,
                )
            else:
                # その他の例外は再発生
                raise

        # バックボーンの出力特徴量数を取得
        backbone_out = self.backbone.num_features
        if gem_p is None:
            self.pooling = None
        else:
            self.pooling = GeM(p=gem_p)

        # 埋め込み層（ArcFace論文のBN-Dropout-FC-BN構成）
        self.embedding = nn.Sequential(
            nn.BatchNorm1d(backbone_out),
            nn.Dropout(0.3),
            nn.Linear(backbone_out, embedding_dim, bias=False),
            nn.BatchNorm1d(embedding_dim),
        )

        # 訓練用のArcFaceヘッド
        self.arcface = ArcFaceHead(
            in_features=embedding_dim,
            out_features=num_classes,
            s=arcface_s,
            m=arcface_m,
        )

        self.embedding_dim = embedding_dim

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """正規化された埋め込み特徴量を抽出。"""
        
        if self.pooling is not None:
            features = self.backbone.forward_features(x)
            features = self.pooling(features)
        else:
            features = self.backbone(x)
        embedding = self.embedding(features)
        return F.normalize(embedding, p=2, dim=1)

    def forward(self, x: torch.Tensor, labels: torch.Tensor = None) -> torch.Tensor:
        """順伝播。

        Args:
            x: 入力画像
            labels: ArcFaceマージン用のラベル（推論時はNone）

        Returns:
            訓練時（ラベル提供）: 分類損失用のArcFaceロジット
            推論時（ラベルなし）: 正規化された埋め込み
        """
         # (batch_size, channels, height, width)
        if self.pooling is not None:
            features = self.backbone.forward_features(x) # (batch_size, channels, height, width)
            features = self.pooling(features)
        else:
            features = self.backbone.forward(x) # (batch_size, channels)
        embedding = self.embedding(features) # (batch_size, embedding_dim)

        if labels is not None:
            # 訓練: ArcFaceロジットを返す
            return self.arcface(embedding, labels) # (batch_size, num_classes)
        else:
            # 推論: 正規化された埋め込みを返す
            return F.normalize(embedding, p=2, dim=1) # (batch_size, embedding_dim)


class PlayerClassifier(nn.Module):
    """選手再識別用CNN分類器（従来方式）"""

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


class GeM(nn.Module):
    def __init__(self, p=3, eps=1e-6):
        super(GeM,self).__init__()
        self.p = nn.Parameter(torch.ones(1)*p)
        self.eps = eps

    def forward(self, x):
        return self.gem(x, p=self.p, eps=self.eps)
        
    def gem(self, x, p=3, eps=1e-6):
        return F.avg_pool2d(x.clamp(min=eps).pow(p), (x.size(-2), x.size(-1))).pow(1./p).flatten(1)
        
    def __repr__(self):
        return self.__class__.__name__ + '(' + 'p=' + '{:.4f}'.format(self.p.data.tolist()[0]) + ', ' + 'eps=' + str(self.eps) + ')'

def create_model(
    model_name: str = "resnet18",
    num_classes: int = 11,
    pretrained: bool = True,
    img_size: int = 224,
    use_arcface: bool = False,
    embedding_dim: int = 512,
    arcface_s: float = 30.0,
    arcface_m: float = 0.5,
    gem_p: Optional[float] = None,
) -> nn.Module:
    """モデルインスタンスを作成

    Args:
        model_name: 使用するバックボーンモデル名
        num_classes: クラス数
        pretrained: 事前訓練重みを使用するか
        img_size: 入力画像サイズ
        use_arcface: ArcFaceを使用するか
        embedding_dim: 埋め込み次元（ArcFace使用時）
        arcface_s: ArcFaceのスケールパラメータ
        arcface_m: ArcFaceの角度マージン

    Returns:
        作成されたモデル
    """
    if use_arcface:
        return PlayerEmbeddingModel(
            model_name=model_name,
            embedding_dim=embedding_dim,
            num_classes=num_classes,
            pretrained=pretrained,
            arcface_s=arcface_s,
            arcface_m=arcface_m,
            gem_p=gem_p,
        )
    else:
        return PlayerClassifier(
            model_name=model_name,
            num_classes=num_classes,
            pretrained=pretrained,
            img_size=img_size,
        )
