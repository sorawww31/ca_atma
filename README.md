<!--
Where: README.md
What: Project overview, experiment timeline, and exp013 usage.
Why: Help collaborators reproduce runs and understand experiment evolution.
-->
# atmaCup22

## 概要
- Docker + Hydra で実験を再現可能に管理
- `experiments/expNNN_name/` ごとに major 実験を分離し、`exp/*.yaml` で minor を切り替える
- データは `input/atmacup22/` 配下、出力は各実験の `output/{minor}` 配下を想定

## コンペ情報
- 名称: CA x atmaCup 3rd（atmaCup22）
- 期間: 2025/12/14 00:00 〜 2025/12/21 16:00
- 評価指標: Macro F1 Score
- 参加規模: チーム 241 / 提出 2564 / ディスカッション 30
- データソース: atmaCup22_2nd.zip（39.8 MB）

## コンペ概要（詳細）
### 目的
- 試合動画から切り出した静止画に対して、BBox に写っている選手IDを予測する
- 入力: 画像 + BBox（位置情報）
- 出力: 選手ID（label_id）、未知は -1

### データ構成
- 学習データ: 試合の完全画像（side/top）+ `train_meta.csv`
- テストデータ: BBox 切り抜き画像 + `test_meta.csv` + `sample_submission.csv`


## 成績
- 全体: 16位
- 学生: 3位

## セットアップと実行
```sh
cp .env.example .env
make build
make bash exp=013

# コンテナ内で
python run.py exp=debug
```
ルートから直接実行する場合:
```sh
python experiments/exp013_neo/run.py exp=debug
```

## 実験サマリ (exp000-exp012)
- exp000_baseline: ResNet18 の最小構成（ハードラベル・非Mixup）
- exp001_mixup: Mixup + SoftTargetCrossEntropy で学習を安定化
- exp002_dataset: 予測用 `rel_path` 対応などデータセット周りの拡張
- exp003_nms_alpha: フレーム単位NMSと IoU 閾値の調整導入
- exp004_soft_label: フレームベースのソフトラベル学習 + SoftLabelMixup
- exp005_postprocess: ArcFace 埋め込み + プロトタイプ推論（未知ラベル閾値）
- exp006_tta: TTA と後処理（クラス別閾値・空間整合性）
- exp007_lossmixup: ArcFace向け Loss Mixup/CutMix + EfficientNetV2
- exp008_valid: 検証パイプライン強化（player dataset + multi-crop検証オプション）
- exp009_seed: Trainer/Predictor 分離、IoU multi-crop 検証と前処理の強化
- exp010_psuedo: 擬似ラベル学習の反復パイプライン追加
- exp011_metric: SAM/IoU検証/閾値探索と固定のメトリクス改善
- exp012_finale: phase/ensemble モード（phase1/phase2/ensemble）を導入したが、実装がうまくいかず途中で破棄

## exp013_neo
### 特徴
- ArcFace 埋め込み + フレームベース学習
- IoU multi-crop 検証（事前クロップで高速化）
- 擬似ラベル学習（iteration/threshold で制御）
- TTA（hflip + multi-scale）
- 後処理（クラス別閾値、空間整合性、ILP後処理）
- アンサンブル推論（concat/average、OOF参照による閾値最適化）

### 使い方
基本実行（学習 + 推論）:
```sh
make bash exp=013
python run.py exp=debug
```

前処理を有効化（frame_crops / IoU crops を生成）:
```sh
python run.py exp=debug exp.skip_preprocess=false
```

擬似ラベル学習:
```sh
python run.py exp=psuedo
python run.py exp=psuedo_thr
```

アンサンブル推論のみ:
```sh
python run.py exp=ensemble
```
`experiments/exp013_neo/exp/*.yaml` 内の `only_predict`、`ensemble_dirs`、
`oof_source_dirs` を必要に応じて更新する。

### 推奨コマンド（exp013_neo）
コンテナ内からの実行例:
```sh
# 1. 前処理を一度だけ実行（frame_crops / IoU crops 生成）
python run.py exp=debug exp.skip_preprocess=false

# 2. 主要設定で学習 + 推論
python run.py exp=v3m

# 3. 推論のみ（学習済みモデルがある前提）
python run.py exp=v3m exp.only_predict=true

# 4. 擬似ラベル学習
python run.py exp=psuedo_thr

# 5. アンサンブル推論
python run.py exp=ensemble
```

### 主な minor config
- `debug`: 軽量設定（短い epoch、W&B無効化）
- `psuedo*`: 擬似ラベル学習（閾値やseed違い）
- `ensemble`: concat/average アンサンブル推論
- `v3m`/`v3s`/`v20`/`v2s`: 主要なモデル設定のバリエーション

## うまくいった手法まとめ（詳細）
### 学習データと前処理
- ランダム切り抜き: 1フレーム内のランダム領域をクロップして訓練データに追加
- 制約: 最低1人が写る、IoU>=0.5、アスペクト比と面積に下限/上限を設定
- 目視調整: テストデータを見ながらアスペクト比・面積制限をチューニング

### 擬似ラベル
- 類似度 0.95 以上のテストデータを訓練に混ぜて再学習
- 反復学習で pseudo_label を段階的に追加（iteration を回す想定）

### モデルと損失
- ArcFace: 埋め込みベースで学習し、プロトタイプ類似度で推論
- GeM Pooling: 埋め込みの表現力を底上げ
- CutMix: 確率 0.1 で遮蔽/ラベルノイズ耐性を付与
- 損失実装: CrossEntropy を線形結合するシンプル実装が扱いやすい

### CutMix 詳細（効果が高かった理由）
- 距離学習（ArcFace）と Mix 系拡張は相性が悪くなりやすいため、確率を低めに固定
- 「優しめ CutMix（p=0.1）」にすることで、遮蔽やラベルノイズへの耐性が上がった
- 実装は線形結合だけで済むが、勾配を2系統持つため GPU メモリ消費は増える
- 線形結合しても結果が変わらない損失関数に限る（例: CrossEntropy）

```python
outputs_a = model(mixed_images, labels_a)
outputs_b = model(mixed_images, labels_b)
loss = lam * criterion(outputs_a, labels_a) + (1 - lam) * criterion(outputs_b, labels_b)
```

### データ拡張
- horizontal flip, cutout などの軽量拡張を併用
- Mixup は効果が薄く、Manifold Mixup は未検証

### 検証
- IoU = 1.0, 0.9, ... 0.5 の事前クロップを用意し層別で検証
- 6枚平均と IoU 0.5 の指標が LB と相関（終盤は相関が弱まり気味）

### 推論と後処理
- 空間整合性: 1フレーム内で同一IDが遠距離に映らない前提で修正
- クラス別閾値: id 0/8 は 0.95、その他は 0.75 を基準（当時の仮説）

### アンサンブル
- EfficientNet B0/B5/V2-B3/V2-s/V2-m を使用
- 各モデルの埋め込みを concat して類似度計算
- seed を変えたモデルを含めて分散を稼ぐ

### 運用と確認
- EDAアプリを改良し、submission.csv を反映して test を目視確認
- 本テンプレートを流用して実験スピードを確保
