"""submission用推論スクリプト"""

import pandas as pd
import torch
import torch.nn as nn
import torch.utils.data
import tqdm
from src.datasets import create_dataloader
from src.models import create_model


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: str,
) -> list[int]:
    """予測を生成"""
    model.eval()
    predictions = []

    for batch in tqdm(loader, desc="予測"):
        images = batch["image"].to(device)
        outputs = model(images)
        _, preds = outputs.max(1)
        predictions.extend(preds.cpu().numpy().tolist())

    return predictions


def inference_main():
    cfg = Config()

    # テストデータ読み込み
    test_side = pd.read_csv(cfg.data_dir / "test_meta.csv")
    test_top = pd.read_csv(cfg.data_dir / "test_top_meta.csv")

    print(f"テストsideサンプル数: {len(test_side)}")
    print(f"テストtopサンプル数: {len(test_top)}")

    # モデル作成と重み読み込み
    model = create_model(cfg.model_name, cfg.num_classes, pretrained=False)
    model_path = cfg.output_dir / "best_model.pth"

    if not model_path.exists():
        print(f"モデルが見つかりません: {model_path}")
        print("先にtrain.pyを実行してください!")
        return

    model.load_state_dict(
        torch.load(model_path, map_location=cfg.device, weights_only=True)
    )
    model = model.to(cfg.device)
    print(f"モデルを読み込みました: {model_path}")

    # データローダー作成
    test_side_loader = create_dataloader(
        test_side,
        cfg.image_dir,
        cfg.img_size,
        cfg.batch_size,
        cfg.num_workers,
        is_train=False,
        is_test=True,
    )
    test_top_loader = create_dataloader(
        test_top,
        cfg.image_dir,
        cfg.img_size,
        cfg.batch_size,
        cfg.num_workers,
        is_train=False,
        is_test=True,
    )

    # 予測
    preds_side = predict(model, test_side_loader, cfg.device)
    preds_top = predict(model, test_top_loader, cfg.device)

    print(f"side予測数: {len(preds_side)}")
    print(f"top予測数: {len(preds_top)}")

    # submission作成（sample_submissionに従いsideのみ）
    submission = pd.DataFrame({"label_id": preds_side})
    submission_path = cfg.output_dir / "submission.csv"
    submission.to_csv(submission_path, index=False)
    print(f"submissionを保存: {submission_path}")

    # 全予測も保存
    full_submission = pd.DataFrame({"label_id": preds_side + preds_top})
    full_submission.to_csv(cfg.output_dir / "submission_full.csv", index=False)

    # 予測分布を表示
    print("\n予測分布 (side):")
    print(pd.Series(preds_side).value_counts().sort_index())
