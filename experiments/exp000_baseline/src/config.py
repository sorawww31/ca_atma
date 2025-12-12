from dataclasses import dataclass, field


# LightGBMのパラメータを定義
@dataclass
class LgbmParams:
    objective: str = "binary"
    metric: str = "auc"
    n_estimators: int = 1000
    learning_rate: float = 0.05
    num_leaves: int = 31
    max_depth: int = -1
    colsample_bytree: float = 0.8
    subsample: float = 0.8
    reg_alpha: float = 0.1
    reg_lambda: float = 0.1
    verbose: int = -1


@dataclass
class LgbmConfig:
    params: LgbmParams = field(default_factory=LgbmParams)
    early_stopping_rounds: int = 50
