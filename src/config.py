import os
import numpy as np
from typing import List

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 路径配置
RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "UCI_Taiwan_Credit.csv")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
FIGURE_DIR = os.path.join(BASE_DIR, "reports", "figures")
MODEL_OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# 确保目录存在
for dir_path in [PROCESSED_DIR, FIGURE_DIR, MODEL_OUTPUT_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# 特征定义 - 使用明确的类型注解
FEATURES_CATEGORICAL: List[str] = [
    "SEX", "EDUCATION", "MARRIAGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"
]

FEATURES_NUMERICAL: List[str] = [
    "LIMIT_BAL", "AGE",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", 
    "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", 
    "PAY_AMT5", "PAY_AMT6"
]

TARGET: str = "default_payment_next_month"

# 模型选择指标
SELECTION_METRIC: str = "auc"  # 'auc' / 'f1' / 'rec' / 'pre' / 'acc'

# 阈值搜索配置
THRESH_OBJECTIVE: str = "f1"  # 'f1' / 'recall_at_precision' / 'precision_at_recall'
THRESH_MIN_PRECISION: float = 0.70
THRESH_MIN_RECALL: float = 0.70

# 交叉验证配置
CV_FOLDS: int = 5
N_ITER_RANDOM_SEARCH: int = 20