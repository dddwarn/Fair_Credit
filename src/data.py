import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from typing import Tuple
from config import RAW_DATA_PATH, FEATURES_NUMERICAL, FEATURES_CATEGORICAL, TARGET, RANDOM_SEED

def load_raw_data() -> pd.DataFrame:
    """加载原始数据，增加异常处理"""
    try:
        df = pd.read_csv(RAW_DATA_PATH)
        print(f"数据加载成功: {df.shape}")
        return df
    except FileNotFoundError:
        raise FileNotFoundError(f"数据文件未找到: {RAW_DATA_PATH}")

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """数据清洗"""
    rename_map = {
        "X1": "LIMIT_BAL", "X2": "SEX", "X3": "EDUCATION", 
        "X4": "MARRIAGE", "Y": "default_payment_next_month"
    }
    df = df.rename(columns=rename_map).drop(columns=["Unnamed: 0"], errors="ignore")
    
    # 数据质量检查
    print(f"数据清洗后形状: {df.shape}")
    print(f"目标变量分布:\n{df[TARGET].value_counts(normalize=True)}")
    
    return df

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """特征工程"""
    # 账单金额差异
    for i in range(1, 6):
        bill_curr = f"BILL_AMT{i}"
        bill_next = f"BILL_AMT{i+1}"
        if bill_curr in df and bill_next in df:
            df[f"BILL_DIFF{i}"] = df[bill_curr] - df[bill_next]
    
    # 支付比例
    for i in range(1, 7):
        bill_amt = f"BILL_AMT{i}"
        pay_amt = f"PAY_AMT{i}"
        if bill_amt in df and pay_amt in df:
            # 避免除零，使用 clip 处理极端值
            denominator = df[bill_amt].replace(0, 1)  # 账单为0时设为1
            df[f"PAY_RATIO{i}"] = (df[pay_amt] / denominator).clip(0, 2)  # 限制在合理范围
    
    return df

def split_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """数据集分割"""
    df = add_features(df)
    
    # 动态获取新特征
    new_features = [col for col in df.columns 
                   if col.startswith(("BILL_DIFF", "PAY_RATIO"))]
    
    all_features = [col for col in FEATURES_NUMERICAL + FEATURES_CATEGORICAL + new_features 
                   if col in df.columns]
    
    print(f"使用的特征数量: {len(all_features)}")
    print(f"数值特征: {len([f for f in all_features if f in FEATURES_NUMERICAL])}")
    print(f"类别特征: {len([f for f in all_features if f in FEATURES_CATEGORICAL])}")
    print(f"衍生特征: {len(new_features)}")
    
    X, y = df[all_features], df[TARGET]
    y = y.astype(int)
    
    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y)