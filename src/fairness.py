"""
fairness.py —— 通用版本（不依赖 fairlearn 参数）
手动计算各敏感群体下的 selection_rate / false_positive_rate 差距。
"""

import numpy as np
import pandas as pd

def fairness_gaps(y_true, y_pred, sensitive):
    """
    计算公平性差距：
      sel_gap = 各群体 selection_rate(预测为1的比例) 最大差
      fpr_gap = 各群体 false_positive_rate(误报率) 最大差
    参数:
        y_true: 实际标签 (array-like)
        y_pred: 模型预测标签 (array-like, 0或1)
        sensitive: 敏感属性列，如 X_test["SEX"]
    返回:
        (sel_gap, fpr_gap)
    """
    df = pd.DataFrame({"y_true": y_true, "y_pred": y_pred, "group": sensitive})

    groups = df["group"].unique()
    sel_rates = []
    fpr_rates = []

    for g in groups:
        sub = df[df["group"] == g]
        # selection_rate: 被预测为1的比例
        sel = (sub["y_pred"] == 1).mean()

        # false positive rate: 真实为0却预测为1的比例
        neg = sub[sub["y_true"] == 0]
        fpr = (neg["y_pred"] == 1).mean() if len(neg) > 0 else 0.0

        sel_rates.append(sel)
        fpr_rates.append(fpr)

    sel_gap = float(max(sel_rates) - min(sel_rates))
    fpr_gap = float(max(fpr_rates) - min(fpr_rates))
    return sel_gap, fpr_gap
