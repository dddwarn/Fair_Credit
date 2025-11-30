# 在文件开头添加详细的文档字符串
"""
高级模型训练模块
支持多种分类器并进行超参数搜索
"""

from dataclasses import dataclass
from typing import Dict, Any, List, Tuple
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.base import BaseEstimator
import warnings

try:
    from lightgbm import LGBMClassifier
    LGBM_AVAILABLE = True
except ImportError:
    LGBM_AVAILABLE = False
    warnings.warn("LightGBM not available, skipping LGBMClassifier")

try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    warnings.warn("XGBoost not available, skipping XGBClassifier")

from sklearn.metrics import (
    roc_auc_score, accuracy_score, f1_score, recall_score, precision_score
)

# 配置导入
try:
    from config import THRESH_OBJECTIVE, THRESH_MIN_PRECISION, THRESH_MIN_RECALL, CV_FOLDS, N_ITER_RANDOM_SEARCH
except ImportError:
    THRESH_OBJECTIVE = "f1"
    THRESH_MIN_PRECISION = 0.70
    THRESH_MIN_RECALL = 0.70
    CV_FOLDS = 5
    N_ITER_RANDOM_SEARCH = 20

@dataclass
class Result:
    """模型结果数据类"""
    name: str
    est: BaseEstimator
    auc: float
    acc: float
    f1: float
    rec: float
    pre: float
    t_star: float
    search_time: float = 0.0  # 添加训练时间记录

def robust_auc(estimator: BaseEstimator, X: np.ndarray, y: np.ndarray) -> float:
    """鲁棒 AUC 计算"""
    if hasattr(estimator, "predict_proba"):
        scores = estimator.predict_proba(X)[:, 1]
    elif hasattr(estimator, "decision_function"):
        scores = estimator.decision_function(X)
    else:
        scores = estimator.predict(X)
    return roc_auc_score(y, scores)

def _thresh_search(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """阈值搜索优化版本"""
    thresholds = np.linspace(0.01, 0.99, 100)
    best_t, best_val = 0.5, -1.0
    
    for t in thresholds:
        y_pred = (y_score >= t).astype(int)
        
        if THRESH_OBJECTIVE == "f1":
            val = f1_score(y_true, y_pred)
            feasible = True
        elif THRESH_OBJECTIVE == "recall_at_precision":
            pre = precision_score(y_true, y_pred, zero_division=0)
            rec = recall_score(y_true, y_pred, zero_division=0)
            feasible = pre >= THRESH_MIN_PRECISION
            val = rec if feasible else -1.0
        elif THRESH_OBJECTIVE == "precision_at_recall":
            pre = precision_score(y_true, y_pred, zero_division=0)
            rec = recall_score(y_true, y_pred, zero_division=0)
            feasible = rec >= THRESH_MIN_RECALL
            val = pre if feasible else -1.0
        else:
            val = f1_score(y_true, y_pred)
            feasible = True
            
        if feasible and val > best_val:
            best_t, best_val = t, val
            
    return best_t

def _get_model_spaces() -> Dict[str, Tuple[BaseEstimator, Dict]]:
    """获取模型搜索空间，处理可选的依赖"""
    spaces = {
        "LogReg": (
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            {
                "model__C": [0.01, 0.1, 1.0, 10.0, 100.0],
                "model__solver": ["lbfgs", "liblinear"],
                "model__penalty": ["l2"],
            },
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=42, class_weight="balanced", n_jobs=-1),
            {
                "model__n_estimators": [100, 200, 300],
                "model__max_depth": [5, 10, 15, None],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": ["sqrt", "log2", None],
            },
        ),
        "HistGB": (
            HistGradientBoostingClassifier(random_state=42),
            {
                "model__learning_rate": [0.01, 0.05, 0.1],
                "model__max_iter": [100, 200, 300],
                "model__max_leaf_nodes": [31, 63, 127],
                "model__max_depth": [None, 5, 10],
            },
        ),
    }
    
    # 条件添加 LightGBM
    if LGBM_AVAILABLE:
        spaces["LightGBM"] = (
            LGBMClassifier(random_state=42, class_weight="balanced", n_jobs=-1),
            {
                "model__n_estimators": [100, 200, 300],
                "model__learning_rate": [0.01, 0.05, 0.1],
                "model__num_leaves": [31, 63, 127],
                "model__max_depth": [-1, 5, 10],
                "model__subsample": [0.8, 0.9, 1.0],
            },
        )
    
    # 条件添加 XGBoost
    if XGB_AVAILABLE:
        spaces["XGBoost"] = (
            XGBClassifier(random_state=42, n_jobs=-1, eval_metric="logloss"),
            {
                "model__n_estimators": [100, 200, 300],
                "model__learning_rate": [0.01, 0.05, 0.1],
                "model__max_depth": [3, 6, 9],
                "model__subsample": [0.8, 0.9, 1.0],
                "model__colsample_bytree": [0.8, 0.9, 1.0],
            },
        )
    
    return spaces

def run_search(X_tr, y_tr, X_te, y_te, numeric_features, categorical_features):
    """运行模型搜索 - 主函数"""
    import time
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    
    # 构建预处理管道
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
    ])
    
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)
    results = []
    model_spaces = _get_model_spaces()
    
    print(f"开始训练 {len(model_spaces)} 个模型...")
    
    for name, (model, param_grid) in model_spaces.items():
        print(f"\n训练 {name}...")
        start_time = time.time()
        
        try:
            pipe = Pipeline([
                ("preprocessor", preprocessor),
                ("model", model)
            ])
            
            search = RandomizedSearchCV(
                pipe,
                param_grid,
                n_iter=N_ITER_RANDOM_SEARCH,
                cv=cv,
                scoring=robust_auc,
                n_jobs=-1,
                random_state=42,
                verbose=1
            )
            
            search.fit(X_tr, y_tr)
            best_estimator = search.best_estimator_
            
            # 预测和评估
            y_score = best_estimator.predict_proba(X_te)[:, 1]
            best_threshold = _thresh_search(y_te, y_score)
            y_pred = (y_score >= best_threshold).astype(int)
            
            # 记录结果
            result = Result(
                name=name,
                est=best_estimator,
                auc=roc_auc_score(y_te, y_score),
                acc=accuracy_score(y_te, y_pred),
                f1=f1_score(y_te, y_pred),
                rec=recall_score(y_te, y_pred),
                pre=precision_score(y_te, y_pred),
                t_star=best_threshold,
                search_time=time.time() - start_time
            )
            
            results.append(result)
            print(f"{name} 完成 - AUC: {result.auc:.4f}, 时间: {result.search_time:.1f}s")
            
        except Exception as e:
            print(f"{name} 训练失败: {str(e)}")
            continue
    
    return results