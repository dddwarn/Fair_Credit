import os
import joblib
import pandas as pd
from typing import NoReturn
from config import FIGURE_DIR, MODEL_OUTPUT_DIR, FEATURES_NUMERICAL, FEATURES_CATEGORICAL, SELECTION_METRIC
from data import load_raw_data, clean_data, split_dataset
from models_advanced import run_search
from evaluation import plot_roc
from fairness import fairness_gaps

def ensure_directories() -> None:
    """确保输出目录存在"""
    os.makedirs(FIGURE_DIR, exist_ok=True)
    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)

def select_best_model(results, metric: str):
    """选择最佳模型"""
    metric_map = {
        'auc': 'auc',
        'f1': 'f1', 
        'rec': 'rec',
        'pre': 'pre',
        'acc': 'acc'
    }
    
    target_metric = metric_map.get(metric, 'auc')
    
    if not results:
        raise ValueError("没有可用的训练结果")
    
    return max(results, key=lambda x: getattr(x, target_metric))

def main() -> None:
    """主流程"""
    print("=== 信用卡违约预测管道开始 ===")
    
    # 1. 准备环境
    ensure_directories()
    
    # 2. 数据加载和处理
    print("\n1. 加载数据...")
    df = load_raw_data()
    df_clean = clean_data(df)
    
    print("\n2. 分割数据集...")
    X_train, X_test, y_train, y_test = split_dataset(df_clean)
    
    print(f"训练集: {X_train.shape}, 测试集: {X_test.shape}")
    
    # 3. 模型训练
    print("\n3. 开始模型训练...")
    results = run_search(X_train, y_train, X_test, y_test, 
                        FEATURES_NUMERICAL, FEATURES_CATEGORICAL)
    
    if not results:
        print("没有模型成功训练，退出流程")
        return
    
    # 4. 模型选择
    print("\n4. 选择最佳模型...")
    best_model = select_best_model(results, SELECTION_METRIC)
    
    # 5. 公平性评估
    print("\n5. 公平性评估...")
    y_pred_best = (best_model.est.predict_proba(X_test)[:, 1] >= best_model.t_star).astype(int)
    selection_gap, fpr_gap = fairness_gaps(y_test, y_pred_best, X_test["SEX"])
    
    # 6. 保存结果
    print("\n6. 保存结果...")
    # ROC曲线
    roc_path = os.path.join(FIGURE_DIR, f"roc_{best_model.name}.png")
    plot_roc(y_test, best_model.est.predict_proba(X_test)[:, 1], roc_path)
    
    # 模型文件
    model_path = os.path.join(MODEL_OUTPUT_DIR, f"best_{best_model.name}.joblib")
    joblib.dump(best_model.est, model_path)
    
    # 7. 输出结果
    print("\n" + "="*50)
    print("最终结果:")
    print(f"最佳模型: {best_model.name}")
    print(f"AUC: {best_model.auc:.4f}")
    print(f"准确率: {best_model.acc:.4f} | F1: {best_model.f1:.4f}")
    print(f"最优阈值: {best_model.t_star:.3f}")
    print(f"选择率差距: {selection_gap:.4f} | FPR差距: {fpr_gap:.4f}")
    print(f"ROC曲线: {roc_path}")
    print(f"模型文件: {model_path}")
    print("="*50)

if __name__ == "__main__":
    main()