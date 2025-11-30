# preprocess.py
from typing import List, Tuple
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

def build_preprocessor(
    numeric_features: List[str],
    categorical_features: List[str],
) -> ColumnTransformer:
    """
    数值: StandardScaler
    类别: OneHot(handle_unknown='ignore')
    """
    num_tfm = Pipeline(steps=[
        ("scaler", StandardScaler()),
    ])

    cat_tfm = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_tfm, numeric_features),
            ("cat", cat_tfm, categorical_features),
        ],
        remainder="drop"
    )
    return preprocessor
