from typing import Tuple, List
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def split_X_y(df: pd.DataFrame, target_col: str = "Churn") -> Tuple[pd.DataFrame, pd.Series]:
    """Hedefi 0/1'e çevirir, customerID varsa atar ve X, y döner."""
    y = df[target_col].map({"No": 0, "Yes": 1})
    X = df.drop(columns=[target_col])
    if "customerID" in X.columns:
        X = X.drop(columns=["customerID"])
    return X, y

def get_feature_lists(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Kategorik ve sayısal sütun adlarını döndürür."""
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object"]).columns.tolist()
    return cat_cols, num_cols

def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Categorical -> OneHotEncoder, Numeric -> StandardScaler."""
    cat_cols, num_cols = get_feature_lists(X)
    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", StandardScaler(), num_cols),
        ]
    )
    return pre
