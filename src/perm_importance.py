import pandas as pd
import numpy as np
from sklearn.inspection import permutation_importance

def get_permutation_importance(model, X, y, feature_names, n_repeats=20, random_state=42):
    r = permutation_importance(model, X, y, n_repeats=n_repeats, random_state=random_state)
    importances = pd.DataFrame({
        "feature": feature_names,
        "importance_mean": r.importances_mean,
        "importance_std": r.importances_std
    }).sort_values("importance_mean", ascending=False)
    return importances

def plot_top_features(importances, topk=15):
    import matplotlib.pyplot as plt
    top_feats = importances.head(topk)
    plt.figure(figsize=(8, 6))
    plt.barh(top_feats["feature"], top_feats["importance_mean"])
    plt.gca().invert_yaxis()
    plt.xlabel("Importance (Mean)")
    plt.title("Top Feature Importances")
    plt.show()
