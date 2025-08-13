import argparse
import joblib
import numpy as np
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.load_data import load_telco_csv
from src.preprocess import split_X_y, build_preprocessor
from src.evaluate import compute_metrics


def build_models():
    return {
        "logreg": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "rf": RandomForestClassifier(n_estimators=400, random_state=42, class_weight="balanced", n_jobs=-1),
        "xgb": XGBClassifier(
            eval_metric="logloss", random_state=42, n_estimators=500, max_depth=5, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, n_jobs=-1, scale_pos_weight=1.0
        ),
    }

def grid_spaces():
    return {
        "logreg": {"model__C": [0.1, 1.0, 3.0]},
        "rf": {"model__max_depth": [None, 8, 12], "model__min_samples_split": [2, 10]},
        "xgb": {"model__max_depth": [4, 6], "model__learning_rate": [0.05, 0.1]},
    }

def main(args):
    df = load_telco_csv(args.data)
    X, y = split_X_y(df)
    pre = build_preprocessor(X)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    models = build_models()
    spaces = grid_spaces()

    best_pipe, best_name, best_auc = None, None, -1.0

    for name, model in models.items():
        pipe = Pipeline([("pre", pre), ("model", model)])

        # Stratified CV + GridSearch
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        gs = GridSearchCV(pipe, param_grid=spaces.get(name, {}), cv=cv,
                          scoring="roc_auc", n_jobs=-1, refit=True)
        gs.fit(X_tr, y_tr)

        proba = gs.predict_proba(X_te)[:, 1]
        metrics = compute_metrics(y_te, proba)
        print(f"{name} | best_params={gs.best_params_} | "
              f"AUC={metrics['roc_auc']:.3f} F1={metrics['f1']:.3f} "
              f"P={metrics['precision']:.3f} R={metrics['recall']:.3f}")

        if metrics["roc_auc"] > best_auc:
            best_auc = metrics["roc_auc"]
            best_pipe = gs.best_estimator_
            best_name = name

    Path("models").mkdir(parents=True, exist_ok=True)
    out_path = Path("models") / "best_model.pkl"
    joblib.dump(best_pipe, out_path)
    print(f"\n✅ Saved best model: {best_name} (AUC={best_auc:.3f}) -> {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/Telco-Customer-Churn.csv")
    args = parser.parse_args()
    main(args)
