import argparse
import joblib
import pandas as pd
from load_data import load_telco_csv

def load_model(path="models/best_model.pkl"):
    return joblib.load(path)

def predict_file(model_path: str, csv_path: str):
    # eğitimde yaptığımız aynı tip düzeltmeyi yapalım
    df = load_telco_csv(csv_path)
    # hedef sütun varsa at (saf inference için)
    if "Churn" in df.columns:
        df = df.drop(columns=["Churn"])
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    model = load_model(model_path)
    proba = model.predict_proba(df)[:, 1]
    pred = (proba >= 0.5).astype(int)

    out = df.copy()
    out["churn_proba"] = proba
    out["churn_pred"] = pred
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/best_model.pkl")
    ap.add_argument("--data", required=True, help="tahmin yapılacak CSV")
    ap.add_argument("--out", default="predictions.csv")
    args = ap.parse_args()

    res = predict_file(args.model, args.data)
    res.to_csv(args.out, index=False)
    print(f"✅ predictions saved to {args.out}")
