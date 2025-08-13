import pandas as pd

def load_telco_csv(path: str = "data/Telco-Customer-Churn.csv") -> pd.DataFrame:
    """
    Telco Customer Churn CSV'yi okur, tip düzeltmeleri yapar ve DataFrame döndürür.
    - TotalCharges: sayısala çevrilir (coerce)
    - NaN kalan (çok az) satırlar düşürülür
    """
    df = pd.read_csv(path)
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df = df.dropna(subset=["TotalCharges"]).reset_index(drop=True)
    return df
