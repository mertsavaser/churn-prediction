import os
import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from typing import List

from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score

MODEL_PATH = "models/best_model.pkl"

# Eğitimde kullanılan beklenen kolonlar (customerID hariç)
TELCO_COLS: List[str] = [
    "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]
NUM_COLS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]


# ---------- Yardımcılar ----------
def _coerce_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Sayısal olması gereken kolonları güvenli biçimde numeriğe çevirir."""
    out = df.copy()
    for c in NUM_COLS:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    # TotalCharges özel: NaN kalan az satırı 0 ile doldur (ya da istersen dropna)
    out[NUM_COLS] = out[NUM_COLS].fillna(0)
    return out


def ensure_telco_schema(df: pd.DataFrame) -> pd.DataFrame:
    """
    Eğitim pipeline'ının beklediği şemayı garanti eder:
    - customerID / Churn sütunlarını düşer
    - Eksik kolonları makul defaultlarla doldurur
    - Sütun sırasını TELCO_COLS ile hizalar
    - Tip dönüşümlerini yapar
    """
    df = df.copy()
    for drop_col in ["customerID", "Churn"]:
        if drop_col in df.columns:
            df = df.drop(columns=[drop_col])

    # Eksik kolonları defaultlarla ekle
    defaults = {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 0,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 0.0,
        "TotalCharges": 0.0,
    }
    for c in TELCO_COLS:
        if c not in df.columns:
            df[c] = defaults[c]

    # Tip dönüşümü
    df = _coerce_numeric(df)

    # Sadece beklenen kolonları, doğru sırayla ver
    return df[TELCO_COLS]


@st.cache_resource
def load_model(path: str = MODEL_PATH):
    if not os.path.exists(path):
        st.error(f"Model bulunamadı: `{path}`. Önce `python -m src.train` ile eğitip kaydet.")
        st.stop()
    return joblib.load(path)


def predict_df(pipe, df: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """Pipeline ile olasılık ve sınıf tahmini döndürür (threshold parametreli)."""
    clean = ensure_telco_schema(df)
    proba = pipe.predict_proba(clean)[:, 1]
    pred = (proba >= threshold).astype(int)
    out = df.copy()
    out["churn_proba"] = proba
    out["churn_pred"] = pred
    return out


def template_csv() -> bytes:
    """Kullanıcıya indirilebilir şablon CSV üretir."""
    example = pd.DataFrame([{
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.0,
        "TotalCharges": 2000.0,
    }])[TELCO_COLS]
    return example.to_csv(index=False).encode("utf-8")


# ---------- UI ----------
st.set_page_config(page_title="Churn Prediction", page_icon="📉", layout="centered")
st.title("📉 Telco Customer Churn Prediction")
st.caption("Eğitilmiş ML pipeline ile tekil veya toplu churn tahmini")

pipe = load_model(MODEL_PATH)

# Sidebar: threshold
with st.sidebar:
    st.header("⚙️ Ayarlar")
    thr = st.slider("Sınıflandırma eşiği (threshold)", 0.05, 0.95, 0.50, 0.01)
    st.caption("Olasılık ≥ eşik → 1 (Churn), aksi halde 0 (No Churn)")

tab_single, tab_batch, tab_info = st.tabs(["🔹 Tekil Tahmin", "📦 Toplu Tahmin (CSV)", "ℹ️ Bilgi"])

with tab_single:
    st.subheader("Tek müşteri için formu doldur → olasılığı gör")

    c1, c2 = st.columns(2)
    with c1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("SeniorCitizen", [0, 1], help="0: Hayır, 1: Evet")
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.slider("tenure (ay)", 0, 72, 12)
        phone = st.selectbox("PhoneService", ["Yes", "No"])
        multiline = st.selectbox("MultipleLines", ["No", "Yes", "No phone service"])
        internet = st.selectbox("InternetService", ["DSL", "Fiber optic", "No"])
        online_sec = st.selectbox("OnlineSecurity", ["No", "Yes", "No internet service"])
        online_bck = st.selectbox("OnlineBackup", ["No", "Yes", "No internet service"])
    with c2:
        device_prot = st.selectbox("DeviceProtection", ["No", "Yes", "No internet service"])
        tech_supp = st.selectbox("TechSupport", ["No", "Yes", "No internet service"])
        stream_tv = st.selectbox("StreamingTV", ["No", "Yes", "No internet service"])
        stream_mv = st.selectbox("StreamingMovies", ["No", "Yes", "No internet service"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("PaperlessBilling", ["Yes", "No"])
        pay_meth = st.selectbox(
            "PaymentMethod",
            ["Electronic check", "Mailed check",
             "Bank transfer (automatic)", "Credit card (automatic)"]
        )
        monthly = st.slider("MonthlyCharges", 0.0, 150.0, 70.0)
        total = st.slider("TotalCharges", 0.0, 10000.0, 2000.0)

    if st.button("🔮 Tahmin Et"):
        row = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiline,
            "InternetService": internet,
            "OnlineSecurity": online_sec,
            "OnlineBackup": online_bck,
            "DeviceProtection": device_prot,
            "TechSupport": tech_supp,
            "StreamingTV": stream_tv,
            "StreamingMovies": stream_mv,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": pay_meth,
            "MonthlyCharges": monthly,
            "TotalCharges": total
        }])
        res = predict_df(pipe, row, threshold=thr)
        p = float(res.loc[0, "churn_proba"])
        y = int(res.loc[0, "churn_pred"])

        st.success(f"Churn Olasılığı: **{p:.3f}**  |  Tahmin: **{'Yes' if y==1 else 'No'}**  |  Eşik: {thr:.2f}")
        st.progress(min(max(p, 0.0), 1.0))
        st.dataframe(res)

with tab_batch:
    st.subheader("CSV yükle → toplu churn tahmini al")
    st.caption("Dosyada `customerID` varsa yok sayılır. `Churn` sütunu **varsa** otomatik metrik hesaplanır.")
    c1, c2 = st.columns([2,1])
    with c2:
        st.download_button("📥 Şablon CSV indir", data=template_csv(),
                           file_name="telco_template.csv", mime="text/csv")
    up = st.file_uploader("CSV yükle", type=["csv"])
    if up is not None:
        df = pd.read_csv(up)
        res = predict_df(pipe, df, threshold=thr)
        st.success(f"Toplam {len(res)} satır için tahmin üretildi. (Eşik: {thr:.2f})")
        st.dataframe(res.head(20))

        # Tahminleri indir
        csv = res.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Sonuçları indir (CSV)", data=csv,
                           file_name="churn_predictions.csv", mime="text/csv")

        # Eğer etiket varsa metrikleri hesapla
        if "Churn" in df.columns:
            y_true = df["Churn"].map({"No": 0, "Yes": 1})
            if y_true.notna().all():
                try:
                    auc = roc_auc_score(y_true, res["churn_proba"])
                    f1 = f1_score(y_true, res["churn_pred"])
                    p = precision_score(y_true, res["churn_pred"])
                    r = recall_score(y_true, res["churn_pred"])
                    st.info(f"Değerlendirme (upload ile): AUC={auc:.3f} | F1={f1:.3f} | P={p:.3f} | R={r:.3f}")
                except Exception as e:
                    st.warning(f"Metrikler hesaplanamadı: {e}")

with tab_info:
    st.markdown(
        """
**Nasıl çalışır?**  
- `models/best_model.pkl`: eğitimde kaydedilen **scikit‑learn Pipeline** (ColumnTransformer + model).  
- Form/CSV verileri eğitimdeki kolon adlarıyla Pipeline'a verilir; app **şema doğrulama ve tip düzeltme** yapar.  
- Çıkış: `churn_proba` (olasılık) ve `churn_pred` (eşik ile 0/1 sınıf).

**İpuçları**  
- `tenure` düşük, `Contract=Month-to-month`, `PaymentMethod=Electronic check`, `OnlineSecurity=No` gibi değerler churn riskini artırır.  
- Eşik (threshold) ile **precision/recall dengesini** iş ihtiyacına göre ayarlayabilirsin.  
        """
    )
