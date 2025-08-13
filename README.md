# 📉 Churn Prediction (Müşteri Kaybı Tahmini)

Bu proje, **Telco Customer Churn** veri setini kullanarak müşterilerin aboneliklerini iptal edip etmeyeceklerini tahmin etmeyi amaçlar.  
Amaç, işletmelerin risk altındaki müşterileri önceden tespit etmesine ve müşteri memnuniyetini artıracak önlemleri zamanında almasına yardımcı olmaktır.

---

## 📂 Proje Yapısı

```plaintext
churn-prediction/
│
├── app/                        # Streamlit web uygulaması
│   └── app.py
│
├── data/                       # Veri dosyaları
│   └── Telco-Customer-Churn.csv
│
├── images/                     # Proje görselleri
│   ├── single_prediction.png
│   ├── batch_prediction.png
│   ├── churn_distribution.png
│   └── feature_importance.png
│
├── models/                     # Kaydedilmiş modeller
│   └── best_model.pkl
│
├── notebooks/                  # Analiz ve görselleştirme çalışmaları
│   ├── 01_eda.ipynb             # Veri keşfi (EDA)
│   ├── 02_feature_importance.ipynb # Özellik önem dereceleri
│   └── 03_test_modules.ipynb    # Modüler kod testleri
│
├── src/                        # Temel Python modülleri
│   ├── load_data.py             # Veriyi yükleme fonksiyonları
│   ├── preprocess.py            # Ön işleme (eksik veri, OHE, ölçekleme)
│   ├── train.py                 # Model eğitimi ve kaydetme
│   ├── evaluate.py              # Model değerlendirme metrikleri
│   ├── infer.py                 # Yeni veri ile tahmin yapma
│   ├── explore.py               # EDA yardımcı fonksiyonları
│   └── perm_importance.py       # Özellik önem skorları
│
├── requirements.txt             # Gerekli Python paketleri
└── README.md


🚀 Kurulum ve Çalıştırma
    1. Depoyu klonlayın:
        git clone https://github.com/kullanici_adi/churn-prediction.git
        cd churn-prediction
    2. Gerekli paketleri yükleyin:
        pip install -r requirements.txt
    3. Modeli eğitin:
        python -m src.train
    4. Streamlit uygulamasını başlatın:
        streamlit run app/app.py


📊 Uygulama Kullanımı
Bu proje, Streamlit tabanlı bir web arayüzü ile tahmin yapmanıza olanak tanır.

1️⃣ Tekil Tahmin
Müşteri bilgilerini form üzerinden girerek anında churn tahmini alın.

![Tekil Tahmin](images/single_prediction.png)

2️⃣ Toplu Tahmin (CSV)
Bir CSV dosyası yükleyerek birden fazla müşteri için toplu churn tahmini alabilirsiniz.

![Toplu Tahmin](images/batch_prediction.png)

3️⃣ EDA & Özellik Önemi (Notebooks)

01_eda.ipynb ile veri keşfi (EDA) yapılır.

![Churn Distribution](images/churn_distribution.png)

02_feature_importance.ipynb ile modelin hangi özellikleri daha önemli kullandığı görselleştirilir.

![Feature Importance](images/feature_importance.png)


🧠 Model Hakkında
Veri seti: Telco Customer Churn (Kaggle)

Ön işleme: Eksik veriler dolduruldu, kategorik veriler One-Hot Encoding ile dönüştürüldü, sayısal veriler ölçeklendirildi.

Model: Scikit-learn Pipeline + (ör. RandomForest, XGBoost vb.)

Değerlendirme Metrikleri: Accuracy, Precision, Recall, F1-Score, ROC-AUC


📌 Notlar
app.py dosyası, kaydedilmiş modeli yükleyip hem tekil hem de toplu tahmin yapmanızı sağlar.

Modüler yapı sayesinde, notebook'lardaki kodlar src/ klasöründe fonksiyonlar halinde tutulur.

