# -*- coding: utf-8 -*-
"""
HASAR MODÜLÜ — EĞİTİM BETİĞİ.

Çalıştırma (depo klasöründen):   python modules/hasar/train.py
Üretmesi gereken dosyalar:        modules/hasar/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py hasar
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — değiştirebileceğiniz tüm ayarlar burada toplanmıştır.
# Sayıları değiştirip dosyayı yeniden çalıştırın; kodun geri kalanına dokunmanız gerekmez.
# ============================================================================
PARAMETRELER = {
    "lojistik_regresyon": {
        "C": 1.0,                 # Düzenlileştirme ters katsayısı (büyüdükçe daha esnek)
        "max_iter": 1000,         # Yakınsama için maksimum iterasyon sayısı
        "class_weight": None,     # Sınıf dengesizliği ağırlığı (None veya "balanced")
    },
    "rastgele_orman": {
        "n_estimators": 300,      # Ağaç sayısı
        "max_depth": None,        # Maksimum ağaç derinliği (None: sınırsız)
        "min_samples_leaf": 1,    # Yaprak düğümdeki minimum örnek sayısı
        "max_features": "sqrt",   # Her bölünmede dikkate alınacak özellik sayısı/oranı
        "class_weight": None,     # Sınıf dengesizliği ağırlığı (None veya "balanced")
    },
    "gradient_boosting": {
        "n_estimators": 200,      # Güçlendirme aşaması sayısı
        "learning_rate": 0.05,    # Öğrenme hızı
        "max_depth": 3,           # Ağaç derinliği
        "subsample": 1.0,         # Her ağaç için örneklem oranı
    },
}

MODUL = "hasar"
X, y, gruplar = veri_yukle(MODUL)

# Sözleşmedeki girdi sırası (bina_no ve hasar_etiketi yasaklı sütunlardır)
GIRDI_SUTUNLARI = [
    "yapi_turu",
    "kat_sayisi",
    "insaat_yili",
    "deprem_bolgesi",
    "pga_g",
    "catl_yogunluk",
    "deformasyon_yuzde",
    "doseme_hasari",
    "kolon_hasari",
]
X = X[GIRDI_SUTUNLARI]

# 1) Ön işleme: kategorik sütunlar OneHotEncoder ile, sayısal sütunlar StandardScaler ile işlenir.
kategori_sutunlari = X.select_dtypes(exclude="number").columns.tolist()
sayisal_sutunlari = X.select_dtypes(include="number").columns.tolist()

on_isleme = ColumnTransformer([
    ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori_sutunlari),
    ("sayi", StandardScaler(), sayisal_sutunlari),
])

# 2) Aday sınıflandırıcılar: basit doğrusal model ve esnek ağaç/boosting modelleri
adaylar = {
    "Lojistik Regresyon": Pipeline([
        ("on_isleme", on_isleme),
        ("model", LogisticRegression(**PARAMETRELER["lojistik_regresyon"], random_state=42)),
    ]),
    "Rastgele Orman": Pipeline([
        ("on_isleme", on_isleme),
        ("model", RandomForestClassifier(**PARAMETRELER["rastgele_orman"], random_state=42)),
    ]),
    "Gradient Boosting": Pipeline([
        ("on_isleme", on_isleme),
        ("model", GradientBoostingClassifier(**PARAMETRELER["gradient_boosting"], random_state=42)),
    ]),
}

print("--- Taban Model ---")
taban = taban_olc(MODUL, X, y, gruplar)

sonuclar = {}
for ad, model in adaylar.items():
    print(f"--- {ad} ---")
    sonuclar[ad] = cv_olc(MODUL, model, X, y, gruplar)

# 3) Çapraz doğrulama accuracy skoruna göre en iyi adayı seç, tüm veriyle eğit ve kaydet
en_iyi_ad = max(sonuclar, key=lambda k: sonuclar[k]["accuracy"])
print(f"\nSeçilen model: {en_iyi_ad}")

final_model = adaylar[en_iyi_ad].fit(X, y)

aktif_parametreler = {
    "on_isleme": "OneHotEncoder(handle_unknown='ignore') + StandardScaler",
    "cv": "StratifiedKFold(5, shuffle=True, random_state=42)",
}
if "Lojistik Regresyon" in en_iyi_ad:
    aktif_parametreler.update(PARAMETRELER["lojistik_regresyon"])
elif "Rastgele Orman" in en_iyi_ad:
    aktif_parametreler.update(PARAMETRELER["rastgele_orman"])
elif "Gradient Boosting" in en_iyi_ad:
    aktif_parametreler.update(PARAMETRELER["gradient_boosting"])

sinirlar = [
    "Model, 400 satırlık yapay eğitim verisindeki yapısal özellikler, deprem ivmesi, çatlak yoğunluğu ve deformasyon ilişkilerinden öğrenmiştir; sahadaki görünmeyen detaylar veya ölçüm hataları hasar sınıfının yanlış tahmin edilmesine yol açabilir.",
    "Eğitim verisindeki yapı türü, deprem bölgesi, ivme ve deformasyon aralıklarının dışındaki uç senaryolarda ya da hasar sınıfları arası geçiş sınırlarında tahmin doğruluğu düşebilir.",
]

model_kaydet(
    MODUL,
    final_model,
    X,
    y,
    cv=sonuclar[en_iyi_ad],
    taban=taban,
    algoritma=en_iyi_ad,
    parametreler=aktif_parametreler,
    sinirlar=sinirlar,
)
```[cite: 9, 10]

---

### 2. Colab'da Çek, Eğit ve Test Et
Colab'da yeni bir kutucuk açıp şu komutları çalıştır:

```python
%cd /content/Efe-Atilmis-Final-Ara-Rapor
!git pull
!python modules/hasar/train.py
!python tools/test_modul.py hasar
