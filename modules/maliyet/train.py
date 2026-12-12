# -*- coding: utf-8 -*-
"""
MALIYET MODÜLÜ — EĞİTİM BETİĞİ.

Çalıştırma (depo klasöründen):   python modules/maliyet/train.py
Üretmesi gereken dosyalar:        modules/maliyet/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py maliyet
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — değiştirebileceğiniz tüm ayarlar burada toplanmıştır.
# Sayıları değiştirip dosyayı yeniden çalıştırın; kodun geri kalanına dokunmanız gerekmez.
# ============================================================================
PARAMETRELER = {
    "ridge_alpha": 1.0,  # Ridge regresyon düzenlileştirme katsayısı
    "rastgele_orman": {
        "n_estimators": 200,      # Ağaç sayısı
        "max_depth": None,        # Maksimum ağaç derinliği (None: sınırsız)
        "min_samples_leaf": 1,    # Yaprak düğümdeki minimum örnek sayısı
        "max_features": 1.0,      # Her bölünmede dikkate alınacak özellik oranı
    },
    "gradient_boosting": {
        "n_estimators": 200,      # Güçlendirme aşaması sayısı
        "learning_rate": 0.05,    # Öğrenme hızı
        "max_depth": 3,           # Ağaç derinliği
        "subsample": 1.0,         # Her ağaç için örneklem oranı
        "min_samples_leaf": 1,    # Yaprak düğümdeki minimum örnek sayısı
    },
    "log_hedef_dene": True,       # Hedefin (toplam_maliyet_TL) log dönüşümü denensin mi?
}

MODUL = "maliyet"
X, y, gruplar = veri_yukle(MODUL)

# Sözleşmedeki girdi sırası: alan_m2, kat_sayisi, insaat_yili, zemin_sinifi, sehir
# (proje_no ve sure_ay yasaklı sütunlardır ve X'e dahil edilmemelidir)
GIRDI_SUTUNLARI = ["alan_m2", "kat_sayisi", "insaat_yili", "zemin_sinifi", "sehir"]
X = X[GIRDI_SUTUNLARI]

# 1) Ön işleme: metin sütunları OneHotEncoder ile, sayısal sütunlar StandardScaler ile işlenir.
kategori_sutunlari = X.select_dtypes(exclude="number").columns.tolist()
sayisal_sutunlari = X.select_dtypes(include="number").columns.tolist()

on_isleme = ColumnTransformer([
    ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori_sutunlari),
    ("sayi", StandardScaler(), sayisal_sutunlari),
])

# 2) Aday modeller: basit doğrusal model, düzenlileştirilmiş model, esnek ağaç modelleri ve log-hedefli aday
adaylar = {
    "Lineer Regresyon": Pipeline([
        ("on_isleme", on_isleme),
        ("model", LinearRegression()),
    ]),
    "Ridge": Pipeline([
        ("on_isleme", on_isleme),
        ("model", Ridge(alpha=PARAMETRELER["ridge_alpha"], random_state=42)),
    ]),
    "Rastgele Orman": Pipeline([
        ("on_isleme", on_isleme),
        ("model", RandomForestRegressor(**PARAMETRELER["rastgele_orman"], random_state=42)),
    ]),
    "Gradient Boosting": Pipeline([
        ("on_isleme", on_isleme),
        ("model", GradientBoostingRegressor(**PARAMETRELER["gradient_boosting"], random_state=42)),
    ]),
}

if PARAMETRELER["log_hedef_dene"]:
    adaylar["Gradient Boosting + log hedef"] = TransformedTargetRegressor(
        regressor=Pipeline([
            ("on_isleme", on_isleme),
            ("model", GradientBoostingRegressor(**PARAMETRELER["gradient_boosting"], random_state=42)),
        ]),
        func=np.log,
        inverse_func=np.exp,
    )

print("--- Taban Model ---")
taban = taban_olc(MODUL, X, y, gruplar)

sonuclar = {}
for ad, model in adaylar.items():
    print(f"--- {ad} ---")
    sonuclar[ad] = cv_olc(MODUL, model, X, y, gruplar)

# 3) Çapraz doğrulama R² skoruna göre en iyi adayı seç, tüm veriyle eğit ve kaydet
en_iyi_ad = max(sonuclar, key=lambda k: sonuclar[k]["r2"])
print(f"\nSeçilen model: {en_iyi_ad}")

final_model = adaylar[en_iyi_ad].fit(X, y)

aktif_parametreler = {
    "on_isleme": "OneHotEncoder(handle_unknown='ignore') + StandardScaler",
    "hedef_donusumu": "log (TransformedTargetRegressor)" if "log hedef" in en_iyi_ad else "yok",
    "cv": "KFold(5, shuffle=True, random_state=42)",
}
if "Ridge" in en_iyi_ad:
    aktif_parametreler["alpha"] = PARAMETRELER["ridge_alpha"]
elif "Rastgele Orman" in en_iyi_ad:
    aktif_parametreler.update(PARAMETRELER["rastgele_orman"])
elif "Gradient Boosting" in en_iyi_ad:
    aktif_parametreler.update(PARAMETRELER["gradient_boosting"])

sinirlar = [
    "Model, 400 satırlık yapay eğitim verisiyle öğrenmiştir; enflasyon, piyasa dalgalanmaları ve şantiye koşulları gibi tabloda bulunmayan etkenler gerçek maliyetten sapmaya yol açabilir.",
    "Eğitim verisindeki alan, kat sayısı, inşaat yılı, zemin sınıfı ve şehir aralıklarının dışındaki uç projelerde tahmin güvenilirliği düşer.",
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
