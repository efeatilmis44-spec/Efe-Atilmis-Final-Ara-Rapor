# -*- coding: utf-8 -*-
"""
SURE MODÜLÜ — EĞİTİM BETİĞİ.

Çalıştırma (depo klasöründen):   python modules/sure/train.py
Üretmesi gereken dosyalar:        modules/sure/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py sure
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — değiştirebileceğiniz tüm ayarlar burada toplanmıştır.
# Sayıları değiştirip dosyayı yeniden çalıştırın; kodun geri kalanına dokunmanız gerekmez.
# ============================================================================
PARAMETRELER = {
    "hedef_log_donusumu": True,    # True: sure_ay için log1p/expm1 dönüşümü uygular
    "ridge": {
        "alpha": 1.0,             # L2 düzenlileştirme katsayısı
    },
    "rastgele_orman": {
        "n_estimators": 300,      # Ağaç sayısı
        "max_depth": None,        # Maksimum ağaç derinliği (None: sınırsız)
        "min_samples_leaf": 1,    # Yaprak düğümdeki minimum örnek sayısı
        "max_features": "sqrt",   # Her bölünmede dikkate alınacak özellik sayısı/oranı
    },
    "gradient_boosting": {
        "n_estimators": 200,      # Güçlendirme aşaması sayısı
        "learning_rate": 0.05,    # Öğrenme hızı
        "max_depth": 3,           # Ağaç derinliği
        "subsample": 1.0,         # Her ağaç için örneklem oranı
        "min_samples_leaf": 1,    # Yaprak düğümdeki minimum örnek sayısı
    },
}

MODUL = "sure"
X, y, gruplar = veri_yukle(MODUL)

# Sözleşmedeki girdi sırası (proje_no ve toplam_maliyet_TL yasaklıdır)
GIRDI_SUTUNLARI = [
    "alan_m2",
    "kat_sayisi",
    "insaat_yili",
    "zemin_sinifi",
    "sehir",
]
X = X[GIRDI_SUTUNLARI]

# 1) Ön işleme: kategorik sütunlar OneHotEncoder ile, sayısal sütunlar StandardScaler ile işlenir.
kategori_sutunlari = X.select_dtypes(exclude="number").columns.tolist()
sayisal_sutunlari = X.select_dtypes(include="number").columns.tolist()

on_isleme = ColumnTransformer([
    ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori_sutunlari),
    ("sayi", StandardScaler(), sayisal_sutunlari),
])


def hedef_sarmala(estimator, log_donusum_aktif):
    """Hedef log dönüşümü seçiliyse modeli TransformedTargetRegressor ile sarar."""
    if not log_donusum_aktif:
        return estimator
    return TransformedTargetRegressor(
        regressor=estimator,
        func=np.log1p,
        inverse_func=np.expm1,
    )


# 2) Aday regresyon modelleri (doğrusal/Ridge ve ağaç tabanlı modeller)
adaylar = {
    "Ridge": Pipeline([
        ("on_isleme", on_isleme),
        ("model", Ridge(**PARAMETRELER["ridge"], random_state=42)),
    ]),
    "Rastgele Orman": Pipeline([
        ("on_isleme", on_isleme),
        ("model", RandomForestRegressor(**PARAMETRELER["rastgele_orman"], random_state=42)),
    ]),
    "Gradient Boosting": Pipeline([
        ("on_isleme", on_isleme),
        ("model", GradientBoostingRegressor(**PARAMETRELER["gradient_boosting"], random_state=42)),
    ]),
    "Gradient Boosting (Log Hedef)": Pipeline([
        ("on_isleme", on_isleme),
        ("model", hedef_sarmala(
            GradientBoostingRegressor(**PARAMETRELER["gradient_boosting"], random_state=42),
            PARAMETRELER["hedef_log_donusumu"],
        )),
    ]),
}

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
    "cv": "KFold(5, shuffle=True, random_state=42)",
    "hedef_log_donusumu": PARAMETRELER["hedef_log_donusumu"],
}
if "Ridge" in en_iyi_ad:
    aktif_parametreler.update(PARAMETRELER["ridge"])
elif "Gradient Boosting (Log Hedef)" in en_iyi_ad:
    aktif_parametreler.update(PARAMETRELER["gradient_boosting"])
    aktif_parametreler["hedef_donusumu"] = "log1p / expm1 (TransformedTargetRegressor)"
elif "Gradient Boosting" in en_iyi_ad:
    aktif_parametreler.update(PARAMETRELER["gradient_boosting"])
elif "Rastgele Orman" in en_iyi_ad:
    aktif_parametreler.update(PARAMETRELER["rastgele_orman"])

sinirlar = [
    "Model, 400 satırlık eğitim verisindeki alan, kat sayısı, yapım yılı, zemin sınıfı ve şehir ilişkilerinden öğrenmiştir; saha lojistiği, tedarik gecikmeleri veya ruhsat/hava koşulları gibi veride yer almayan etkenler proje süresini değiştirebilir.",
    "Eğitim verisindeki metrekare, kat sayısı ve yapım yılı aralıklarının dışındaki çok büyük veya özel projelerde tahmin doğruluğu düşebilir.",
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
