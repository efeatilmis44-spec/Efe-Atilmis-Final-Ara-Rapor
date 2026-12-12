# -*- coding: utf-8 -*-
"""
ZEMIN MODÜLÜ — EĞİTİM BETİĞİ.

Çalıştırma (depo klasöründen):   python modules/zemin/train.py
Üretmesi gereken dosyalar:        modules/zemin/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py zemin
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
        "C": 1.0,                 # Düzenlileştirme ters katsayısı (büyük değer: daha az düzenlileştirme)
        "class_weight": "balanced",  # Sıvılaşan sınıf duyarlılığını desteklemek için sınıf ağırlığı
        "max_iter": 1000,         # Yakınsama için maksimum iterasyon sayısı
    },
    "rastgele_orman": {
        "n_estimators": 300,      # Ağaç sayısı
        "max_depth": None,        # Maksimum ağaç derinliği (None: sınırsız)
        "min_samples_leaf": 1,    # Yaprak düğümdeki minimum örnek sayısı
        "max_features": "sqrt",   # Her bölünmede dikkate alınacak özellik sayısı/oranı
        "class_weight": "balanced",  # Dengesiz sınıflar için ağırlıklandırma
    },
    "gradient_boosting": {
        "n_estimators": 200,      # Güçlendirme aşaması sayısı
        "learning_rate": 0.05,    # Öğrenme hızı
        "max_depth": 3,           # Ağaç derinliği
        "subsample": 1.0,         # Her ağaç için örneklem oranı
    },
}

MODUL = "zemin"
X, y, gruplar = veri_yukle(MODUL)

# Sözleşmedeki girdi sırası (sondaj_no gruplama için yardimci.py'de kullanılır; diğer yasaklı sütunlar dışarıda)
GIRDI_SUTUNLARI = [
    "PGA_g",
    "derinlik_m",
    "gwt_m",
    "N1_60",
    "ince_dane_yuzde",
    "sigma_v_eff_kPa",
]
X = X[GIRDI_SUTUNLARI]

# 1) Ön işleme: kategorik sütunlar OneHotEncoder ile, sayısal sütunlar StandardScaler ile işlenir.
kategori_sutunlari = X.select_dtypes(exclude="number").columns.tolist()
sayisal_sutunlari = X.select_dtypes(include="number").columns.tolist()

on_isleme = ColumnTransformer([
    ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori_sutunlari),
    ("sayi", StandardScaler(), sayisal_sutunlari),
], remainder="drop")

# 2) Aday sınıflandırma modelleri (basit doğrusal ve esnek ağaç/boosting modelleri)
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

# 3) Çapraz doğrulama doğruluğuna göre en iyi adayı seç, tüm veriyle eğit ve kaydet
en_iyi_ad = max(sonuclar, key=lambda k: sonuclar[k]["accuracy"])
print(f"\nSeçilen model: {en_iyi_ad}")

final_model = adaylar[en_iyi_ad].fit(X, y)

aktif_parametreler = {
    "on_isleme": "OneHotEncoder(handle_unknown='ignore') + StandardScaler",
    "cv": "GroupKFold(5) [sondaj_no]",
}
if "Lojistik Regresyon" in en_iyi_ad:
    aktif_parametreler.update(PARAMETRELER["lojistik_regresyon"])
elif "Rastgele Orman" in en_iyi_ad:
    aktif_parametreler.update(PARAMETRELER["rastgele_orman"])
elif "Gradient Boosting" in en_iyi_ad:
    aktif_parametreler.update(PARAMETRELER["gradient_boosting"])

sinirlar = [
    "Model, yaklaşık 300 satırlık eğitim verisindeki PGA_g, derinlik, yeraltı su seviyesi, N1_60, ince dane yüzdesi ve efektif düşey gerilme ilişkilerinden öğrenmiştir; deprem büyüklüğü/süresi, tabakalaşma detayları veya laboratuvar/saha koşulları gibi veride olmayan etkenler sıvılaşma riski tahmininde sapmaya yol açabilir.",
    "Eğitim verisindeki sondaj derinliği, yeraltı su seviyesi ve N1_60 aralıklarının dışındaki uç değerlerde veya ince dane oranı yüksek geçiş tabakalarında doğruluk ve sıvılaşan sınıf duyarlılığı düşebilir.",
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
