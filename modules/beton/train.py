# -*- coding: utf-8 -*-
"""
BETON MODÜLÜ — EĞİTİM BETİĞİ.

Çalıştırma (depo klasöründen):   python modules/beton/train.py
Üretmesi gereken dosyalar:        modules/beton/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py beton
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core import moduller as core_moduller
from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — değiştirebileceğiniz tüm ayarlar burada toplanmıştır.
# Sayıları değiştirip dosyayı yeniden çalıştırın; kodun geri kalanına dokunmanız gerekmez.
# ============================================================================
PARAMETRELER = {
    "mlp_hedef_olcekle": True,       # True: MLPRegressor hedefini StandardScaler ile ölçekler
    "ridge": {
        "alpha": 1.0,                # L2 düzenlileştirme katsayısı
    },
    "rastgele_orman": {
        "n_estimators": 300,         # Ağaç sayısı
        "max_depth": None,           # Maksimum ağaç derinliği (None: sınırsız)
        "min_samples_leaf": 1,       # Yaprak düğümdeki minimum örnek sayısı
        "max_features": "sqrt",      # Her bölünmede dikkate alınacak özellik sayısı/oranı
    },
    "gradient_boosting": {
        "n_estimators": 250,         # Güçlendirme aşaması sayısı
        "learning_rate": 0.05,       # Öğrenme hızı
        "max_depth": 3,              # Ağaç derinliği
        "subsample": 1.0,            # Her ağaç için örneklem oranı
        "min_samples_leaf": 1,       # Yaprak düğümdeki minimum örnek sayısı
    },
    "mlp": {
        "hidden_layer_sizes": (32, 16),  # Gizli katman nöron sayıları
        "alpha": 1e-4,               # L2 ceza parametresi
        "learning_rate_init": 1e-3,  # Başlangıç öğrenme hızı
        "max_iter": 1000,            # Maksimum iterasyon sayısı
        "early_stopping": True,      # Doğrulama ayrımıyla erken durdurma
    },
}

MODUL = "beton"

# Sözleşmedeki girdi sırası ve hedef sütunu (numune_no ve su_bag_orani yasaklıdır)
GIRDI_SUTUNLARI = [
    "cimento_kg",
    "curuf_kg",
    "kul_kg",
    "su_kg",
    "superakiskan_kg",
    "iri_agrega_kg",
    "ince_agrega_kg",
    "yas_gun",
]
HEDEF_SUTUNU = "dayanim_MPa"

# MODULLER["beton"] henüz veri/hedef/girdiler içermiyorsa sözleşmeyle doldur
beton_tanim = core_moduller.MODULLER[MODUL]
if not beton_tanim.get("veri"):
    beton_tanim["veri"] = "beton_egitim.csv"
if not beton_tanim.get("hedef"):
    beton_tanim["hedef"] = HEDEF_SUTUNU
if not beton_tanim.get("girdiler"):
    beton_tanim["girdiler"] = GIRDI_SUTUNLARI
beton_tanim["hazir_degil"] = False

X, y, gruplar = veri_yukle(MODUL)
X = X[GIRDI_SUTUNLARI]

# 1) Ön işleme: sayısal sütunlar StandardScaler ile, varsa kategorik sütunlar OneHotEncoder ile işlenir.
kategori_sutunlari = X.select_dtypes(exclude="number").columns.tolist()
sayisal_sutunlari = X.select_dtypes(include="number").columns.tolist()

transformers = []
if kategori_sutunlari:
    transformers.append(("kategori", OneHotEncoder(handle_unknown="ignore"), kategori_sutunlari))
if sayisal_sutunlari:
    transformers.append(("sayi", StandardScaler(), sayisal_sutunlari))

on_isleme = ColumnTransformer(transformers)


def mlp_hedef_sarmala(estimator, olcek_aktif):
    """Hedefi log almadan TransformedTargetRegressor + StandardScaler ile sarar."""
    if not olcek_aktif:
        return estimator
    return TransformedTargetRegressor(
        regressor=estimator,
        transformer=StandardScaler(),
    )


# 2) Aday regresyon modelleri (basit doğrusal Ridge, ağaç/boosting ve ölçeklenmiş hedefli MLP)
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
    "MLPRegressor (StandardScaler Hedef)": Pipeline([
        ("on_isleme", on_isleme),
        ("model", mlp_hedef_sarmala(
            MLPRegressor(**PARAMETRELER["mlp"], random_state=42),
            PARAMETRELER["mlp_hedef_olcekle"],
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
    "on_isleme": "StandardScaler",
    "cv": "KFold(5, shuffle=True, random_state=42)",
}
if en_iyi_ad == "Ridge":
    aktif_parametreler.update(PARAMETRELER["ridge"])
elif en_iyi_ad == "Rastgele Orman":
    aktif_parametreler.update(PARAMETRELER["rastgele_orman"])
elif en_iyi_ad == "Gradient Boosting":
    aktif_parametreler.update(PARAMETRELER["gradient_boosting"])
elif "MLPRegressor" in en_iyi_ad:
    aktif_parametreler.update(PARAMETRELER["mlp"])
    aktif_parametreler["hedef_donusumu"] = (
        "StandardScaler (TransformedTargetRegressor)"
        if PARAMETRELER["mlp_hedef_olcekle"]
        else "yok"
    )

sinirlar = [
    "Model, 400 satırlık eğitim verisindeki karışım oranları ve numune yaşı ilişkilerinden öğrenmiştir; kür koşulları (sıcaklık, nem, suda/buharda kür), agrega mineralojisi veya katkı kimyasındaki farklılıklar basınç dayanımı tahmininde sapmaya yol açabilir.",
    "Eğitim verisindeki çimento, katkı, agrega ve numune yaşı aralıklarının dışındaki çok erken yaşlardaki veya yüksek dayanımlı özel karışımlarda tahmin hatası artabilir.",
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
