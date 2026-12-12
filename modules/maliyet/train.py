# -*- coding: utf-8 -*-
"""
MALIYET MODÜLÜ — SİZİN İŞİNİZ.

Önce TALIMAT.md dosyasını okuyun (bu dosyayı bir yapay zekâ asistanına verebilirsiniz).
Enerji modülünün modules/enerji/train.py dosyası tam bir örnektir; aynı iskeleti kullanın.

Çalıştırma (depo klasöründen):   python modules/maliyet/train.py
Üretmesi gereken dosyalar:        modules/maliyet/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py maliyet
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

MODUL = "maliyet"
X, y, gruplar = veri_yukle(MODUL)

# TODO 1: sklearn Pipeline kurun (ön işleme + model).
# TODO 2: taban_olc ve cv_olc ile en az iki adayı karşılaştırın.
# TODO 3: en iyisini TÜM veriyle fit edin ve model_kaydet(...) ile kaydedin.
raise NotImplementedError("Bu modül henüz yazılmadı. TALIMAT.md dosyasını okuyun.")
