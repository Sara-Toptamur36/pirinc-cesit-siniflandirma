"""Otomatik kontroller:  python -m pytest -q

Veri temizliği, bölme, sızıntı önlemleri, eşik kuralı ve raporlanan test skorlarının kayıtlı
modellerden yeniden elde edilebildiği sınanır. Önce `python -m src.main` çalıştırılmış olmalıdır
(teslim paketinde çıktılar hazırdır). Testler hiçbir proje dosyasını değiştirmez.
"""
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from src import config as C
from src import extra_images as X
from src.data import clean, load_raw, load_split
from src.evaluate import mcnemar
from src.features import add_shape_features, get_xy
from src.models import ThresholdRule, get_models
from src.train import _slug


@pytest.fixture(scope="module")
def split():
    return load_split()


# ------------------------------------------------------------------ veri
def test_temiz_veri_gecerli(split):
    df = split[0]
    assert len(df) == 3810
    assert df[C.TARGET].value_counts().to_dict() == {"Osmancik": 2180, "Cammeo": 1630}
    assert not df.isna().any().any() and not df.duplicated().any()
    assert (df.Minor_Axis_Length <= df.Major_Axis_Length).all() and (df.Area <= df.Convex_Area).all()


def test_temizlik_bozuk_kayitlari_atar():
    raw = load_raw()
    bad = raw.iloc[:4].copy()
    bad.iloc[0, bad.columns.get_loc("Area")] = -1                # geçersiz alan
    bad.iloc[1, bad.columns.get_loc("Perimeter")] = np.nan       # eksik değer
    bad.iloc[2, bad.columns.get_loc(C.TARGET)] = "Bilinmeyen"    # bilinmeyen etiket
    out = clean(pd.concat([raw, bad], ignore_index=True))        # 4. satır birebir tekrar
    assert len(out) == len(clean(raw)) == 3810


# ------------------------------------------------------------------ bölme ve sızıntı
def test_bolme_ayrik_tabakali_ve_tekrar_uretilebilir(split):
    df, tr, te = split
    assert (len(tr), len(te)) == (3048, 762)
    assert not set(tr) & set(te) and len(set(tr) | set(te)) == len(df)
    oran = [(df[C.TARGET].iloc[i] == "Cammeo").mean() for i in (tr, te)]
    assert abs(oran[0] - oran[1]) < 0.001
    tr2, _ = train_test_split(np.arange(len(df)), test_size=C.TEST_SIZE, stratify=df[C.TARGET],
                              random_state=C.RANDOM_STATE)
    assert np.array_equal(np.sort(tr2), tr)


@pytest.mark.parametrize("model", ["kNN", "RandomForest", "LogisticRegression"])
def test_olcekleyici_yalniz_egitimde_ogrenildi(split, model):
    df, tr, _ = split
    X, _ = get_xy(df, "ham7+turetilmis4")
    sc = joblib.load(C.MODEL_DIR / f"ham7+turetilmis4__{_slug(model)}.joblib").named_steps["scaler"]
    assert np.allclose(sc.mean_, X.iloc[tr].mean())
    assert not np.allclose(sc.mean_, X.mean())                   # tüm veriden öğrenilseydi eşit olurdu


def test_tum_modeller_pipeline_icinde_olceklenir():
    for _, _, pipe, _ in get_models(7):
        assert [n for n, _ in pipe.steps] == ["scaler", "model"]


def test_turetilmis_ozellikler_satir_ici(split):
    df = split[0]
    tek = add_shape_features(df.iloc[[5]])[C.ENGINEERED_FEATURES]
    hepsi = add_shape_features(df)[C.ENGINEERED_FEATURES].iloc[[5]]
    assert np.allclose(tek, hepsi)                               # diğer satırlardan etkilenmez


# ------------------------------------------------------------------ eşik kuralı ve istatistik
def test_esik_kurali():
    X = np.array([[1.0], [2], [3], [4], [10], [11], [12], [13]])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    m = ThresholdRule().fit(X, y)
    assert (m.predict(X) == y).all()
    assert (ThresholdRule().fit(-X, y).predict(-X) == y).all()   # ters yön de öğrenilir
    s = m.decision_function(X)
    assert len(np.unique(s)) == len(X)                           # sürekli skor (0/1 değil)
    assert ((s > 0).astype(int) == m.predict(X)).all()


def test_mcnemar():
    y = np.zeros(10, int)
    a, b = y.copy(), y.copy()
    b[:6] = 1                                                    # yalnız A'nın doğru bildiği 6 örnek
    n_a, n_b, p = mcnemar(y, a, b)
    assert (n_a, n_b) == (6, 0) and p == pytest.approx(2 * 0.5 ** 6)


# ------------------------------------------------------------------ raporlanan sonuçlar
def test_raporlanan_skorlar_kayitli_modellerden_cikar(split):
    df, _, te = split
    for _, r in pd.read_csv(C.TAB_DIR / "test_sonuclari.csv").iterrows():
        X, y = get_xy(df, r["Özellik seti"])
        p = joblib.load(C.MODEL_DIR / f"{r['Özellik seti']}__{_slug(r['Model'])}.joblib").predict(X.iloc[te])
        assert f1_score(y.iloc[te], p, average="macro") == pytest.approx(r["Test f1_macro"], abs=1e-4)
        assert balanced_accuracy_score(y.iloc[te], p) == pytest.approx(r["Test BA"], abs=1e-4)


def test_esik_egitimden_gelir(split):
    df, tr, _ = split
    X, y = get_xy(df, "ham7")
    j = list(X.columns).index("Major_Axis_Length")
    m = ThresholdRule(feature=j).fit(X.iloc[tr], y.iloc[tr])
    p = json.loads((C.TAB_DIR / "en_iyi_parametreler.json").read_text(encoding="utf-8"))
    assert m.threshold_ == pytest.approx(p["ham7|Eşik kuralı (tek özellik)"]["eşik (orijinal birim)"], abs=1e-2)


# ------------------------------------------------------------------ ek deney (5 çeşit, fotoğraflar)
def test_olcu_cikarma_bilinen_elips():
    yy, xx = np.mgrid[:250, :250]
    img = np.zeros((250, 250, 3), np.uint8)
    img[((xx - 125) / 90) ** 2 + ((yy - 125) / 30) ** 2 <= 1] = (200, 180, 160)
    m = X.measure_grain(img)
    assert m["Major_Axis_Length"] == pytest.approx(180, rel=0.02)
    assert m["Minor_Axis_Length"] == pytest.approx(60, rel=0.02)
    assert m["Area"] == pytest.approx(np.pi * 90 * 30, rel=0.02)
    assert (m["R_mean"], m["G_mean"], m["B_mean"]) == (200, 180, 160)


def test_ek_grup_bolmesi_gruplari_ayirir():
    d = pd.read_csv(X.CSV)
    tr, te = X.group_split(d)
    assert set(d.group.iloc[tr]).isdisjoint(d.group.iloc[te])
    assert len(tr) + len(te) == len(d) == 10000 and not d.file.duplicated().any()
    assert d.iloc[te].groupby("Class").group.nunique().eq(X.TEST_BLOCKS).all()


def test_ek_skor_kayitli_modelden_cikar():
    d = pd.read_csv(X.CSV)
    _, te = X.group_split(d)
    r = pd.read_csv(C.TAB_DIR / "ek_sonuclar.csv").query("Bölme == 'grup' and Özellikler == '7 ölçü' and Model == 'RandomForest'")
    p = joblib.load(C.MODEL_DIR / "ek_7olcu__RandomForest.joblib").predict(d[C.RAW_FEATURES].to_numpy()[te])
    assert f1_score(d.Class.iloc[te], p, average="macro") == pytest.approx(r["Test macro-F1"].iloc[0], abs=1e-4)
