"""Ek deney: 5 pirinç çeşidi, tane fotoğrafları ve grup bazlı bölme (plan: docs/EK_DENEY_PLANI.md).

Ana deneyden bağımsızdır; ana modelleri ve sonuçları değiştirmez.
    python -m src.extra_images            hazır ölçü tablosundan modelleri çalıştırır
    python -m src.extra_images --extract  fotoğrafları indirir (≈ 230 MB) ve ölçüleri yeniden çıkarır
"""
import hashlib
import io
import re
import sys
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from .models import _pipe

URL = "https://www.kaggle.com/api/v1/datasets/download/muratkokludataset/rice-image-dataset"
ZIP = C.RAW_DIR / "Rice_Image_Dataset.zip"          # büyük olduğu için depoya ve pakete konmaz
CSV = C.PROCESSED_DIR / "ek_fotograf_olculeri.csv"
PER_CLASS, BLOCK, TEST_BLOCKS, N_BOOT = 2000, 500, 6, 1000
COLOR = ["R_mean", "G_mean", "B_mean", "R_std", "G_std", "B_std"]
SETS = {"7 ölçü": C.RAW_FEATURES, "7 ölçü + renk": C.RAW_FEATURES + COLOR}
RULE = "Tek ölçülü kural"


# ------------------------------------------------------------------ ölçü çıkarma
def measure_grain(img):
    """RGB tane fotoğrafı -> 7 ölçü + 6 renk değeri."""
    from scipy.ndimage import binary_fill_holes
    from skimage import filters, measure
    gray = img.max(axis=2)
    lab = measure.label(gray > filters.threshold_otsu(gray))
    big = 1 + np.argmax(np.bincount(lab.ravel())[1:])
    mask = binary_fill_holes(lab == big)
    r = measure.regionprops(mask.astype(int))[0]
    px = img[mask].astype(float)
    vals = [r.area, r.perimeter, r.axis_major_length, r.axis_minor_length, r.eccentricity, r.area_convex, r.extent]
    return dict(zip(C.RAW_FEATURES + COLOR, [*map(float, vals), *px.mean(0), *px.std(0)]))


def _one(args):
    from PIL import Image
    name, blob = args
    return {"file": name, **measure_grain(np.asarray(Image.open(io.BytesIO(blob)).convert("RGB")))}


def extract():
    if not ZIP.exists():
        print("[ek] indiriliyor:", URL)
        tmp = ZIP.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        tmp.replace(ZIP)
    rng = np.random.default_rng(C.RANDOM_STATE)
    with zipfile.ZipFile(ZIP) as z:
        found = []
        for n in z.namelist():
            m = re.search(r"/(\w+)/[^/]*\((\d+)\)\.jpg$", n)
            if m:
                found.append((m[1], int(m[2]), n))
        found.sort()
        seen, keep = set(), {}
        for cls, no, n in found:                     # birebir aynı dosyanın yalnız ilki kalır
            h = hashlib.md5(z.read(n)).hexdigest()
            if h not in seen:
                seen.add(h)
                keep.setdefault(cls, []).append((no, n))
        print(f"[ek] {len(found)} fotoğraf, {len(found) - len(seen)} birebir tekrar çıkarıldı")
        meta = [(cls, *v[i]) for cls, v in keep.items()
                for i in sorted(rng.choice(len(v), PER_CLASS, replace=False))]
        with ProcessPoolExecutor(max_workers=4) as ex:
            rows = list(ex.map(_one, ((n, z.read(n)) for _, _, n in meta), chunksize=100))
    d = pd.DataFrame(rows)
    d.insert(1, "Class", [m[0] for m in meta])
    d.insert(2, "group", [f"{m[0]}_{(m[1] - 1) // BLOCK:02d}" for m in meta])
    d.to_csv(CSV, index=False, float_format="%.5g")


# ------------------------------------------------------------------ modeller
def take_column(X, j=0):
    return np.asarray(X)[:, [j]]


def models(n_features):
    rs = C.RANDOM_STATE
    rule = Pipeline([("col", FunctionTransformer(take_column)),
                     ("model", DecisionTreeClassifier(max_leaf_nodes=5, random_state=rs))])
    return [
        ("Dummy", _pipe(DummyClassifier(strategy="most_frequent")), {}),
        (RULE, rule, {"col__kw_args": [{"j": j} for j in range(n_features)]}),
        ("kNN", _pipe(KNeighborsClassifier()),
         {"model__n_neighbors": [5, 15, 31, 51, 101], "model__weights": ["uniform", "distance"]}),
        ("RandomForest", _pipe(RandomForestClassifier(n_estimators=200, random_state=rs, n_jobs=1)),
         {"model__max_depth": [None, 5, 10], "model__min_samples_leaf": [1, 5]}),
    ]


def group_split(d):
    """Her çeşitte TEST_BLOCKS grup bütünüyle teste ayrılır; bir grup iki tarafa bölünmez."""
    rng = np.random.default_rng(C.RANDOM_STATE)
    test = set()
    for _, g in d.groupby("Class"):
        test |= set(rng.choice(sorted(g.group.unique()), TEST_BLOCKS, replace=False))
    m = d.group.isin(test).to_numpy()
    return np.flatnonzero(~m), np.flatnonzero(m)


def fit_all(d, tr, te, grouped):
    y, rows, pred, fitted = d.Class.to_numpy(), [], {}, {}
    if grouped:
        cv = StratifiedGroupKFold(C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
    else:
        cv = StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
    for sname, cols in SETS.items():
        X = d[cols].to_numpy()
        for name, pipe, grid in models(len(cols)):
            gs = GridSearchCV(pipe, grid, scoring=C.SCORING_REFIT, cv=cv, n_jobs=4)
            gs.fit(X[tr], y[tr], groups=d.group.to_numpy()[tr])
            p = gs.predict(X[te])
            best = dict(gs.best_params_)
            if name == RULE:
                best = {"ölçü": cols[best["col__kw_args"]["j"]]}
            rows.append({"Bölme": "grup" if grouped else "rastgele", "Özellikler": sname, "Model": name,
                         "Ayar": str({k.replace("model__", ""): v for k, v in best.items()}),
                         "CV macro-F1": gs.best_score_, "Test macro-F1": f1_score(y[te], p, average="macro"),
                         "Test BA": balanced_accuracy_score(y[te], p), "Test Accuracy": accuracy_score(y[te], p),
                         "Hata": int((p != y[te]).sum()), "n_test": len(te)})
            pred[sname, name], fitted[sname, name] = p, gs.best_estimator_
    return pd.DataFrame(rows), pred, fitted


def diff_ci(d, te, pa, pb):
    """macro-F1 farkı (a - b); güven aralığı test GRUPLARI çeşit içinde yeniden örneklenerek."""
    t = d.iloc[te].reset_index(drop=True)
    y = t.Class.to_numpy()
    ids = {c: [g.index.to_numpy() for _, g in s.groupby("group")] for c, s in t.groupby("Class")}
    rng = np.random.default_rng(C.RANDOM_STATE)
    f = lambda i: f1_score(y[i], pa[i], average="macro") - f1_score(y[i], pb[i], average="macro")
    b = []
    for _ in range(N_BOOT):
        i = np.concatenate([gs[k] for gs in ids.values() for k in rng.integers(0, len(gs), len(gs))])
        b.append(f(i))
    lo, hi = np.percentile(b, [2.5, 97.5])
    return f(np.arange(len(y))), lo, hi


def run():
    C.ensure_dirs()
    if "--extract" in sys.argv or not CSV.exists():
        extract()
    d = pd.read_csv(CSV)
    y = d.Class.to_numpy()
    tr, te = group_split(d)
    res_g, pred, fitted = fit_all(d, tr, te, True)
    tr2, te2 = train_test_split(np.arange(len(d)), test_size=C.TEST_SIZE, stratify=y, random_state=C.RANDOM_STATE)
    res_r, _, _ = fit_all(d, tr2, te2, False)
    res = pd.concat([res_g, res_r])
    res.to_csv(C.TAB_DIR / "ek_sonuclar.csv", index=False, float_format="%.4f")

    m7, mc = "7 ölçü", "7 ölçü + renk"
    pairs = [("RandomForest", m7, RULE, m7), ("kNN", m7, RULE, m7), ("RandomForest", m7, "kNN", m7),
             ("RandomForest", mc, "RandomForest", m7), ("kNN", mc, "kNN", m7)]
    ci = pd.DataFrame([{"A": f"{a} ({sa})", "B": f"{b} ({sb})",
                        **dict(zip(["Fark", "GA alt", "GA üst"], diff_ci(d, te, pred[sa, a], pred[sb, b])))}
                       for a, sa, b, sb in pairs])
    ci.to_csv(C.TAB_DIR / "ek_farklar.csv", index=False, float_format="%.4f")

    names = sorted(set(y))
    for name in (RULE, "RandomForest"):
        tag = "kural" if name == RULE else "RF"
        pd.DataFrame(confusion_matrix(y[te], pred[m7, name], labels=names), index=names, columns=names).to_csv(
            C.TAB_DIR / f"ek_karisiklik_{tag}.csv")
    rf = fitted[m7, "RandomForest"]
    prob = rf.predict_proba(d[SETS[m7]].to_numpy()[te])
    e = d.iloc[te][["file", "Class", "group"] + C.RAW_FEATURES].copy()
    e["Tahmin"], e["Olasılık"] = pred[m7, "RandomForest"], prob.max(1)
    e["Renkli RF tahmini"] = pred[mc, "RandomForest"]
    e = e[e.Class != e.Tahmin].sort_values("Olasılık", ascending=False)
    e.to_csv(C.TAB_DIR / "ek_hatalar_RF.csv", index=False, float_format="%.4g")
    joblib.dump(rf, C.MODEL_DIR / "ek_7olcu__RandomForest.joblib", compress=3)
    print(res.to_string(index=False)); print(ci.to_string(index=False)); print("hata:", len(e))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    run()
