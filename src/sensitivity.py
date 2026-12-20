"""Duyarlılık analizleri: ana kararlar (özellik seti, ölçekleyici, EDA kapsamı) sonucu değiştiriyor mu?

Bu analizler ana sonuçlar alındıktan SONRA eklenmiştir ve hiçbir model seçimini değiştirmez.
  1. Sadelik (1-SE kuralı): 11 özellikli set yerine ham 7 özellik kullanılsaydı?
  2. kNN ön işleme seçenekleri (yalnız eğitim kümesinde CV): RobustScaler, PCA, boyut özelliği eleme.
  3. Eşik kuralı Balanced Accuracy yerine, diğer modeller gibi macro-F1 ile ayarlansaydı?
  4. EDA etki büyüklükleri yalnız eğitim kümesinde hesaplansaydı?
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from . import config as C
from .data import load_split
from .features import add_shape_features, get_xy
from .evaluate import mcnemar
from .models import ThresholdRule, _pipe, get_models
from .train import _slug

MODELS = ["kNN", "RandomForest", "LogisticRegression"]


def parsimony(df, te):
    """1-SE kuralı: en iyi CV skorunun bir standart hatası içindeki en basit seti seç."""
    cv = pd.read_csv(C.TAB_DIR / "cv_sonuclari.csv").set_index(["Model", "Özellik seti"])
    rows = []
    for m in MODELS:
        best = max(("ham7", "ham7+turetilmis4"), key=lambda fs: cv.loc[(m, fs), "CV f1_macro ort"])
        se = cv.loc[(m, best), "CV f1_macro std"] / np.sqrt(C.CV_FOLDS)
        limit = cv.loc[(m, best), "CV f1_macro ort"] - se
        row = {"Model": m, "1-SE alt sınırı": limit, "CV ham7": cv.loc[(m, "ham7"), "CV f1_macro ort"],
               "1-SE seçimi": "ham7" if cv.loc[(m, "ham7"), "CV f1_macro ort"] >= limit else best}
        for fs, k in (("ham7", "ham7"), ("ham7+turetilmis4", "11 özellik")):
            X, y = get_xy(df, fs)
            p = joblib.load(C.MODEL_DIR / f"{fs}__{_slug(m)}.joblib").predict(X.iloc[te])
            row[f"Test f1_macro {k}"] = f1_score(y.iloc[te], p, average="macro")
            row[f"Test BA {k}"] = balanced_accuracy_score(y.iloc[te], p)
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(C.TAB_DIR / "duyarlilik_sadelik.csv", index=False, float_format="%.4f")
    return t


def knn_preprocessing(df, tr):
    X, y = get_xy(df, "ham7")
    X, y = X.iloc[tr], y.iloc[tr]
    grid = next(g for n, _, _, g in get_models(X.shape[1]) if n == "kNN")
    cv = StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
    reduced = ["Major_Axis_Length", "Minor_Axis_Length", "Eccentricity", "Extent"]
    options = {
        "StandardScaler (ham 7)": (X, [StandardScaler()]),
        "RobustScaler (ham 7)": (X, [RobustScaler()]),
        "StandardScaler + PCA (%95 varyans)": (X, [StandardScaler(), PCA(n_components=0.95)]),
        "Yüksek korelasyonlu 3 özellik çıkarıldı": (X[reduced], [StandardScaler()]),
    }
    rows = []
    for name, (Xo, steps) in options.items():
        pipe = Pipeline([(f"s{i}", s) for i, s in enumerate(steps)] + [("model", KNeighborsClassifier())])
        gs = GridSearchCV(pipe, grid, scoring=C.SCORING_REFIT, cv=cv, n_jobs=C.N_JOBS).fit(Xo, y)
        rows.append({"Ön işleme": name, "Seçilen k": gs.best_params_["model__n_neighbors"],
                     "CV f1_macro ort": gs.best_score_,
                     "CV f1_macro std": gs.cv_results_["std_test_score"][gs.best_index_]})
    t = pd.DataFrame(rows)
    t.to_csv(C.TAB_DIR / "duyarlilik_knn_onisleme.csv", index=False, float_format="%.4f")
    return t


def threshold_criterion(df, tr, te):
    """Eşik kuralını iki ölçütle de yalnız eğitimde öğren; sonucu ve öğrenen modellerle farkını ver."""
    X, y = get_xy(df, "ham7")
    ytr, yte = y.iloc[tr], y.iloc[te].to_numpy()
    cv = StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
    X11, _ = get_xy(df, "ham7+turetilmis4")
    learned = {m: joblib.load(C.MODEL_DIR / f"ham7+turetilmis4__{_slug(m)}.joblib").predict(X11.iloc[te])
               for m in ("kNN", "RandomForest")}
    rows = []
    for crit in ("balanced_accuracy", "f1_macro"):
        gs = GridSearchCV(_pipe(ThresholdRule(criterion=crit)), {"model__feature": list(range(X.shape[1]))},
                          scoring=C.SCORING_REFIT, cv=cv, n_jobs=C.N_JOBS).fit(X.iloc[tr], ytr)
        sc, m = gs.best_estimator_.named_steps["scaler"], gs.best_estimator_.named_steps["model"]
        p = gs.predict(X.iloc[te])
        row = {"Eşik ölçütü": crit, "Özellik": X.columns[m.feature],
               "Eşik": float(m.threshold_ * sc.scale_[m.feature] + sc.mean_[m.feature]),
               "CV f1_macro": gs.best_score_, "Test f1_macro": f1_score(yte, p, average="macro"),
               "Test BA": balanced_accuracy_score(yte, p),
               "FN": int(((yte == 1) & (p == 0)).sum()), "FP": int(((yte == 0) & (p == 1)).sum())}
        for n, q in learned.items():
            row[f"McNemar p ({n})"] = mcnemar(yte, q, p)[2]
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(C.TAB_DIR / "duyarlilik_esik_olcutu.csv", index=False, float_format="%.4f")
    return t


def eda_train_only(df, tr):
    d = add_shape_features(df)

    def cohen(x):
        a, b = (x[x[C.TARGET] == c] for c in ("Cammeo", "Osmancik"))
        feats = C.RAW_FEATURES + C.ENGINEERED_FEATURES
        s = np.sqrt(((len(a) - 1) * a[feats].var() + (len(b) - 1) * b[feats].var()) / (len(a) + len(b) - 2))
        return (a[feats].mean() - b[feats].mean()) / s

    t = pd.DataFrame({"Cohen d (tüm veri)": cohen(d), "Cohen d (yalnız eğitim)": cohen(d.iloc[tr])})
    t.to_csv(C.TAB_DIR / "duyarlilik_eda_egitim.csv", float_format="%.3f", index_label="Özellik")
    return t


def run():
    C.ensure_dirs()
    df, tr, te = load_split()
    out = parsimony(df, te), knn_preprocessing(df, tr), threshold_criterion(df, tr, te), eda_train_only(df, tr)
    for t in out:
        print(t.to_string(float_format="%.4f"))
    return out


if __name__ == "__main__":
    run()
