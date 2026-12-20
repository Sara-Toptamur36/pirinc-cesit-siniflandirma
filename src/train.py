"""Model seçimi: YALNIZCA eğitim kümesi üzerinde 5-katlı StratifiedKFold + GridSearchCV.

Test kümesi bu dosyada hiç kullanılmaz.
"""
import json
import time

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from . import config as C
from .data import load_split
from .features import FEATURE_SETS, get_xy
from .models import get_models

SCORING = {
    "f1_macro": "f1_macro",
    "balanced_accuracy": "balanced_accuracy",
    "accuracy": "accuracy",
    "roc_auc": "roc_auc",
}


def run():
    C.ensure_dirs()
    df, tr, _ = load_split()
    cv = StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
    rows, best_params = [], {}
    for fs in FEATURE_SETS:
        X, y = get_xy(df, fs)
        Xtr, ytr = X.iloc[tr], y.iloc[tr]
        for name, role, pipe, grid in get_models(X.shape[1]):
            t0 = time.time()
            gs = GridSearchCV(pipe, grid, scoring=SCORING, refit=C.SCORING_REFIT, cv=cv,
                              n_jobs=C.N_JOBS, return_train_score=True)
            gs.fit(Xtr, ytr)
            i = gs.best_index_
            r = gs.cv_results_
            params = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
            if "feature" in params:   # eşik kuralı: sütun indeksini isme çevir
                j = params["feature"]
                params["feature"] = list(X.columns)[j]
                m = gs.best_estimator_.named_steps["model"]
                sc = gs.best_estimator_.named_steps["scaler"]
                params["eşik (orijinal birim)"] = round(float(m.threshold_ * sc.scale_[j] + sc.mean_[j]), 3)
                params["yön"] = ">" if m.sign_ == 1 else "<"
            row = {"Özellik seti": fs, "Model": name, "Rol": role,
                   "En iyi parametreler": json.dumps(params, ensure_ascii=False, default=str),
                   "Denenen kombinasyon": len(r["params"]), "Süre (sn)": round(time.time() - t0, 1)}
            for s in SCORING:
                row[f"CV {s} ort"] = r[f"mean_test_{s}"][i]
                row[f"CV {s} std"] = r[f"std_test_{s}"][i]
            row["Eğitim f1_macro ort"] = r["mean_train_f1_macro"][i]
            rows.append(row)
            best_params[f"{fs}|{name}"] = params
            joblib.dump(gs.best_estimator_, C.MODEL_DIR / f"{fs}__{_slug(name)}.joblib")
            print(f"[train] {fs:18s} {name:28s} CV f1_macro={row['CV f1_macro ort']:.4f}"
                  f"±{row['CV f1_macro std']:.4f}  BA={row['CV balanced_accuracy ort']:.4f}"
                  f"  ({row['Süre (sn)']} sn)")
    res = pd.DataFrame(rows)
    res.to_csv(C.TAB_DIR / "cv_sonuclari.csv", index=False, float_format="%.4f")
    (C.TAB_DIR / "en_iyi_parametreler.json").write_text(
        json.dumps(best_params, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return res


def _slug(name: str) -> str:
    tr = str.maketrans({"ş": "s", "ı": "i", "ö": "o", "ü": "u", "ç": "c", "ğ": "g",
                        "Ş": "S", "İ": "I", "Ö": "O", "Ü": "U", "Ç": "C", "Ğ": "G",
                        " ": "_", "(": "", ")": ""})
    return name.translate(tr)


if __name__ == "__main__":
    run()
