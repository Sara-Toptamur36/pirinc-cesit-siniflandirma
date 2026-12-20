"""Bölme duyarlılığı: ana sonuç tek bir eğitim/test bölmesinin şansına mı bağlı?

Deney, 10 farklı seed ile (1–10) tabakalı %80/%20 bölmelerde baştan tekrarlanır. Her bölmede
hiperparametreler ve eşik yalnız o bölmenin eğitim kısmında 5-katlı CV ile YENİDEN seçilir.
Ana sonuçlardan sonra eklenmiştir; hiçbir model seçimini değiştirmez. Bölmeler aynı taneleri
paylaştığı için bağımsız değildir; bu nedenle p değeri hesaplanmaz, yalnız dağılım raporlanır.

Çalıştırma:  python -m src.robustness   (yaklaşık 2–5 dakika; src.main içinde değildir)
"""
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from . import config as C
from .evaluate import _score
from .features import get_xy
from .models import get_models

SEEDS = range(1, 11)
RULE = "Eşik kuralı (tek özellik)"
FEATURES = {RULE: "ham7"}                 # diğer modeller ana deneydeki gibi 11 özellik kullanır


def run():
    C.ensure_dirs()
    df = pd.read_csv(C.CLEAN_CSV)
    rows = []
    for seed in SEEDS:
        for name, _, pipe, grid in get_models(len(C.RAW_FEATURES)):
            if name.startswith("Dummy"):
                continue
            X, y = get_xy(df, FEATURES.get(name, "ham7+turetilmis4"))
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=C.TEST_SIZE, stratify=y, random_state=seed)
            cv = StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
            gs = GridSearchCV(pipe, grid, scoring=C.SCORING_REFIT, cv=cv, n_jobs=C.N_JOBS).fit(Xtr, ytr)
            p = gs.predict(Xte)
            rows.append({"Seed": seed, "Model": name, "f1_macro": f1_score(yte, p, average="macro"),
                         "BA": balanced_accuracy_score(yte, p),
                         "ROC-AUC": roc_auc_score(yte, _score(gs.best_estimator_, Xte))})
        print(f"[robustness] seed {seed} bitti", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(C.TAB_DIR / "bolme_duyarliligi_ayrinti.csv", index=False, float_format="%.4f")
    f1 = d.pivot(index="Seed", columns="Model", values="f1_macro")
    out = []
    for m in [RULE, "kNN", "RandomForest", "LogisticRegression"]:
        g, diff = d[d["Model"] == m], f1[m] - f1[RULE]
        out.append({"Model": m, "f1_macro ort": g["f1_macro"].mean(), "f1_macro std": g["f1_macro"].std(),
                    "f1_macro min": g["f1_macro"].min(), "f1_macro maks": g["f1_macro"].max(),
                    "BA ort": g["BA"].mean(), "ROC-AUC ort": g["ROC-AUC"].mean(),
                    "Kurala göre fark ort": diff.mean(), "Kurala göre fark std": diff.std(),
                    "Kuraldan yüksek olduğu bölme": int((diff > 0).sum()),
                    "≥ 0,90 olan bölme": int((g["f1_macro"] >= 0.90).sum())})
    t = pd.DataFrame(out)
    t.to_csv(C.TAB_DIR / "bolme_duyarliligi.csv", index=False, float_format="%.4f")
    print(t.to_string(float_format="%.4f"))
    return t


if __name__ == "__main__":
    run()
