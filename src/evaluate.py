"""Test değerlendirmesi ve hata analizi.

Kurallar:
  * Her model için özellik seti ve hiperparametreler train.py'de YALNIZ CV ile seçildi.
  * Test kümesi burada, yalnız seçilmiş modellerle değerlendirilir; buradaki sonuçlara
    bakılarak hiçbir ayar değiştirilmez.
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             balanced_accuracy_score, brier_score_loss, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

from . import config as C
from .data import load_split
from .features import add_shape_features, get_xy
from .train import _slug

plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 240, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
LABELS = ["Osmancik", "Cammeo"]          # 0, 1
MAIN = ["Eşik kuralı (tek özellik)", "kNN", "RandomForest", "LogisticRegression"]


def select_configs(cv: pd.DataFrame) -> pd.DataFrame:
    """Her model için CV f1_macro'su en yüksek özellik setini seç (eşitlikte basit olan: ham7)."""
    cv = cv.copy()
    cv["_order"] = (cv["Özellik seti"] != "ham7").astype(int)
    cv = cv.sort_values(["Model", "CV f1_macro ort", "_order"], ascending=[True, False, True])
    sel = cv.groupby("Model", sort=False).head(1).drop(columns="_order")
    order = ["Dummy (most_frequent)", "Dummy (stratified)"] + MAIN
    return sel.set_index("Model").loc[order].reset_index()


def _score(model, X):
    """ROC için sürekli skor: olasılık varsa P(Cammeo), yoksa decision_function (eşik kuralı)."""
    return model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X)


def bootstrap_ci(y, p, fn, n=1000):
    rng = np.random.default_rng(C.RANDOM_STATE)
    y, p = np.asarray(y), np.asarray(p)
    vals = [fn(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return np.percentile(vals, [2.5, 97.5])


def mcnemar(y, pa, pb):
    a_ok, b_ok = pa == y, pb == y
    b, c = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return b, c, p


def run():
    C.ensure_dirs()
    df, tr, te = load_split()
    cv = pd.read_csv(C.TAB_DIR / "cv_sonuclari.csv")
    sel = select_configs(cv)

    preds, probas, models, Xtests = {}, {}, {}, {}
    rows = []
    for _, s in sel.iterrows():
        name, fs = s["Model"], s["Özellik seti"]
        X, y = get_xy(df, fs)
        Xte, yte = X.iloc[te], y.iloc[te].to_numpy()
        m = joblib.load(C.MODEL_DIR / f"{fs}__{_slug(name)}.joblib")
        p = m.predict(Xte)
        pr = _score(m, Xte)
        preds[name], probas[name], models[name], Xtests[name] = p, pr, m, Xte
        lo, hi = bootstrap_ci(yte, p, lambda a, b: f1_score(a, b, average="macro"))
        rows.append({
            "Model": name, "Rol": s["Rol"], "Özellik seti": fs,
            "Parametreler": s["En iyi parametreler"],
            "CV f1_macro": f'{s["CV f1_macro ort"]:.4f} ± {s["CV f1_macro std"]:.4f}',
            "CV BA": f'{s["CV balanced_accuracy ort"]:.4f} ± {s["CV balanced_accuracy std"]:.4f}',
            "Test f1_macro": f1_score(yte, p, average="macro"),
            "Test f1_macro %95 GA": f"[{lo:.3f}, {hi:.3f}]",
            "Test BA": balanced_accuracy_score(yte, p),
            "Test Accuracy": accuracy_score(yte, p),
            "Precision Cammeo": precision_score(yte, p, pos_label=1, zero_division=0),
            "Recall Cammeo": recall_score(yte, p, pos_label=1),
            "Precision Osmancik": precision_score(yte, p, pos_label=0, zero_division=0),
            "Recall Osmancik": recall_score(yte, p, pos_label=0),
            "Test ROC-AUC": roc_auc_score(yte, pr),
        })
        rep = classification_report(yte, p, target_names=LABELS, digits=4, zero_division=0)
        (C.TAB_DIR / f"rapor_{_slug(name)}.txt").write_text(rep, encoding="utf-8")
    y_test = yte
    res = pd.DataFrame(rows)
    res.to_csv(C.TAB_DIR / "test_sonuclari.csv", index=False, float_format="%.4f")

    _confusion_matrices(y_test, preds)
    _roc_curves(y_test, probas)
    _importance(models, Xtests, y_test)
    _error_analysis(df, te, y_test, preds, probas)
    _mcnemar_table(y_test, preds)
    _ablation(cv)
    _auc_differences(y_test, probas)
    _calibration(df, tr, te, y_test, probas)
    print(res[["Model", "Özellik seti", "Test f1_macro", "Test BA", "Test ROC-AUC"]]
          .to_string(index=False, float_format="%.4f"))
    return res


def _confusion_matrices(y, preds):
    names = ["Dummy (most_frequent)"] + MAIN
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.7))
    for ax, n in zip(axes.flat, names):
        ConfusionMatrixDisplay(confusion_matrix(y, preds[n], labels=[1, 0]),
                               display_labels=["Cammeo", "Osmancik"]).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d", text_kw={"fontsize": 12})
        ax.set_title(n, fontsize=10)
        ax.tick_params(labelsize=8)
        ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek")
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    fig.suptitle("Karışıklık matrisleri (test kümesi, n = %d)" % len(y))
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "M1_karisiklik_matrisleri.png", bbox_inches="tight")
    plt.close(fig)


def _roc_curves(y, probas):
    fig, ax = plt.subplots(figsize=(4.4, 4.1))
    for n in MAIN + ["Dummy (most_frequent)"]:
        RocCurveDisplay.from_predictions(y, probas[n], name=n, ax=ax, plot_chance_level=False)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("Yanlış pozitif oranı (1 − Osmancik recall)")
    ax.set_ylabel("Doğru pozitif oranı (Cammeo recall)")
    ax.set_title("ROC eğrileri (test)")
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "M2_roc.png", bbox_inches="tight"); plt.close(fig)


def _importance(models, Xtests, y):
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.1))
    rf = models["RandomForest"].named_steps["model"]
    cols = Xtests["RandomForest"].columns
    imp = pd.Series(rf.feature_importances_, index=cols).sort_values()
    imp.plot.barh(ax=axes[0], color="#555")
    axes[0].set_title("RF: Gini önemi")
    out = {"RF_gini": imp.to_dict()}
    for ax, n in zip(axes[1:], ["RandomForest", "kNN"]):
        r = permutation_importance(models[n], Xtests[n], y, scoring="f1_macro", n_repeats=30,
                                   random_state=C.RANDOM_STATE, n_jobs=C.N_JOBS)
        s = pd.Series(r.importances_mean, index=Xtests[n].columns)
        e = pd.Series(r.importances_std, index=Xtests[n].columns)
        o = s.sort_values().index
        ax.barh(o, s[o], xerr=e[o], color="#2471A3")
        ax.set_title(f"{n.replace('RandomForest', 'RF')}: permütasyon önemi")
        out[f"{n}_perm"] = s.to_dict()
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "M3_ozellik_onemi.png", bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(out).to_csv(C.TAB_DIR / "ozellik_onemi.csv", float_format="%.4f")


def _error_analysis(df, te, y, preds, probas):
    d = add_shape_features(df).iloc[te].reset_index(drop=True)
    d["Gerçek"] = np.where(y == 1, "Cammeo", "Osmancik")
    for n in ["Eşik kuralı (tek özellik)", "kNN", "RandomForest"]:
        d[f"Tahmin {n}"] = np.where(preds[n] == 1, "Cammeo", "Osmancik")
    d["P(Cammeo) RF"] = probas["RandomForest"]
    wrong = {n: preds[n] != y for n in MAIN}
    d["Hatalı model sayısı (4 model)"] = sum(wrong.values())
    err_rf = d[wrong["RandomForest"]].copy()
    err_rf.sort_values("P(Cammeo) RF").to_csv(C.TAB_DIR / "hata_ornekleri_RF.csv",
                                              index=False, float_format="%.4f")

    # Hata türleri ve "zor taneler"
    summ = []
    for n in MAIN:
        p = preds[n]
        summ.append({"Model": n,
                     "FN (Cammeo→Osmancik)": int(((y == 1) & (p == 0)).sum()),
                     "FP (Osmancik→Cammeo)": int(((y == 0) & (p == 1)).sum()),
                     "Toplam hata": int((p != y).sum())})
    summ = pd.DataFrame(summ)
    k = d["Hatalı model sayısı (4 model)"]
    summ.loc[len(summ)] = {"Model": "Dört modelin de yanıldığı tane", "Toplam hata": int((k == 4).sum())}
    summ.loc[len(summ)] = {"Model": "En az bir modelin yanıldığı tane", "Toplam hata": int((k >= 1).sum())}
    summ.to_csv(C.TAB_DIR / "hata_ozeti.csv", index=False)

    # Doğru vs hatalı sınıflanan tanelerin özellik ortalamaları (RF)
    feats = ["Major_Axis_Length", "Area", "Eccentricity", "Aspect_Ratio", "Minor_Axis_Length"]
    comp = d.assign(Durum=np.where(wrong["RandomForest"], "hatalı", "doğru")) \
            .groupby(["Gerçek", "Durum"])[feats].mean()
    comp.to_csv(C.TAB_DIR / "hata_ozellik_karsilastirma_RF.csv", float_format="%.3f")

    # Görsel: hatalı taneler özellik uzayında nerede?
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5))
    for ax, (x, yy) in zip(axes, [("Major_Axis_Length", "Minor_Axis_Length"),
                                  ("Major_Axis_Length", "Eccentricity")]):
        for c in ["Osmancik", "Cammeo"]:
            s = d[(d["Gerçek"] == c) & ~wrong["RandomForest"]]
            ax.scatter(s[x], s[yy], s=8, alpha=0.3, color=C.CLASS_COLORS[c], label=f"{c} (doğru)")
        for c, mk in [("Osmancik", "x"), ("Cammeo", "^")]:
            s = d[(d["Gerçek"] == c) & wrong["RandomForest"]]
            ax.scatter(s[x], s[yy], s=22, marker=mk, color="black",
                       label=f"Gerçek {c}, hatalı ({len(s)})")
        ax.set_xlabel(x); ax.set_ylabel(yy)
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("RandomForest'ın hatalı sınıfladığı test taneleri (sınıfların örtüştüğü bölge)")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "M4_hata_analizi.png", bbox_inches="tight")
    plt.close(fig)

    # Olasılık dağılımı: model ne kadar emin?
    fig, ax = plt.subplots(figsize=(5.8, 3.3))
    for c in ["Osmancik", "Cammeo"]:
        ax.hist(d.loc[d["Gerçek"] == c, "P(Cammeo) RF"], bins=30, alpha=0.5,
                color=C.CLASS_COLORS[c], label=f"Gerçek {c}")
    ax.axvline(0.5, color="k", ls="--", lw=1)
    ax.set_xlabel("RF tahmini P(Cammeo)"); ax.set_ylabel("Tane sayısı"); ax.legend()
    ax.set_title("RF olasılık dağılımı (0,5 çevresi = belirsiz taneler)")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "M5_olasilik_dagilimi.png", bbox_inches="tight")
    plt.close(fig)


def _mcnemar_table(y, preds):
    pairs = [("RandomForest", "kNN"), ("RandomForest", "Eşik kuralı (tek özellik)"),
             ("kNN", "Eşik kuralı (tek özellik)"), ("LogisticRegression", "RandomForest"),
             ("RandomForest", "Dummy (most_frequent)")]
    rows = []
    for a, b in pairs:
        n_a, n_b, p = mcnemar(y, preds[a], preds[b])
        rows.append({"A": a, "B": b, "Yalnız A doğru": n_a, "Yalnız B doğru": n_b,
                     "McNemar p (kesin)": p, "Anlamlı (p<0,05)": "evet" if p < 0.05 else "hayır"})
    pd.DataFrame(rows).to_csv(C.TAB_DIR / "mcnemar.csv", index=False, float_format="%.4g")


def _ablation(cv):
    """Türetilmiş özelliklerin katkısı — yalnız CV skorlarıyla (test kullanılmadan)."""
    t = cv.pivot_table(index="Model", columns="Özellik seti", values="CV f1_macro ort")
    t["Fark (türetilmiş − ham)"] = t["ham7+turetilmis4"] - t["ham7"]
    t.to_csv(C.TAB_DIR / "ablasyon_turetilmis_ozellikler.csv", float_format="%.4f")



def _auc_differences(y, scores, n=1000):
    """Öğrenen modeller − eşik kuralı (tane uzunluğu) ROC-AUC farkı, eşli bootstrap %95 GA."""
    rng = np.random.default_rng(C.RANDOM_STATE)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(n)]
    base = scores["Eşik kuralı (tek özellik)"]
    rows = []
    for m in ["kNN", "RandomForest", "LogisticRegression"]:
        d = [roc_auc_score(y[i], scores[m][i]) - roc_auc_score(y[i], base[i]) for i in idx]
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append({"Model": m, "AUC": roc_auc_score(y, scores[m]), "AUC eşik kuralı": roc_auc_score(y, base),
                     "Fark": roc_auc_score(y, scores[m]) - roc_auc_score(y, base), "GA alt": lo, "GA üst": hi})
    pd.DataFrame(rows).to_csv(C.TAB_DIR / "auc_farklari.csv", index=False, float_format="%.4f")


def _calibration(df, tr, te, y, probas):
    """Olasılıklar güvenilir mi? Brier skoru, güvenilirlik eğrisi ve belirsiz bölgenin hata payı.

    'LR (yalnız uzunluk)': tek özellikten de olasılık üretilebildiğini gösteren kıyas (yalnız eğitimde fit).
    """
    X, yy = get_xy(df, "ham7")
    L = X[["Major_Axis_Length"]]
    mu, sd = L.iloc[tr].mean(), L.iloc[tr].std()
    one = LogisticRegression().fit((L.iloc[tr] - mu) / sd, yy.iloc[tr])
    P = {"kNN": probas["kNN"], "RandomForest": probas["RandomForest"],
         "LogisticRegression": probas["LogisticRegression"],
         "LR (yalnız uzunluk)": one.predict_proba((L.iloc[te] - mu) / sd)[:, 1]}
    prior = float(yy.iloc[tr].mean())
    rows = [{"Model": "Sabit olasılık (sınıf oranı)", "Brier": brier_score_loss(y, np.full(len(y), prior))}]
    fig, ax = plt.subplots(figsize=(4.8, 4))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Kusursuz kalibrasyon")
    for m, p in P.items():
        err, mid = (p > 0.5).astype(int) != y, (p >= 0.2) & (p <= 0.8)
        rows.append({"Model": m, "Brier": brier_score_loss(y, p), "Belirsiz tane (0,2–0,8)": int(mid.sum()),
                     "Belirsizdeki hata": int((err & mid).sum()), "Toplam hata": int(err.sum())})
        t, q = calibration_curve(y, p, n_bins=8, strategy="quantile")
        ax.plot(q, t, marker="o", ms=4, label=m)
    ax.set_xlabel("Tahmin edilen P(Cammeo)"); ax.set_ylabel("Gerçek Cammeo oranı")
    ax.set_title("Kalibrasyon eğrileri (test kümesi)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "M6_kalibrasyon.png", bbox_inches="tight"); plt.close(fig)
    pd.DataFrame(rows).to_csv(C.TAB_DIR / "kalibrasyon.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    run()
