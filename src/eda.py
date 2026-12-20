"""Keşifsel Veri Analizi: grafikler (outputs/figures) ve tablolar (outputs/tables).

Tüm grafikler ve istatistikler YALNIZ EĞİTİM KÜMESİNDE (3.048 tane) hesaplanır; test kümesi
keşif aşamasında hiç görülmez. Aykırı değer tablosu ise veri kalitesi kontrolüdür ve tüm temiz
veride hesaplanır (hiçbir satır silinmez).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from .features import add_shape_features

plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 240, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
ALL_FEATS = C.RAW_FEATURES + C.ENGINEERED_FEATURES


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / name, bbox_inches="tight")
    plt.close(fig)


def class_distribution(df):
    counts = df[C.TARGET].value_counts().reindex(C.CLASSES)
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    bars = ax.bar(counts.index, counts.values, color=[C.CLASS_COLORS[c] for c in counts.index])
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 30, f"{v}\n(%{100 * v / counts.sum():.1f})",
                ha="center", va="bottom")
    ax.set_ylabel("Tane sayısı")
    ax.set_title("Sınıf dağılımı (eğitim kümesi)")
    ax.set_ylim(0, counts.max() * 1.25)
    _save(fig, "E1_sinif_dagilimi.png")


def descriptive_table(df):
    """Sınıf bazında betimsel istatistik + Mann-Whitney U testi + etki büyüklüğü (Cohen's d)."""
    rows = []
    for f in ALL_FEATS:
        a = df.loc[df[C.TARGET] == "Cammeo", f]
        b = df.loc[df[C.TARGET] == "Osmancik", f]
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        pooled = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
        rows.append({
            "Özellik": f,
            "Cammeo ort.": a.mean(), "Cammeo std": a.std(),
            "Osmancik ort.": b.mean(), "Osmancik std": b.std(),
            "Mann-Whitney p": p, "Cohen d": (a.mean() - b.mean()) / pooled,
        })
    t = pd.DataFrame(rows)
    t["|d| sırası"] = t["Cohen d"].abs().rank(ascending=False).astype(int)
    t = t.sort_values("|d| sırası")
    t.to_csv(C.TAB_DIR / "E2_betimsel_istatistik.csv", index=False, float_format="%.4g")
    df[C.RAW_FEATURES].describe().T.to_csv(C.TAB_DIR / "E2_genel_ozet.csv", float_format="%.4g")
    return t


def boxplots(df):
    n = len(ALL_FEATS)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(8.4, 1.95 * rows))
    for ax, f in zip(axes.flat, ALL_FEATS):
        data = [df.loc[df[C.TARGET] == c, f] for c in C.CLASSES]
        bp = ax.boxplot(data, tick_labels=C.CLASSES, patch_artist=True, widths=0.6,
                        flierprops={"markersize": 2, "alpha": 0.4})
        for patch, c in zip(bp["boxes"], C.CLASSES):
            patch.set_facecolor(C.CLASS_COLORS[c]); patch.set_alpha(0.55)
        ax.set_title(f + (" *" if f in C.ENGINEERED_FEATURES else ""), fontsize=10)
        ax.tick_params(axis="x", labelsize=8.5)
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.suptitle("Boyut ve şekil özelliklerinin sınıflara göre dağılımı (* = türetilmiş)", y=1.0)
    _save(fig, "E3_kutu_grafikleri.png")


def density_plots(df):
    feats = ["Major_Axis_Length", "Area", "Eccentricity", "Aspect_Ratio", "Minor_Axis_Length", "Extent"]
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 4.4))
    for ax, f in zip(axes.flat, feats):
        lo, hi = df[f].min(), df[f].max()
        grid = np.linspace(lo, hi, 300)
        for c in C.CLASSES:
            v = df.loc[df[C.TARGET] == c, f]
            ax.hist(v, bins=40, density=True, alpha=0.35, color=C.CLASS_COLORS[c], label=c)
            ax.plot(grid, stats.gaussian_kde(v)(grid), color=C.CLASS_COLORS[c], lw=1.8)
        ax.set_title(f)
    axes.flat[0].legend(fontsize=8)
    for ax in axes.flat:
        ax.locator_params(axis="x", nbins=4)
    fig.suptitle("Sınıflara göre yoğunluk dağılımları (örtüşen bölge = zor taneler)")
    _save(fig, "E4_yogunluk_dagilimlari.png")


def correlation(df):
    corr = df[ALL_FEATS].corr()
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(ALL_FEATS)), ALL_FEATS, rotation=45, ha="right", fontsize=10)
    ax.set_yticks(range(len(ALL_FEATS)), ALL_FEATS, fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Pearson korelasyon matrisi")
    _save(fig, "E5_korelasyon.png")
    corr.to_csv(C.TAB_DIR / "E5_korelasyon.csv", float_format="%.3f")


def scatter_pairs(df):
    pairs = [("Major_Axis_Length", "Minor_Axis_Length"), ("Area", "Eccentricity"),
             ("Aspect_Ratio", "Extent")]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.1))
    for ax, (x, y) in zip(axes, pairs):
        for c in C.CLASSES[::-1]:
            s = df[df[C.TARGET] == c]
            ax.scatter(s[x], s[y], s=5, alpha=0.4, color=C.CLASS_COLORS[c], label=c)
        ax.set_xlabel(x); ax.set_ylabel(y)
        ax.locator_params(axis="x", nbins=4)
    axes[0].legend(markerscale=3, fontsize=8)
    fig.suptitle("Özellik çiftlerinde sınıfların ayrışması")
    _save(fig, "E6_sacilim.png")


def pca_plot(df):
    """Ölçekleyici ve PCA YALNIZ eğitim kümesine uydurulur; tüm taneler bu eksenlere izdüşürülür.

    Grafik betimseldir ve modellere girdi değildir; yine de vizedeki 'ölçekleme yalnız eğitim
    verisinde öğrenilir' ilkesi burada da korunur.
    """
    from sklearn.decomposition import PCA
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from .data import load_split
    _, tr, _ = load_split()
    pipe = make_pipeline(StandardScaler(), PCA(n_components=2, random_state=C.RANDOM_STATE))
    df = df.iloc[tr]                      # yalnız eğitim taneleri uydurulur ve çizilir
    pipe.fit(df[C.RAW_FEATURES])
    pca = pipe.named_steps["pca"]
    P = pipe.transform(df[C.RAW_FEATURES])
    fig, ax = plt.subplots(figsize=(4.6, 3.5))
    for c in C.CLASSES[::-1]:
        m = (df[C.TARGET] == c).to_numpy()
        ax.scatter(P[m, 0], P[m, 1], s=5, alpha=0.4, color=C.CLASS_COLORS[c], label=c)
    ev = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 (%{100 * ev[0]:.1f})"); ax.set_ylabel(f"PC2 (%{100 * ev[1]:.1f})")
    ax.legend(markerscale=3)
    ax.set_title("PCA 2B izdüşüm")
    _save(fig, "E7_pca.png")


def outlier_table(df):
    rows = []
    for f in C.RAW_FEATURES:
        q1, q3 = df[f].quantile([0.25, 0.75])
        iqr = q3 - q1
        m = (df[f] < q1 - 1.5 * iqr) | (df[f] > q3 + 1.5 * iqr)
        rows.append({"Özellik": f, "Alt sınır": q1 - 1.5 * iqr, "Üst sınır": q3 + 1.5 * iqr,
                     "Aykırı sayısı": int(m.sum()),
                     "Cammeo": int((m & (df[C.TARGET] == "Cammeo")).sum()),
                     "Osmancik": int((m & (df[C.TARGET] == "Osmancik")).sum())})
    pd.DataFrame(rows).to_csv(C.TAB_DIR / "aykiri_degerler.csv", index=False, float_format="%.4g")


def run():
    C.ensure_dirs()
    from .data import load_split
    full, tr, _ = load_split()
    full = add_shape_features(full)
    outlier_table(full)                   # veri kalitesi kontrolü: tüm temiz veri
    df = full.iloc[tr].reset_index(drop=True)   # keşifsel analiz: yalnız eğitim kümesi
    class_distribution(df)
    t = descriptive_table(df)
    boxplots(df)
    density_plots(df)
    correlation(df)
    scatter_pairs(df)
    pca_plot(full)                        # fonksiyon kendi içinde yalnız eğitim satırlarını kullanır
    print("[eda] grafikler ->", C.FIG_DIR.relative_to(C.ROOT))
    return t


if __name__ == "__main__":
    print(run().to_string())
