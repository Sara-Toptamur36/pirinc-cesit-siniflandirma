"""Veri edinme, kalite kontrolü, temizleme ve SQL sorguları."""
import sqlite3
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from scipy.io import arff

from . import config as C


def download_raw(force: bool = False) -> None:
    """UCI'den zip dosyasını indirir ve açar (dosya zaten varsa atlar)."""
    C.ensure_dirs()
    arff_path = C.RAW_DIR / C.RAW_FILE
    if arff_path.exists() and not force:
        return
    zip_path = C.RAW_DIR / "rice.zip"
    print(f"[data] indiriliyor: {C.DATA_URL}")
    urllib.request.urlretrieve(C.DATA_URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extract(C.RAW_FILE, C.RAW_DIR)


def load_raw() -> pd.DataFrame:
    data, _ = arff.loadarff(C.RAW_DIR / C.RAW_FILE)
    df = pd.DataFrame(data)
    df[C.TARGET] = df[C.TARGET].str.decode("utf-8").str.strip()
    return df


def quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Temizlik öncesi kontrollerin tablo halinde özeti (raporda 'öncesi/sonrası' için)."""
    f = df[C.RAW_FEATURES]
    q1, q3 = f.quantile(0.25), f.quantile(0.75)
    iqr = q3 - q1
    iqr_out = ((f < q1 - 1.5 * iqr) | (f > q3 + 1.5 * iqr)).sum()
    checks = {
        "Satır sayısı": len(df),
        "Sütun sayısı": df.shape[1],
        "Eksik değer (toplam)": int(df.isna().sum().sum()),
        "Birebir tekrarlı satır": int(df.duplicated().sum()),
        "Aynı özellik, farklı etiket (çelişkili)": int(
            (f.duplicated(keep=False) & ~df.duplicated(keep=False)).sum()),
        "Geçersiz: Area <= 0": int((df.Area <= 0).sum()),
        "Geçersiz: Minor > Major eksen": int((df.Minor_Axis_Length > df.Major_Axis_Length).sum()),
        "Geçersiz: Area > Convex_Area": int((df.Area > df.Convex_Area).sum()),
        "Geçersiz: Extent [0,1] dışı": int((~df.Extent.between(0, 1)).sum()),
        "Geçersiz: Eccentricity [0,1] dışı": int((~df.Eccentricity.between(0, 1)).sum()),
        "Bilinmeyen sınıf etiketi": int((~df[C.TARGET].isin(C.CLASSES)).sum()),
    }
    for col, n in iqr_out.items():
        checks[f"IQR aykırı (silinmedi): {col}"] = int(n)
    return pd.DataFrame({"Kontrol": list(checks), "Sayı": list(checks.values())})


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Yalnızca geçersiz ve tekrarlı kayıtları çıkarır.

    Aykırı değerler bilinçli olarak SİLİNMEZ: gerçek iri/kırık taneleri temsil edebilirler;
    RandomForest bunlara dayanıklıdır, kNN için ölçekleme Pipeline içinde yapılır.
    """
    out = df.copy()
    out = out[out[C.TARGET].isin(C.CLASSES)]
    out = out.dropna()
    valid = (
        (out.Area > 0)
        & (out.Minor_Axis_Length <= out.Major_Axis_Length)
        & (out.Area <= out.Convex_Area)
        & out.Extent.between(0, 1)
        & out.Eccentricity.between(0, 1)
    )
    out = out[valid].drop_duplicates()
    out[["Area", "Convex_Area"]] = out[["Area", "Convex_Area"]].astype(int)
    return out.reset_index(drop=True)


def data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    desc = {
        "Area": ("Tane sınırları içindeki piksel sayısı", "piksel"),
        "Perimeter": ("Tane sınırının çevre uzunluğu", "piksel"),
        "Major_Axis_Length": ("Taneye çizilebilen en uzun eksen", "piksel"),
        "Minor_Axis_Length": ("En kısa (dik) eksen", "piksel"),
        "Eccentricity": ("Aynı momentli elipsin basıklığı (0 = daire)", "oran"),
        "Convex_Area": ("Taneyi saran en küçük dışbükey kabuğun piksel sayısı", "piksel"),
        "Extent": ("Tane alanı / sınırlayıcı kutu alanı", "oran"),
        "Class": ("HEDEF: pirinç çeşidi (Cammeo / Osmancik)", "kategori"),
    }
    rows = []
    for col in df.columns:
        d, unit = desc[col]
        s = df[col]
        if s.dtype.kind == "i":
            rng = f"{s.min()} – {s.max()}"
        elif s.dtype.kind == "f":
            rng = f"{s.min():.4f} – {s.max():.4f}"
        else:
            rng = ", ".join(sorted(s.unique()))
        rows.append({"Değişken": col, "Tip": str(s.dtype), "Birim": unit,
                     "Açıklama": d, "Aralık / Değerler": rng, "Eksik": int(s.isna().sum())})
    return pd.DataFrame(rows)


def run_sql(df: pd.DataFrame) -> dict:
    """Temiz veriyi SQLite'a yükler ve sql/queries.sql içindeki sorguları çalıştırır.

    `bolme` tablosu her satırın eğitim/test etiketini tutar; keşif amaçlı sorgular yalnız
    eğitim satırlarını kullanır (veri kalitesi sorguları tüm veride çalışır).
    """
    split = pd.read_csv(C.SPLIT_CSV)
    with sqlite3.connect(C.DB_FILE) as con:
        df.rename_axis("row").to_sql("rice", con, if_exists="replace", index=True)
        split.to_sql("bolme", con, if_exists="replace", index=False)
        text = (C.SQL_DIR / "queries.sql").read_text(encoding="utf-8")
        results = {}
        for block in text.split(";"):
            lines = [l for l in block.strip().splitlines() if l.strip()]
            if not lines:
                continue
            name = lines[0].lstrip("- ").strip() if lines[0].startswith("--") else f"q{len(results)+1}"
            sql = "\n".join(l for l in lines if not l.startswith("--"))
            res = pd.read_sql_query(sql, con)
            results[name] = res
            res.to_csv(C.TAB_DIR / f"sql_{name}.csv", index=False)
    return results


def train_test_indices(df: pd.DataFrame):
    """Stratified train/test bölmesi. İndeksler dosyaya kaydedilir ki her adım aynı bölmeyi kullansın."""
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=C.TEST_SIZE, stratify=df[C.TARGET],
                              random_state=C.RANDOM_STATE)
    split = pd.Series("train", index=idx)
    split[te] = "test"
    pd.DataFrame({"row": idx, "split": split.values}).to_csv(C.SPLIT_CSV, index=False)
    return np.sort(tr), np.sort(te)


def load_split():
    df = pd.read_csv(C.CLEAN_CSV)
    s = pd.read_csv(C.SPLIT_CSV)
    tr = s.loc[s.split == "train", "row"].to_numpy()
    te = s.loc[s.split == "test", "row"].to_numpy()
    return df, tr, te


def run() -> pd.DataFrame:
    C.ensure_dirs()
    download_raw()
    raw = load_raw()
    before = quality_report(raw)
    df = clean(raw)
    after = quality_report(df)
    qa = before.merge(after, on="Kontrol", suffixes=(" (önce)", " (sonra)"))
    qa.to_csv(C.TAB_DIR / "data_quality.csv", index=False)
    df.to_csv(C.CLEAN_CSV, index=False)
    data_dictionary(df).to_csv(C.TAB_DIR / "data_dictionary.csv", index=False)
    train_test_indices(df)    # önce bölme: SQL'deki keşif sorgusu yalnız eğitim satırlarını kullanır
    run_sql(df)
    print(f"[data] ham {len(raw)} satır -> temiz {len(df)} satır; "
          f"sınıflar: {df[C.TARGET].value_counts().to_dict()}")
    return df


if __name__ == "__main__":
    run()
