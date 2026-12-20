"""Tüm deney ayarları tek yerde. Sonuçların tekrar üretilebilmesi için burayı değiştirmeyin."""
from pathlib import Path

# --- Rastgelelik ve bölme ---------------------------------------------------
RANDOM_STATE = 42          # split, CV ve modellerde kullanılan sabit tohum
TEST_SIZE = 0.20           # %80 eğitim / %20 test, sınıf oranı korunarak (stratified)
CV_FOLDS = 5               # eğitim kümesi içinde StratifiedKFold kat sayısı
SCORING_REFIT = "f1_macro" # hiperparametre seçiminde kullanılan ana metrik
N_JOBS = -1

# --- Veri ---------------------------------------------------------------------
DATA_URL = "https://archive.ics.uci.edu/static/public/545/rice+cammeo+and+osmancik.zip"
DATA_DOI = "https://doi.org/10.24432/C5MW4Z"
RAW_FILE = "Rice_Cammeo_Osmancik.arff"

TARGET = "Class"
POSITIVE_CLASS = "Cammeo"  # azınlık sınıfı; ROC-AUC ve ikili metriklerde "pozitif" kabul edilir
CLASSES = ["Cammeo", "Osmancik"]

RAW_FEATURES = [
    "Area", "Perimeter", "Major_Axis_Length", "Minor_Axis_Length",
    "Eccentricity", "Convex_Area", "Extent",
]
ENGINEERED_FEATURES = ["Aspect_Ratio", "Roundness", "Solidity", "Compactness"]

# --- Klasörler ----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SQL_DIR = ROOT / "sql"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"
MODEL_DIR = OUT_DIR / "models"

CLEAN_CSV = PROCESSED_DIR / "rice_clean.csv"
SPLIT_CSV = PROCESSED_DIR / "split_indices.csv"
DB_FILE = DATA_DIR / "rice.db"

CLASS_COLORS = {"Cammeo": "#C0392B", "Osmancik": "#2471A3"}


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, FIG_DIR, TAB_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
