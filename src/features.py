"""Türetilmiş şekil özellikleri.

Hepsi tek bir satırın kendi değerlerinden hesaplanır; veriden istatistik (ortalama, min-max vb.)
öğrenmez. Bu yüzden bölmeden önce ya da sonra uygulanmaları veri sızıntısı yaratmaz.
"""
import numpy as np
import pandas as pd

from . import config as C


def add_shape_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Aspect_Ratio"] = out.Major_Axis_Length / out.Minor_Axis_Length    # uzunluk / en
    out["Roundness"] = 4 * np.pi * out.Area / out.Perimeter ** 2           # 1 = tam daire
    out["Solidity"] = out.Area / out.Convex_Area                           # girinti / kırıklık
    out["Compactness"] = np.sqrt(4 * out.Area / np.pi) / out.Major_Axis_Length
    return out


FEATURE_SETS = {
    "ham7": C.RAW_FEATURES,
    "ham7+turetilmis4": C.RAW_FEATURES + C.ENGINEERED_FEATURES,
}


def get_xy(df: pd.DataFrame, feature_set: str):
    d = add_shape_features(df)
    X = d[FEATURE_SETS[feature_set]]
    y = (d[C.TARGET] == C.POSITIVE_CLASS).astype(int)   # Cammeo = 1, Osmancik = 0
    return X, y
