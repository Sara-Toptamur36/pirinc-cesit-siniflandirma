"""Baseline'lar, modeller ve hiperparametre ızgaraları.

Her model bir sklearn Pipeline'dır: StandardScaler -> model.
Pipeline sayesinde ölçekleyici her CV katında yalnızca o katın eğitim kısmına fit edilir
(veri sızıntısı önlemi). Ölçekleme RF ve eşik kuralı için gereksizdir ama zararsızdır;
tüm modeller aynı düzende kalsın diye korunmuştur.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from . import config as C


class ThresholdRule(ClassifierMixin, BaseEstimator):
    """Tek özellik eşik kuralı: 'özellik > t ise sınıf 1'.

    `feature` hangi sütunun kullanılacağını seçer (hiperparametre).
    Eşik t ve yön, YALNIZCA fit'e verilen eğitim verisinde Balanced Accuracy'yi
    en yüksek yapan değer olarak seçilir -> test bilgisi sızmaz.
    criterion="f1_macro" seçeneği yalnız duyarlılık analizinde (src/sensitivity.py) kullanılır.
    """

    def __init__(self, feature=0, criterion="balanced_accuracy"):
        self.feature = feature
        self.criterion = criterion

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        x = X[:, self.feature]
        cand = np.unique(np.quantile(x, np.linspace(0.01, 0.99, 197)))
        best = (-1, None, None)
        for t in cand:
            for sign in (1, -1):
                pred = (sign * x > sign * t).astype(int)
                tpr = (pred[y == 1] == 1).mean()
                tnr = (pred[y == 0] == 0).mean()
                if self.criterion == "f1_macro":
                    score = f1_score(y, pred, average="macro")
                else:
                    score = (tpr + tnr) / 2
                if score > best[0]:
                    best = (score, t, sign)
        _, self.threshold_, self.sign_ = best
        return self

    def decision_function(self, X):
        """Eşiğe işaretli uzaklık. Sürekli skor olduğu için ROC-AUC diğer modellerle aynı
        koşulda hesaplanır (0/1 tahmin verilseydi AUC, Balanced Accuracy'ye eşit çıkardı)."""
        check_is_fitted(self, "threshold_")
        x = np.asarray(X, dtype=float)[:, self.feature]
        return self.sign_ * (x - self.threshold_)

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


def _pipe(model):
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def get_models(n_features: int):
    """(isim, rol, pipeline, ızgara) listesi."""
    rs = C.RANDOM_STATE
    return [
        ("Dummy (most_frequent)", "baseline",
         _pipe(DummyClassifier(strategy="most_frequent")), {}),
        ("Dummy (stratified)", "baseline",
         _pipe(DummyClassifier(strategy="stratified", random_state=rs)), {}),
        ("Eşik kuralı (tek özellik)", "baseline",
         _pipe(ThresholdRule()), {"model__feature": list(range(n_features))}),
        ("LogisticRegression", "referans",
         _pipe(LogisticRegression(max_iter=2000, random_state=rs)),
         {"model__C": [0.01, 0.1, 1, 10, 100]}),
        ("kNN", "model",
         _pipe(KNeighborsClassifier()),
         {"model__n_neighbors": [3, 5, 7, 9, 11, 15, 21, 31, 41, 51, 75, 101, 151, 201],
          "model__weights": ["uniform", "distance"],
          "model__p": [1, 2]}),
        ("RandomForest", "model",
         _pipe(RandomForestClassifier(random_state=rs, n_jobs=1)),
         {"model__n_estimators": [200, 500],
          "model__max_depth": [None, 5, 10],
          "model__min_samples_leaf": [1, 3, 5],
          "model__class_weight": [None, "balanced"]}),
    ]
