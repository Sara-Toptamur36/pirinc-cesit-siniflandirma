"""Tüm akışı baştan sona çalıştırır:  python -m src.main"""
import platform
import sys
import time
import warnings

import sklearn

from . import config as C
from . import data, eda, evaluate, sensitivity, train


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore", category=FutureWarning)
    t0 = time.time()
    print(f"Python {platform.python_version()} | scikit-learn {sklearn.__version__} | "
          f"{platform.platform()} | seed={C.RANDOM_STATE}")
    data.run()
    eda.run()
    train.run()
    evaluate.run()
    sensitivity.run()
    print(f"Bitti: {time.time() - t0:.0f} sn. Çıktılar: {C.OUT_DIR.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
