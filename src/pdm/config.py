"""Proje genelindeki yol, sabit ve hiperparametre yapılandırması.

Not: macOS Apple Silicon ortamında PyTorch ve XGBoost'un farklı `libomp.dylib`
sürümlerinin aynı süreçte çakışmaması için `torch` yalnızca gerektiğinde
fonksiyon içinde tembel (lazy) olarak içe aktarılır.
"""

from __future__ import annotations

from pathlib import Path
import random
from typing import Any

import numpy as np

# Proje kök dizini (src/pdm/config.py -> proje kökü 2 üst dizin)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Veri, model ve çıktı dizinleri
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# MetroPT-3 yolları ve varsayılan parametreleri
METROPT_CSV_PATH = RAW_DATA_DIR / "metropt3" / "MetroPT3(AirCompressor).csv"
METROPT_INFO_PATH = RAW_DATA_DIR / "metropt3_info.json"
METROPT_FAILURES_PATH = DATA_DIR / "metropt3_failures.yaml"
METROPT_WINDOWS_CACHE_PATH = PROCESSED_DATA_DIR / "metropt3_windows_10m_1m.parquet"

METROPT_WINDOW_SECONDS = 600     # 10 dakikalık pencere
METROPT_STRIDE_SECONDS = 60      # 1 dakikalık kaydırma
METROPT_MIN_SAMPLES = 30         # 10 sn örneklemede 10 dk ≈ 60 örnek; en az yarısı dolu olmalı
METROPT_PRE_FAILURE_HOURS = 2.0  # Arıza başlangıcından önceki erken uyarı ufku (saat)
METROPT_ALARM_CONSECUTIVE_K = 3  # Ardışık k pencere eşik üstündeyse alarm üret

# C-MAPSS FD001 yolları ve varsayılan parametreleri
CMAPSS_DIR = RAW_DATA_DIR / "cmapss"
CMAPSS_RUL_CAP = 125
CMAPSS_WINDOW_SIZE = 30
CMAPSS_VAL_RATIO = 0.2

# Tekrarlanabilirlik tohumu
RANDOM_SEED = 42


def ensure_directories() -> None:
    """Gerekli çıktı dizinlerini oluşturur."""
    for path in (
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        MODELS_DIR / "metropt",
        MODELS_DIR / "cmapss",
        RESULTS_DIR,
        FIGURES_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def set_global_seed(seed: int = RANDOM_SEED, with_torch: bool = False) -> None:
    """Python, NumPy ve isteğe bağlı olarak PyTorch için deterministik tohum ayarlar."""
    random.seed(seed)
    np.random.seed(seed)
    if with_torch:
        import torch

        torch.manual_seed(seed)
        if torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)


def get_torch_device() -> Any:
    """Apple Silicon MPS varsa MPS, yoksa CPU döndürür."""
    import torch

    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
