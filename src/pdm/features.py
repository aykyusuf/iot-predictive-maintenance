"""MetroPT-3 pencereleme ve öznitelik çıkarım modülü.

Bu modül hem çevrimdışı (P1) eğitimde hem de canlı edge gateway (P2)
akışında birebir aynı öznitelik setini üretmek üzere tasarlanmıştır.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# MetroPT-3 ham veri setindeki analog (sürekli) sensör sütunları
ANALOG_COLUMNS: tuple[str, ...] = (
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current",
)

# MetroPT-3 ham veri setindeki dijital (ikili 0/1) sensör sütunları
# Not: Ham CSV'de sütun adı 'DV_eletric' olarak yazılmıştır.
DIGITAL_COLUMNS: tuple[str, ...] = (
    "COMP",
    "DV_eletric",
    "Towers",
    "MPG",
    "LPS",
    "Pressure_switch",
    "Oil_level",
    "Caudal_impulses",
)

ALL_SENSOR_COLUMNS: tuple[str, ...] = ANALOG_COLUMNS + DIGITAL_COLUMNS

# Deterministik öznitelik sırası (P2 canlı çıkarım servisi ile birebir uyumlu)
FEATURE_COLUMNS: tuple[str, ...] = tuple(
    [
        f"{col}_{stat}"
        for col in ANALOG_COLUMNS
        for stat in ("mean", "std", "min", "max", "diff")
    ]
    + [f"{col}_active_ratio" for col in DIGITAL_COLUMNS]
)


def window_features(df_window: pd.DataFrame) -> dict[str, float]:
    """Tek bir zaman penceresi DataFrame'inden öznitelik sözlüğü üretir.

    P2 canlı edge gateway servisinde gelen tampon pencere için doğrudan
    bu fonksiyon çağrılacaktır.

    Parametreler
    ------------
    df_window : pd.DataFrame
        En az bir satır içeren ve tüm MetroPT-3 sensör sütunlarını barındıran
        zaman penceresi. `timestamp` sütunu varsa kronolojik sıralama güvenceye
        alınır.

    Dönüş
    -----
    dict[str, float]
        `FEATURE_COLUMNS` anahtarlarına karşılık gelen sayısal öznitelikler.
    """
    if df_window is None or len(df_window) == 0:
        raise ValueError("df_window boş olamaz; en az 1 gözlem gereklidir.")

    missing = [c for c in ALL_SENSOR_COLUMNS if c not in df_window.columns]
    if missing:
        raise ValueError(f"Eksik sensör sütunları: {missing}")

    # Zaman sütunu mevcutsa ve sıralı değilse kronolojik sıraya sok
    work_df = df_window
    if "timestamp" in work_df.columns:
        ts = pd.to_datetime(work_df["timestamp"])
        if not ts.is_monotonic_increasing:
            work_df = work_df.assign(_ts=ts).sort_values("_ts").drop(columns=["_ts"])

    feats: dict[str, float] = {}

    # Analog sinyaller: ortalama, std (ddof=0), min, max, son-ilk farkı
    for col in ANALOG_COLUMNS:
        vals = work_df[col].to_numpy(dtype=np.float64, copy=False)
        feats[f"{col}_mean"] = float(np.mean(vals))
        feats[f"{col}_std"] = float(np.std(vals, ddof=0))
        feats[f"{col}_min"] = float(np.min(vals))
        feats[f"{col}_max"] = float(np.max(vals))
        feats[f"{col}_diff"] = float(vals[-1] - vals[0])

    # Dijital sinyaller: aktif (1) olma oranı
    for col in DIGITAL_COLUMNS:
        vals = work_df[col].to_numpy(dtype=np.float64, copy=False)
        feats[f"{col}_active_ratio"] = float(np.mean(vals > 0.5))

    return feats


def extract_sliding_windows(
    df: pd.DataFrame,
    window_seconds: int = 600,
    stride_seconds: int = 60,
    min_samples: int = 30,
    batch_size: int = 10_000,
) -> pd.DataFrame:
    """Ham zaman serisi üzerinden nedensel (causal) kayan pencere öznitelikleri üretir.

    Her pencerenin karar zaman damgası (`timestamp`) pencere bitiş anıdır;
    pencere `[t_end - window_seconds, t_end]` aralığındaki örnekleri içerir.
    Sonuçlar tek tek `window_features(df_window)` çağrısı ile sayısal olarak
    özdeştir.

    Parametreler
    ------------
    df : pd.DataFrame
        `timestamp` ve tüm sensör sütunlarını içeren ham MetroPT-3 verisi.
    window_seconds : int
        Pencere genişliği (saniye). Varsayılan 600 (10 dakika).
    stride_seconds : int
        Pencere kaydırma adımı (saniye). Varsayılan 60 (1 dakika).
    min_samples : int
        Bir pencerenin geçerli sayılması için gereken minimum satır sayısı.
    batch_size : int
        Bellek dostu vektörel hesaplama için yığın boyutu.

    Dönüş
    -----
    pd.DataFrame
        `timestamp`, `window_start`, `n_samples` ve `FEATURE_COLUMNS` sütunlarını
        içeren pencere tablosu.
    """
    missing = [c for c in ("timestamp", *ALL_SENSOR_COLUMNS) if c not in df.columns]
    if missing:
        raise ValueError(f"Eksik sütunlar: {missing}")

    ts_series = pd.to_datetime(df["timestamp"])
    if not ts_series.is_monotonic_increasing:
        order = np.argsort(ts_series.to_numpy())
        df = df.iloc[order].reset_index(drop=True)
        ts_series = pd.to_datetime(df["timestamp"])

    # Saniye cinsinden tamsayı zaman ekseni (int64)
    ts_ns = ts_series.astype("datetime64[s]").astype(np.int64).to_numpy()
    t_first = int(ts_ns[0])
    t_last = int(ts_ns[-1])

    # Düzenli stride ızgarasında aday pencere bitiş zamanları
    grid_start = t_first + int(window_seconds)
    grid_end = np.arange(grid_start, t_last + 1, int(stride_seconds), dtype=np.int64)

    # Her pencere için [left, right) indeks sınırlarını ikili arama ile bul
    left = np.searchsorted(ts_ns, grid_end - int(window_seconds), side="left")
    right = np.searchsorted(ts_ns, grid_end, side="right")
    counts = right - left

    valid = counts >= int(min_samples)
    grid_end = grid_end[valid]
    left = left[valid]
    right = right[valid]
    counts = counts[valid]
    n_win = len(grid_end)

    if n_win == 0:
        raise ValueError("Hiç geçerli pencere üretilemedi; parametreleri kontrol edin.")

    analog_arr = df[list(ANALOG_COLUMNS)].to_numpy(dtype=np.float64, copy=False)
    digital_arr = (df[list(DIGITAL_COLUMNS)].to_numpy(dtype=np.float64, copy=False) > 0.5).astype(np.float64)

    n_analog = len(ANALOG_COLUMNS)
    n_digital = len(DIGITAL_COLUMNS)

    # Çıktı matrisini önceden ayır
    feat_matrix = np.empty((n_win, len(FEATURE_COLUMNS)), dtype=np.float32)

    # Yığınlar halinde vektörel hesaplama (yüksek hız, düşük bellek)
    for start_i in range(0, n_win, batch_size):
        end_i = min(start_i + batch_size, n_win)
        b_left = left[start_i:end_i]
        b_right = right[start_i:end_i]
        b_counts = counts[start_i:end_i]
        max_len = int(np.max(b_counts))

        # (B, max_len) indeks matrisi; dolgu konumları pencere içindeki son elemana sabitlenir
        offsets = np.arange(max_len, dtype=np.int64)[None, :]
        raw_idx = b_left[:, None] + offsets
        mask = raw_idx < b_right[:, None]
        safe_idx = np.minimum(raw_idx, b_right[:, None] - 1)

        # Analog öznitelikler: mean, std, min, max, diff
        # mask -> (B, max_len, 1), count -> (B, 1)
        mask_f = mask[:, :, None].astype(np.float64)
        denom = b_counts[:, None].astype(np.float64)

        a_vals = analog_arr[safe_idx]  # (B, max_len, n_analog)
        a_sum = np.sum(a_vals * mask_f, axis=1)
        a_mean = a_sum / denom

        # Varyans hesaplamasında numerik kararlılık için merkezlenmiş kare farkı
        a_centered = (a_vals - a_mean[:, None, :]) * mask_f
        a_var = np.sum(a_centered * a_centered, axis=1) / denom
        a_std = np.sqrt(np.maximum(a_var, 0.0))

        # safe_idx sadece pencere içi elemanları içerdiği için min/max birebir doğrudur
        a_min = np.min(a_vals, axis=1)
        a_max = np.max(a_vals, axis=1)
        a_diff = analog_arr[b_right - 1] - analog_arr[b_left]

        for j in range(n_analog):
            base = j * 5
            feat_matrix[start_i:end_i, base + 0] = a_mean[:, j]
            feat_matrix[start_i:end_i, base + 1] = a_std[:, j]
            feat_matrix[start_i:end_i, base + 2] = a_min[:, j]
            feat_matrix[start_i:end_i, base + 3] = a_max[:, j]
            feat_matrix[start_i:end_i, base + 4] = a_diff[:, j]

        # Dijital öznitelikler: aktif oran
        d_vals = digital_arr[safe_idx]  # (B, max_len, n_digital)
        d_ratio = np.sum(d_vals * mask_f, axis=1) / denom
        feat_matrix[start_i:end_i, n_analog * 5 : n_analog * 5 + n_digital] = d_ratio

    out = pd.DataFrame(feat_matrix, columns=list(FEATURE_COLUMNS))
    out.insert(0, "n_samples", counts.astype(np.int32))
    out.insert(0, "window_start", pd.to_datetime(grid_end - int(window_seconds), unit="s"))
    out.insert(0, "timestamp", pd.to_datetime(grid_end, unit="s"))
    return out
