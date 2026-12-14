"""MetroPT-3 veri yükleme, parquet önbellekleme, etiketleme ve zaman bazlı bölme."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .config import (
    METROPT_CSV_PATH,
    METROPT_FAILURES_PATH,
    METROPT_MIN_SAMPLES,
    METROPT_PRE_FAILURE_HOURS,
    METROPT_STRIDE_SECONDS,
    METROPT_WINDOW_SECONDS,
    METROPT_WINDOWS_CACHE_PATH,
)
from .features import ALL_SENSOR_COLUMNS, FEATURE_COLUMNS, extract_sliding_windows, window_features

# Pencere etiket kodları
LABEL_NORMAL = 0
LABEL_PRE_FAILURE = 1
LABEL_DURING_FAILURE = 2


@dataclass(frozen=True)
class FailureEvent:
    """YAML dosyasından okunan tek bir arıza aralığını temsil eder."""

    failure_id: int
    start: pd.Timestamp
    end: pd.Timestamp
    failure_type: str
    severity: str


def load_failures(yaml_path: Path = METROPT_FAILURES_PATH) -> list[FailureEvent]:
    """Resmi MetroPT-3 arıza aralıklarını YAML dosyasından kronolojik sırada yükler."""
    with open(yaml_path, "r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    events: list[FailureEvent] = []
    for item in raw["failures"]:
        events.append(
            FailureEvent(
                failure_id=int(item["id"]),
                start=pd.Timestamp(item["start"]),
                end=pd.Timestamp(item["end"]),
                failure_type=str(item.get("failure_type", "Air leak")),
                severity=str(item.get("severity", "Unknown")),
            )
        )
    events.sort(key=lambda e: e.start)
    return events


def load_or_build_metropt_windows(
    csv_path: Path = METROPT_CSV_PATH,
    cache_path: Path = METROPT_WINDOWS_CACHE_PATH,
    window_seconds: int = METROPT_WINDOW_SECONDS,
    stride_seconds: int = METROPT_STRIDE_SECONDS,
    min_samples: int = METROPT_MIN_SAMPLES,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    """MetroPT-3 pencere özniteliklerini parquet önbellekten yükler veya oluşturur."""
    if cache_path.exists() and not force_rebuild:
        df_win = pd.read_parquet(cache_path)
        df_win["timestamp"] = pd.to_datetime(df_win["timestamp"])
        df_win["window_start"] = pd.to_datetime(df_win["window_start"])
        return df_win

    usecols = ["timestamp", *ALL_SENSOR_COLUMNS]
    raw_df = pd.read_csv(csv_path, usecols=usecols)
    raw_df["timestamp"] = pd.to_datetime(raw_df["timestamp"])

    df_win = extract_sliding_windows(
        raw_df,
        window_seconds=window_seconds,
        stride_seconds=stride_seconds,
        min_samples=min_samples,
    )

    # Vektörel çıkarım ile tek-pencere fonksiyonunun (P2) birebir tutarlılığını doğrula
    _verify_single_window_parity(raw_df, df_win, window_seconds=window_seconds, n_checks=5)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df_win.to_parquet(cache_path, index=False)
    return df_win


def _verify_single_window_parity(
    raw_df: pd.DataFrame,
    df_win: pd.DataFrame,
    window_seconds: int,
    n_checks: int = 5,
) -> None:
    """Toplu çıkarım sonuçlarının `window_features` fonksiyonu ile eşitliğini doğrular."""
    indices = np.linspace(0, len(df_win) - 1, num=min(n_checks, len(df_win)), dtype=int)
    ts = raw_df["timestamp"]
    for idx in indices:
        row = df_win.iloc[idx]
        t_end = row["timestamp"]
        t_start = t_end - pd.Timedelta(seconds=window_seconds)
        slice_df = raw_df[(ts >= t_start) & (ts <= t_end)]
        single = window_features(slice_df)
        for col in FEATURE_COLUMNS:
            diff = abs(float(row[col]) - single[col])
            if diff > 1e-4:
                raise AssertionError(
                    f"Pencere öznitelik uyuşmazlığı ({col}, idx={idx}): "
                    f"batch={row[col]}, single={single[col]}"
                )


def label_metropt_windows(
    df_win: pd.DataFrame,
    failures: list[FailureEvent],
    pre_failure_hours: float = METROPT_PRE_FAILURE_HOURS,
) -> pd.DataFrame:
    """Pencereleri normal (0), arıza öncesi (1) ve arıza süresince (2) olarak etiketler.

    Karar zamanı pencerenin bitiş anı (`timestamp`) olarak alınır; böylece
    gelecekten veri sızıntısı önlenir.
    """
    labeled = df_win.copy()
    ts = labeled["timestamp"]

    labels = np.full(len(labeled), LABEL_NORMAL, dtype=np.int8)
    failure_ids = np.zeros(len(labeled), dtype=np.int8)

    pre_delta = pd.Timedelta(hours=pre_failure_hours)

    # Önce arıza öncesi pencereleri işaretle
    for ev in failures:
        pre_mask = (ts >= ev.start - pre_delta) & (ts < ev.start)
        labels[pre_mask] = LABEL_PRE_FAILURE
        failure_ids[pre_mask] = ev.failure_id

    # Ardından arıza süresince olan pencereleri işaretle (öncelikli)
    for ev in failures:
        dur_mask = (ts >= ev.start) & (ts <= ev.end)
        labels[dur_mask] = LABEL_DURING_FAILURE
        failure_ids[dur_mask] = ev.failure_id

    labeled["label"] = labels
    labeled["failure_id"] = failure_ids
    return labeled


def build_lofo_time_blocks(
    df_labeled: pd.DataFrame,
    failures: list[FailureEvent],
) -> np.ndarray:
    """Leave-One-Failure-Out (LOFO) değerlendirmesi için kronolojik blok indeksleri (1..N) üretir.

    Her ardışık iki arıza arasındaki orta nokta blok sınırı olarak seçilir.
    Shuffle yapılmaz; her blok kesintisiz bir zaman aralığıdır ve tam olarak bir
    arıza olayını kapsar.
    """
    ts = df_labeled["timestamp"]
    block_ids = np.full(len(df_labeled), len(failures), dtype=np.int8)

    boundaries: list[pd.Timestamp] = []
    for i in range(len(failures) - 1):
        mid = failures[i].end + (failures[i + 1].start - failures[i].end) / 2
        boundaries.append(mid)

    prev = pd.Timestamp.min
    for idx, bound in enumerate(boundaries, start=1):
        mask = (ts >= prev) & (ts < bound)
        block_ids[mask] = idx
        prev = bound

    return block_ids
