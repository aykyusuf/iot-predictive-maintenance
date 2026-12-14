#!/usr/bin/env python3
"""MetroPT-3 (UCI ID 791) ve NASA C-MAPSS veri setlerini indirir ve doğrular.

Kullanım:
    .venv/bin/python scripts/download_data.py
"""

from __future__ import annotations

import json
import shutil
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

# Proje kök dizini ve ham veri dizinleri
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
METROPT3_DIR = RAW_DIR / "metropt3"
CMAPSS_DIR = RAW_DIR / "cmapss"

# MetroPT-3 (UCI ML Repository Dataset ID: 791) resmi zip adresi
METROPT3_URL = "https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip"

# NASA C-MAPSS resmi NASA Open Data Portal adresi ve yedek GitHub mirror'ı
CMAPSS_PRIMARY_URLS = [
    "https://data.nasa.gov/docs/legacy/CMAPSSData.zip",
]
CMAPSS_GITHUB_MIRROR_BASE = (
    "https://raw.githubusercontent.com/mapr-demos/predictive-maintenance/"
    "master/notebooks/jupyter/Dataset/CMAPSSData"
)
CMAPSS_EXPECTED_FILES = [
    "train_FD001.txt",
    "test_FD001.txt",
    "RUL_FD001.txt",
    "train_FD002.txt",
    "test_FD002.txt",
    "RUL_FD002.txt",
    "train_FD003.txt",
    "test_FD003.txt",
    "RUL_FD003.txt",
    "train_FD004.txt",
    "test_FD004.txt",
    "RUL_FD004.txt",
    "readme.txt",
]


def download_file(
    url: str,
    dest: Path,
    desc: str | None = None,
    timeout: int = 120,
    retries: int = 4,
) -> None:
    """Verilen URL'deki dosyayı yeniden deneme destekli ve ilerleme çubuğuyla atomik olarak indirir."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")

    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout, allow_redirects=True) as resp:
                resp.raise_for_status()
                total_bytes = int(resp.headers.get("content-length", 0))
                with (
                    tmp_path.open("wb") as fh,
                    tqdm(
                        total=total_bytes or None,
                        unit="B",
                        unit_scale=True,
                        unit_divisor=1024,
                        desc=desc or dest.name,
                    ) as pbar,
                ):
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            fh.write(chunk)
                            pbar.update(len(chunk))
            tmp_path.replace(dest)
            return
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            tmp_path.unlink(missing_ok=True)
            if attempt < retries:
                wait_sec = 2 * attempt
                print(f"  İndirme hatası (deneme {attempt}/{retries}): {exc} -> {wait_sec} sn sonra tekrar deneniyor...")
                time.sleep(wait_sec)

    raise RuntimeError(f"Dosya {retries} denemede indirilemedi ({url}): {last_exc}") from last_exc


def extract_zip(zip_path: Path, target_dir: Path, flatten: bool = False) -> list[Path]:
    """Zip arşivini hedef dizine açar; flatten=True ise dosyaları doğrudan target_dir altına koyar."""
    target_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir() or member.filename.startswith("__MACOSX/"):
                continue
            member_path = Path(member.filename)
            if flatten:
                out_path = target_dir / member_path.name
            else:
                out_path = target_dir / member_path
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, out_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(out_path)

    return extracted


def prepare_metropt3() -> dict:
    """MetroPT-3 veri setini indirir, açar, zaman damgası örnekleme periyodunu hesaplar."""
    print("\n=== [1/2] MetroPT-3 (UCI ID 791) ===")
    zip_path = RAW_DIR / "metropt3.zip"

    # CSV zaten çıkarılmışsa tekrar indirmeye gerek yok
    existing_csvs = sorted(METROPT3_DIR.glob("**/*.csv"))
    if not existing_csvs:
        if not zip_path.exists() or not zipfile.is_zipfile(zip_path):
            print(f"İndiriliyor: {METROPT3_URL}")
            download_file(METROPT3_URL, zip_path, desc="MetroPT-3 zip")
        else:
            print(f"Mevcut zip kullanılıyor: {zip_path}")

        print(f"Arşiv açılıyor: {METROPT3_DIR}")
        extract_zip(zip_path, METROPT3_DIR, flatten=False)
        existing_csvs = sorted(METROPT3_DIR.glob("**/*.csv"))

    if not existing_csvs:
        raise FileNotFoundError(f"MetroPT-3 arşivi içinde CSV bulunamadı: {METROPT3_DIR}")

    csv_path = existing_csvs[0]
    print(f"CSV dosyası analiz ediliyor: {csv_path}")

    # Sütun başlıklarını ve tüm satırları oku (zaman damgası analizini eksiksiz yapmak için)
    df_header = pd.read_csv(csv_path, nrows=0)
    columns = list(df_header.columns)

    # Timestamp sütun adını tespit et
    ts_col = next((c for c in columns if "timestamp" in c.lower() or "time" in c.lower()), None)
    if ts_col is None:
        raise ValueError(f"Zaman damgası sütunu bulunamadı. Sütunlar: {columns}")

    # Yalnızca timestamp sütununu okuyarak hızlı ve düşük bellekli analiz yap
    ts_series = pd.read_csv(csv_path, usecols=[ts_col])[ts_col]
    row_count = int(len(ts_series))
    timestamps = pd.to_datetime(ts_series, errors="coerce")
    invalid_ts = int(timestamps.isna().sum())

    # Ardışık zaman damgası farklarının medyanını saniye cinsinden hesapla
    diffs_sec = timestamps.diff().dropna().dt.total_seconds()
    median_period_sec = float(diffs_sec.median())
    mean_period_sec = float(diffs_sec.mean())
    min_period_sec = float(diffs_sec.min())
    max_period_sec = float(diffs_sec.max())
    top_intervals = {
        str(k): int(v) for k, v in diffs_sec.value_counts().head(5).items()
    }

    info = {
        "dataset": "MetroPT-3 Dataset",
        "uci_id": 791,
        "source_url": METROPT3_URL,
        "csv_file": str(csv_path.relative_to(PROJECT_ROOT)),
        "row_count": row_count,
        "column_count": len(columns),
        "columns": columns,
        "timestamp_column": ts_col,
        "invalid_timestamps": invalid_ts,
        "timestamp_start": str(timestamps.min()),
        "timestamp_end": str(timestamps.max()),
        "median_sampling_period_seconds": median_period_sec,
        "estimated_sampling_frequency_hz": (
            round(1.0 / median_period_sec, 6) if median_period_sec > 0 else None
        ),
        "mean_sampling_period_seconds": round(mean_period_sec, 4),
        "min_sampling_period_seconds": min_period_sec,
        "max_sampling_period_seconds": max_period_sec,
        "top_5_interval_counts_seconds": top_intervals,
    }

    info_path = RAW_DIR / "metropt3_info.json"
    info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Satır sayısı              : {row_count:,}")
    print(f"Sütunlar ({len(columns)})            : {columns}")
    print(f"Zaman aralığı             : {info['timestamp_start']} -> {info['timestamp_end']}")
    print(f"Medyan örnekleme periyodu : {median_period_sec} saniye ({info['estimated_sampling_frequency_hz']} Hz)")
    print(f"En sık 5 zaman farkı (sn) : {top_intervals}")
    print(f"Özet kaydedildi           : {info_path}")
    return info


def prepare_cmapss() -> dict:
    """NASA C-MAPSS veri setini indirir ve data/raw/cmapss/ altına açar."""
    print("\n=== [2/2] NASA C-MAPSS (Turbofan Engine Degradation Simulation) ===")
    CMAPSS_DIR.mkdir(parents=True, exist_ok=True)
    required = ["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"]

    used_source: str | None = None

    # Gerekli FD001 dosyaları zaten mevcutsa tekrar indirme
    if all((CMAPSS_DIR / fname).exists() for fname in required):
        print(f"C-MAPSS dosyaları zaten mevcut: {CMAPSS_DIR}")
        meta_path = CMAPSS_DIR / "download_source.json"
        if meta_path.exists():
            used_source = json.loads(meta_path.read_text(encoding="utf-8")).get("source_url")
    else:
        zip_path = RAW_DIR / "CMAPSSData.zip"
        downloaded_zip = False

        # Önce resmi NASA PCoE / Open Data Portal bağlantısını dene
        for url in CMAPSS_PRIMARY_URLS:
            try:
                print(f"Resmi kaynak deneniyor: {url}")
                download_file(url, zip_path, desc="CMAPSSData.zip")
                if zipfile.is_zipfile(zip_path):
                    extract_zip(zip_path, CMAPSS_DIR, flatten=True)
                    used_source = url
                    downloaded_zip = True
                    print(f"Resmi kaynak başarıyla indirildi ve açıldı: {url}")
                    break
                print(f"Uyarı: İndirilen dosya geçerli bir zip değil ({url}), alternatif deneniyor...")
                zip_path.unlink(missing_ok=True)
            except Exception as exc:  # noqa: BLE001
                print(f"Resmi kaynak başarısız oldu ({url}): {exc}")
                zip_path.unlink(missing_ok=True)

        # Resmi kaynak başarısız olursa GitHub mirror'ından dosyaları tek tek indir
        if not downloaded_zip:
            print(f"Alternatif mirror kullanılıyor: {CMAPSS_GITHUB_MIRROR_BASE}")
            for fname in CMAPSS_EXPECTED_FILES:
                file_url = f"{CMAPSS_GITHUB_MIRROR_BASE}/{fname}"
                try:
                    download_file(file_url, CMAPSS_DIR / fname, desc=fname)
                except Exception as exc:  # noqa: BLE001
                    if fname in required:
                        raise RuntimeError(
                            f"Zorunlu C-MAPSS dosyası indirilemedi ({file_url}): {exc}"
                        ) from exc
                    print(f"İsteğe bağlı dosya atlandı ({fname}): {exc}")
            used_source = CMAPSS_GITHUB_MIRROR_BASE

    # Zorunlu FD001 dosyalarını doğrula
    missing = [f for f in required if not (CMAPSS_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(f"Eksik C-MAPSS dosyaları: {missing}")

    file_stats = {}
    for path in sorted(CMAPSS_DIR.glob("*.txt")):
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            line_count = sum(1 for _ in fh)
        file_stats[path.name] = {
            "bytes": path.stat().st_size,
            "lines": line_count,
        }

    meta = {
        "dataset": "NASA C-MAPSS Turbofan Engine Degradation Simulation",
        "source_url": used_source or "existing_local_files",
        "directory": str(CMAPSS_DIR.relative_to(PROJECT_ROOT)),
        "files": file_stats,
    }
    (CMAPSS_DIR / "download_source.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Kullanılan kaynak: {meta['source_url']}")
    for fname in required:
        stats = file_stats[fname]
        print(f"  - {fname}: {stats['lines']:,} satır ({stats['bytes']:,} bayt)")

    return meta


def main() -> None:
    """Tüm ham veri setlerini indirir ve doğrulama çıktılarını yazar."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    prepare_metropt3()
    prepare_cmapss()
    print("\nTüm veri setleri başarıyla indirildi ve doğrulandı.")


if __name__ == "__main__":
    main()
