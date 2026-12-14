"""P1 çevrimdışı ML eğitim hattı: MetroPT-3 + NASA C-MAPSS FD001.

Kullanım:
    .venv/bin/python scripts/train_all.py
    uv run python scripts/train_all.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

# src/ paket dizinini modül arama yoluna ekle
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pdm.cmapss import run_cmapss_pipeline
from pdm.config import ensure_directories
from pdm.metropt_models import run_metropt_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MetroPT-3 ve C-MAPSS FD001 çevrimdışı ML eğitim hattı"
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="MetroPT-3 pencere parquet önbelleğini sıfırdan yeniden üretir.",
    )
    parser.add_argument(
        "--skip-metropt",
        action="store_true",
        help="MetroPT-3 eğitimini atlar.",
    )
    parser.add_argument(
        "--skip-cmapss",
        action="store_true",
        help="C-MAPSS FD001 eğitimini atlar.",
    )
    return parser.parse_args()


def _print_metropt_summary(res: dict) -> None:
    print("\n--- MetroPT-3 Özet ---")
    print(
        f"Toplam pencere: {res['total_windows']} | "
        f"Normal: {res['label_distribution']['normal']} | "
        f"Arıza öncesi (2sa): {res['label_distribution']['pre_failure']} | "
        f"Arıza süresince: {res['label_distribution']['during_failure']}"
    )
    for name, m in res["models"].items():
        wm = m["window_metrics_pre_failure"]
        fa = m["false_alarms"]
        print(
            f"  [{name:16s}] "
            f"Pre-yakalama: {m['failures_detected_pre_failure']}/{m['failures_total']} "
            f"(Olay içi: {m['failures_detected_total_event']}/{m['failures_total']}) | "
            f"P={wm['precision']:.3f} R={wm['recall']:.3f} F1={wm['f1']:.3f} PR-AUC={wm['pr_auc']:.3f} | "
            f"Yanlış alarm: {fa['total_false_alarm_events']} ({fa['false_alarms_per_day']:.2f}/gün)"
        )
        for pf in m["per_failure"]:
            print(
                f"      F{pf['failure_id']}: pre={pf['detected_pre_failure']} "
                f"(lead={pf['lead_time_minutes']} dk) | "
                f"event={pf['detected_during_or_pre_failure']} "
                f"(start_offset={pf['offset_before_start_minutes']} dk, end_lead={pf['lead_time_before_end_minutes']} dk)"
            )


def _print_cmapss_summary(res: dict) -> None:
    print("\n--- C-MAPSS FD001 Özet ---")
    print(
        f"Tutulan sensörler ({len(res['kept_sensors'])}): {', '.join(res['kept_sensors'])}\n"
        f"Atılan sütunlar ({len(res['dropped_columns'])}): {', '.join(res['dropped_columns'])}"
    )
    for name, m in res["models"].items():
        v = m["val"]
        t = m["test"]
        print(
            f"  [{name:8s}] "
            f"Val RMSE={v['rmse']:.2f}, NASA={v['nasa_score']:.1f} | "
            f"Test RMSE={t['rmse']:.2f}, MAE={t['mae']:.2f}, NASA={t['nasa_score']:.1f}"
        )


def main() -> None:
    args = parse_args()
    ensure_directories()

    t_total = time.perf_counter()
    print(f"Proje kökü : {PROJECT_ROOT}")
    print(f"Python     : {sys.executable}")

    if not args.skip_metropt:
        print("\n[1/2] MetroPT-3 çevrimdışı ML hattı başlıyor...")
        t0 = time.perf_counter()
        metropt_res = run_metropt_pipeline(force_rebuild_windows=args.rebuild_cache)
        print(f"MetroPT-3 tamamlandı ({time.perf_counter() - t0:.1f} sn).")
        _print_metropt_summary(metropt_res)

    if not args.skip_cmapss:
        print("\n[2/2] C-MAPSS FD001 RUL hattı başlıyor...")
        t0 = time.perf_counter()
        cmapss_res = run_cmapss_pipeline()
        print(f"C-MAPSS FD001 tamamlandı ({time.perf_counter() - t0:.1f} sn).")
        _print_cmapss_summary(cmapss_res)

    print(f"\nTüm eğitim hattı tamamlandı. Toplam süre: {time.perf_counter() - t_total:.1f} sn.")


if __name__ == "__main__":
    main()
