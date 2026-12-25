"""Canlı demo sayfasını üretir: gerçek veri + eğitilmiş modeller -> tek dosya demo/index.html.

Çalıştırma (proje kökünden): uv run python demo/build.py

Skorlar tüm test döneminde yeniden hesaplanır. Uyarı süreleri veya yanlış alarm
sayıları results/metrics_metropt.json ile aynı çıkmazsa sayfa yazılmaz.

Not: Canlı servisteki XGBoost tüm arızalarla eğitildiği için (örneklem içi)
bu ekrana alınmadı; yalnızca etiketsiz eğitilen iki model gösterilir.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pdm.config import METROPT_CSV_PATH, METROPT_PRE_FAILURE_HOURS, MODELS_DIR, RESULTS_DIR
from pdm.features import FEATURE_COLUMNS
from pdm.metropt_data import label_metropt_windows, load_failures, load_or_build_metropt_windows
from pdm.metropt_models import (
    apply_consecutive_alarm,
    build_dense_autoencoder,
    evaluate_metropt_predictions,
)

DEMO_DIR = Path(__file__).resolve().parent
MODEL_DIR = MODELS_DIR / "metropt"
SENSORS = ("Motor_current", "Oil_temperature", "Reservoirs")
MIN_AFTER = 45      # Arıza başladıktan sonra en az kaç dakika gösterilsin
AFTER_ALARM = 20    # Geç kalan modelin uyarısından sonra kaç dakika daha gösterilsin
LOAD_AMPS = 1.0     # Bu akımın altında motor duruyor sayılır (veri belgesi: kapalıyken 0 A'e yakın)

AYLAR = ("", "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos")


def score_isolation_forest(X: np.ndarray) -> np.ndarray:
    bundle = joblib.load(MODEL_DIR / "isolation_forest.joblib")
    return -bundle["model"].decision_function(bundle["scaler"].transform(X))


def score_autoencoder(X: np.ndarray) -> np.ndarray:
    import torch

    scaler = joblib.load(MODEL_DIR / "autoencoder_scaler.joblib")
    ckpt = torch.load(MODEL_DIR / "autoencoder.pt", map_location="cpu")
    model = build_dense_autoencoder(ckpt["input_dim"], tuple(ckpt["hidden_dims"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    Z = torch.from_numpy(scaler.transform(X).astype(np.float32))
    with torch.no_grad():
        return torch.mean((model(Z) - Z) ** 2, dim=1).numpy()


def check_against_results(name: str, got: dict, saved: dict) -> None:
    """Yeniden hesaplanan sonuç yayımlanmış metriklerle aynı değilse durur."""
    for a, b in zip(got["per_failure"], saved["per_failure"], strict=True):
        if a["first_event_alarm"] != b["first_event_alarm"]:
            raise SystemExit(
                f"{name}, arıza #{a['failure_id']}: hesaplanan ilk uyarı {a['first_event_alarm']}, "
                f"metrics_metropt.json {b['first_event_alarm']}. Sayfa yazılmadı."
            )
    a, b = got["false_alarms"], saved["false_alarms"]
    if a["total_false_alarm_events"] != b["total_false_alarm_events"]:
        raise SystemExit(f"{name}: yanlış alarm sayısı farklı ({a} / {b}). Sayfa yazılmadı.")


def segments(active: np.ndarray, minutes: np.ndarray) -> list[list[int]]:
    """Uyarının açık olduğu dakika aralıkları: [başlangıç, bitiş]."""
    out: list[list[int]] = []
    for on, m in zip(active, minutes):
        if on and out and m - out[-1][1] <= 1:
            out[-1][1] = int(m) + 1
        elif on:
            out.append([int(m), int(m) + 1])
    return out


def hhmm(ts: pd.Timestamp) -> str:
    return ts.strftime("%H:%M")


def main() -> None:
    failures = load_failures()
    print("Pencereler hazırlanıyor (ilk çalıştırma birkaç dakika sürebilir)...")
    windows = label_metropt_windows(load_or_build_metropt_windows(), failures)
    horizon = pd.Timedelta(hours=METROPT_PRE_FAILURE_HOURS)
    test = windows[windows["timestamp"] >= failures[0].start - horizon].reset_index(drop=True)
    X = test[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)

    metrics = json.loads((RESULTS_DIR / "metrics_metropt.json").read_text(encoding="utf-8"))["models"]
    models = {}
    for key, scorer in (("isolation_forest", score_isolation_forest), ("autoencoder", score_autoencoder)):
        meta = json.loads((MODEL_DIR / f"{key}_meta.json").read_text(encoding="utf-8"))
        scores = scorer(X)
        k = meta["alarm_consecutive_k"]
        result = evaluate_metropt_predictions(test, scores, meta["threshold"], failures, k=k)
        check_against_results(key, result, metrics[key])
        active, _ = apply_consecutive_alarm(scores, test["timestamp"], meta["threshold"], k=k)
        models[key] = {"active": active, "result": result}
        print(f"{key}: metrics_metropt.json ile aynı")

    raw = pd.read_csv(METROPT_CSV_PATH, usecols=["timestamp", *SENSORS], parse_dates=["timestamp"])
    raw = raw.set_index("timestamp")
    # "Normalde" sayıları: arıza ve arıza öncesi 2 saat dışındaki tüm satırların ortalaması
    normal = np.ones(len(raw), dtype=bool)
    for f in failures:
        normal &= ~((raw.index >= f.start - horizon) & (raw.index <= f.end))
    normals = {s: round(float(raw.loc[normal, s].mean()), 1) for s in SENSORS}

    leaks = []
    for i, f in enumerate(failures):
        per = {k: m["result"]["per_failure"][i] for k, m in models.items()}
        t0 = f.start - horizon
        latest = max(-p["offset_before_start_minutes"] for p in per.values())
        t1 = f.start + pd.Timedelta(minutes=max(MIN_AFTER, latest + AFTER_ALARM))
        span = int((t1 - t0).total_seconds() // 60)

        minute = raw.loc[t0:t1, list(SENSORS)].resample("1min").mean()
        minute = minute.reindex(pd.date_range(t0, periods=span + 1, freq="1min"))

        mask = ((test["timestamp"] >= t0) & (test["timestamp"] <= t1)).to_numpy()
        mins = ((test.loc[mask, "timestamp"] - t0).dt.total_seconds() // 60).to_numpy()

        # Motorun arıza anından geriye doğru aralıksız çalıştığı sürenin başlangıcı
        before = minute.loc[: f.start, "Motor_current"]
        idle = before[before < LOAD_AMPS]
        leaks.append(
            {
                "id": f.failure_id,
                "day": f"{f.start.day} {AYLAR[f.start.month]}",
                "start": hhmm(f.start),
                "t0": t0.hour * 60 + t0.minute,
                "span": span,
                "fail": int(horizon.total_seconds() // 60),
                "sensors": {
                    s: [None if pd.isna(v) else round(float(v), 2) for v in minute[s]] for s in SENSORS
                },
                "models": [
                    {
                        "offset": int(per[k]["offset_before_start_minutes"]),
                        "at": hhmm(pd.Timestamp(per[k]["first_event_alarm"])),
                        "on": segments(models[k]["active"][mask], mins),
                    }
                    for k in ("isolation_forest", "autoencoder")
                ],
                "lastIdle": hhmm(idle.index[-1]) if len(idle) else None,
            }
        )

    data = {
        "leaks": leaks,
        "normals": normals,
        "falsePerDay": metrics["isolation_forest"]["false_alarms"]["false_alarms_per_day"],
        "k": metrics["isolation_forest"]["alarm_consecutive_k"],
    }
    for l in leaks:
        print(l["id"], l["day"], l["start"], [(m["at"], m["offset"], m["on"]) for m in l["models"]], "son duruş", l["lastIdle"])
    print("Normalde:", normals)

    page = (DEMO_DIR / "template.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    out = DEMO_DIR / "index.html"
    out.write_text(page.replace("/*DATA*/null", payload), encoding="utf-8")
    print(f"Yazıldı: {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
