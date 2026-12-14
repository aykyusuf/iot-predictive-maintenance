"""Deney E3-B — Kaynak Kısıtlı Cihaz (32 Mesaj Tampon) + Hızlandırılmış Oynatma (MetroPT-3 Arıza #3).

ÖNEMLİ METODOLOJİ NOTU:
Bu senaryo, MQTT QoS düzeylerinin TCP üzerindeki doğal bir özelliğini DEĞİL,
kaynak kısıtlı bir uç cihazın tampon politikasının etkisini ölçer:
- 5 gün + 6 saatlik dilim (41.180 satır) ~1400× hızlandırılarak (~29,5 sn'de) oynatılır.
- QoS 0 yayıncısına yapay bir 32 mesajlık gönderim tamponu (`qos0_max_buf=32`) ve
  tampon dolduğunda düşürme (tail-drop) politikası uygulanır.
- QoS 1 yayıncısı PUBACK tabanlı geri basınçla bekler; gerçek zamanlı (10 sn/satır)
  akışta ise TCP paket kaybını yeniden ileterek her iki QoS'ta da veri kaybını önler.
- Gerçek bağlantı kopması (tünel/hücresel kesinti) altında MQTT QoS 0 vs QoS 1
  davranışı için ana deney `experiments/e3_loss_prediction.py` kullanılmalıdır.

Çıktılar:
- `results/network/e3b_buffer_constrained_summary.csv`
- `results/network/e3b_masks/mask_qos{q}_loss{l}.npy`
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import threading
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd

from net_common import (
    DEFAULT_BROKER_HOST,
    DEFAULT_BROKER_PORT,
    DEFAULT_IFACE,
    METROPT_CSV,
    PROJECT_ROOT,
    RESULTS_NET_DIR,
    apply_netem,
    clear_netem,
    connect_and_wait,
    create_mqtt_client,
    ensure_output_dirs,
    read_net_dev,
    subscribe_and_wait,
)
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from pdm.config import (
    METROPT_ALARM_CONSECUTIVE_K,
    METROPT_MIN_SAMPLES,
    METROPT_PRE_FAILURE_HOURS,
    METROPT_STRIDE_SECONDS,
    METROPT_WINDOW_SECONDS,
)
from pdm.features import ALL_SENSOR_COLUMNS, FEATURE_COLUMNS, extract_sliding_windows
from pdm.metropt_data import (
    FailureEvent,
    LABEL_NORMAL,
    label_metropt_windows,
    load_failures,
)
from pdm.services.inference_service import _build_dense_autoencoder


def apply_consecutive_alarm(
    scores: np.ndarray,
    timestamps: pd.Series | pd.DatetimeIndex,
    threshold: float,
    k: int = METROPT_ALARM_CONSECUTIVE_K,
    max_gap_seconds: int = METROPT_STRIDE_SECONDS * 2,
) -> tuple[np.ndarray, np.ndarray]:
    """P1 `metropt_models.apply_consecutive_alarm` ile birebir aynı ardışık-k alarm mantığı."""
    n = len(scores)
    alarm_active = np.zeros(n, dtype=bool)
    alarm_trigger = np.zeros(n, dtype=bool)
    if n == 0:
        return alarm_active, alarm_trigger

    ts_sec = pd.to_datetime(timestamps).astype("datetime64[s]").astype(np.int64).to_numpy()
    above = np.asarray(scores, dtype=np.float64) >= float(threshold)

    streak = 0
    in_alarm = False
    for i in range(n):
        if i > 0 and (ts_sec[i] - ts_sec[i - 1]) > max_gap_seconds:
            streak = 0
            in_alarm = False
        if above[i]:
            streak += 1
        else:
            streak = 0
            in_alarm = False
        if streak >= k:
            alarm_active[i] = True
            if not in_alarm:
                alarm_trigger[i] = True
                in_alarm = True

    return alarm_active, alarm_trigger


def evaluate_metropt_predictions(
    df_eval: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
    failures: list[FailureEvent],
    pre_failure_hours: float = METROPT_PRE_FAILURE_HOURS,
    k: int = METROPT_ALARM_CONSECUTIVE_K,
    stride_seconds: int = METROPT_STRIDE_SECONDS,
) -> dict[str, Any]:
    """P1 `metropt_models.evaluate_metropt_predictions` ile birebir aynı olay/pencere değerlendirmesi."""
    ts = pd.to_datetime(df_eval["timestamp"]).reset_index(drop=True)
    labels = df_eval["label"].to_numpy(dtype=np.int8)
    scores_arr = np.asarray(scores, dtype=np.float64)

    alarm_active, alarm_trigger = apply_consecutive_alarm(
        scores_arr, ts, threshold=threshold, k=k, max_gap_seconds=stride_seconds * 2
    )

    y_true_all = (labels != LABEL_NORMAL).astype(np.int32)
    all_pr_auc = float(average_precision_score(y_true_all, scores_arr)) if y_true_all.sum() > 0 else 0.0
    window_metrics_all_fault = {
        "precision": float(precision_score(y_true_all, alarm_active.astype(np.int32), zero_division=0)),
        "recall": float(recall_score(y_true_all, alarm_active.astype(np.int32), zero_division=0)),
        "f1": float(f1_score(y_true_all, alarm_active.astype(np.int32), zero_division=0)),
        "pr_auc": all_pr_auc,
    }

    normal_mask = labels == LABEL_NORMAL
    n_normal_windows = int(normal_mask.sum())
    observed_normal_days = float(n_normal_windows * stride_seconds / 86400.0)
    false_alarm_events = int((alarm_trigger & normal_mask).sum())
    false_alarm_windows = int((alarm_active & normal_mask).sum())
    false_alarms_per_day = (
        float(false_alarm_events / observed_normal_days) if observed_normal_days > 0 else 0.0
    )

    t_min = ts.iloc[0]
    t_max = ts.iloc[-1]
    pre_delta = pd.Timedelta(hours=pre_failure_hours)

    per_failure: list[dict[str, Any]] = []
    for ev in failures:
        if ev.end < t_min or (ev.start - pre_delta) > t_max:
            continue
        pre_mask_ev = (ts >= ev.start - pre_delta) & (ts < ev.start) & alarm_active
        pre_alarm_times = ts[pre_mask_ev]
        if len(pre_alarm_times) > 0:
            first_pre = pre_alarm_times.iloc[0]
            lead_min = float((ev.start - first_pre).total_seconds() / 60.0)
            detected_pre = True
        else:
            lead_min = None
            detected_pre = False

        event_mask_ev = (ts >= ev.start - pre_delta) & (ts <= ev.end) & alarm_active
        event_alarm_times = ts[event_mask_ev]
        if len(event_alarm_times) > 0:
            first_event = event_alarm_times.iloc[0]
            offset_vs_start_min = float((ev.start - first_event).total_seconds() / 60.0)
            detected_event = True
        else:
            offset_vs_start_min = None
            detected_event = False

        per_failure.append(
            {
                "failure_id": ev.failure_id,
                "detected_pre_failure": detected_pre,
                "lead_time_minutes": round(lead_min, 2) if lead_min is not None else None,
                "detected_during_or_pre_failure": detected_event,
                "offset_before_start_minutes": (
                    round(offset_vs_start_min, 2) if offset_vs_start_min is not None else None
                ),
            }
        )

    return {
        "observed_normal_days": round(observed_normal_days, 2),
        "per_failure": per_failure,
        "false_alarms": {
            "total_false_alarm_events": false_alarm_events,
            "false_alarms_per_day": round(false_alarms_per_day, 3),
            "total_false_alarm_windows": false_alarm_windows,
        },
        "window_metrics_all_fault": {
            k_: round(v_, 4) for k_, v_ in window_metrics_all_fault.items()
        },
    }


# Arıza #3: 2020-06-05 10:00:00 -> 2020-06-07 14:30:00
SLICE_START = "2020-05-31 10:00:00"
SLICE_END = "2020-06-05 16:00:00"


def load_metropt_failure3_slice(
    csv_path: Path = METROPT_CSV,
    start_str: str = SLICE_START,
    end_str: str = SLICE_END,
) -> pd.DataFrame:
    """MetroPT-3 CSV dosyasından Arıza #3 dilimini yükler."""
    usecols = ["timestamp", *ALL_SENSOR_COLUMNS]
    df = pd.read_csv(csv_path, usecols=usecols)
    mask = (df["timestamp"] >= start_str) & (df["timestamp"] <= end_str)
    sub = df.loc[mask].copy().reset_index(drop=True)
    sub["timestamp"] = pd.to_datetime(sub["timestamp"])
    return sub


def build_raw_payload_bytes(df_slice: pd.DataFrame) -> list[bytes]:
    """Dilimdeki her satır için gerçek sensör JSON boyutunda (~330 B) yükler üretir."""
    payloads: list[bytes] = []
    ts_strs = df_slice["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S").tolist()
    cols = list(ALL_SENSOR_COLUMNS)
    col_vals = [df_slice[c].to_numpy(dtype=np.float64) for c in cols]
    n = len(df_slice)
    for i in range(n):
        row_obj: dict[str, Any] = {"seq": i, "ts": ts_strs[i], "sent_at": 1700000000000000000 + i}
        for c, arr in zip(cols, col_vals):
            row_obj[c] = round(float(arr[i]), 5)
        payloads.append(json.dumps(row_obj, separators=(",", ":")).encode("utf-8"))
    return payloads


def transmit_and_capture_mask(
    *,
    broker: str,
    port: int,
    iface: str,
    payloads: list[bytes],
    qos: int,
    loss_pct: float,
    delay_ms: float,
    rate_hz: float,
    qos0_max_buf: int = 32,
    qos1_max_inflight: int = 120,
    max_qos1_seconds: float = 360.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """E3-B: Kaynak kısıtlı cihaz (32 mesaj tail-drop tampon) + hızlandırılmış oynatma.

    QoS 1 döngüsünde semafor zaman aşımı veya üst süre sınırı nedeniyle atlanan
    tüm satırlar açıkça `skipped_rows` sayacında tutulur ve raporlanır.
    """
    clear_netem(iface)
    n_rows = len(payloads)
    topic = f"bench/e3b/q{qos}/l{int(loss_pct)}"
    cid = f"e3b-q{qos}-l{int(loss_pct)}-{int(time.time() * 1000) % 100000}"

    received_mask = np.zeros(n_rows, dtype=bool)
    recv_count = 0
    recv_lock = threading.Lock()
    all_done = threading.Event()
    inflight_sem = threading.Semaphore(qos1_max_inflight)

    sub = create_mqtt_client(
        f"{cid}-sub",
        clean_session=(qos == 0),
        max_inflight=500,
        max_queued=60000,
    )
    pub = create_mqtt_client(
        f"{cid}-pub",
        clean_session=(qos == 0),
        max_inflight=max(qos1_max_inflight, 200),
        max_queued=60000,
    )

    def _on_message(_client: Any, _userdata: Any, msg: Any) -> None:
        nonlocal recv_count
        p = msg.payload
        i2 = p.index(b",", 7)
        seq = int(p[7:i2])
        if 0 <= seq < n_rows:
            with recv_lock:
                if not received_mask[seq]:
                    received_mask[seq] = True
                    recv_count += 1
                    if recv_count >= n_rows:
                        all_done.set()

    def _on_publish(_client: Any, _userdata: Any, _mid: int, _rc: Any, _props: Any) -> None:
        inflight_sem.release()

    sub.on_message = _on_message
    if qos == 1:
        pub.on_publish = _on_publish

    buf_drops = 0
    api_drops = 0
    skipped_rows = 0
    net_before = read_net_dev(iface)

    try:
        connect_and_wait(sub, broker, port, keepalive=30, tcp_nodelay=True)
        subscribe_and_wait(sub, topic, qos=qos)
        connect_and_wait(pub, broker, port, keepalive=30, tcp_nodelay=True)

        if qos == 1:
            inflight_sem.acquire(timeout=2.0)
        pub.publish(f"{topic}/warmup", b"ok", qos=qos).wait_for_publish(timeout=3.0)
        time.sleep(0.1)

        apply_netem(delay_ms=delay_ms, jitter_ms=0.0, loss_pct=loss_pct, iface=iface)
        time.sleep(0.05)

        net_before = read_net_dev(iface)
        t0 = time.perf_counter()
        interval_s = 1.0 / rate_hz

        if qos == 0:
            for i in range(n_rows):
                target = t0 + i * interval_s
                dt = target - time.perf_counter()
                if dt > 0.0005:
                    time.sleep(dt)

                # Yapay cihaz tampon politikası: 32 mesaj tail-drop
                if len(pub._out_packet) >= qos0_max_buf:
                    buf_drops += 1
                    continue
                info = pub.publish(topic, payload=payloads[i], qos=0)
                if info.rc != 0:
                    api_drops += 1

            all_done.wait(timeout=2.0)
        else:
            deadline = t0 + max_qos1_seconds
            for i in range(n_rows):
                if time.perf_counter() >= deadline:
                    skipped_rows += n_rows - i
                    break
                target = t0 + i * interval_s
                dt = target - time.perf_counter()
                if dt > 0.0005:
                    time.sleep(dt)

                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    skipped_rows += n_rows - i
                    break
                if not inflight_sem.acquire(timeout=min(remaining, 15.0)):
                    if time.perf_counter() >= deadline:
                        skipped_rows += n_rows - i
                        break
                    # Semafor zaman aşımı nedeniyle bu satır atlandı — açıkça sayılır
                    skipped_rows += 1
                    continue

                info = pub.publish(topic, payload=payloads[i], qos=1)
                if info.rc != 0:
                    inflight_sem.release()
                    api_drops += 1

            rem = max(5.0, deadline - time.perf_counter())
            all_done.wait(timeout=min(rem, 30.0))

        elapsed_s = time.perf_counter() - t0
        time.sleep(0.1)
        net_after = read_net_dev(iface)
    finally:
        clear_netem(iface)
        pub.loop_stop()
        pub.disconnect()
        sub.loop_stop()
        sub.disconnect()

    net_delta = net_after.delta(net_before)

    lost = ~received_mask
    burst_lengths: list[int] = []
    cur = 0
    for is_lost in lost:
        if is_lost:
            cur += 1
        elif cur > 0:
            burst_lengths.append(cur)
            cur = 0
    if cur > 0:
        burst_lengths.append(cur)

    net_meta = {
        "rows_sent": n_rows,
        "rows_received": int(received_mask.sum()),
        "rows_lost": int(lost.sum()),
        "row_delivery_ratio": round(float(received_mask.mean()), 6),
        "buf_drops": buf_drops,
        "api_drops": api_drops,
        "skipped_rows": skipped_rows,
        "n_loss_bursts": len(burst_lengths),
        "max_loss_burst_rows": max(burst_lengths) if burst_lengths else 0,
        "mean_loss_burst_rows": round(float(np.mean(burst_lengths)), 2) if burst_lengths else 0.0,
        "tx_duration_s": round(elapsed_s, 3),
        "wire_tx_bytes_total": net_delta.tx_bytes,
        "wire_rx_bytes_total": net_delta.rx_bytes,
    }
    return received_mask, net_meta


class OfflineMetroPTScorer:
    """P1'de eğitilmiş 3 MetroPT-3 modelini yığın (batch) olarak skorlar."""

    def __init__(self, models_dir: Path) -> None:
        import torch

        torch.set_num_threads(2)
        self._torch = torch

        iso_meta = json.loads((models_dir / "isolation_forest_meta.json").read_text(encoding="utf-8"))
        iso_bundle = joblib.load(models_dir / iso_meta["model_file"])
        self.iso_model = iso_bundle["model"]
        self.iso_scaler = iso_bundle["scaler"]
        self.iso_threshold = float(iso_meta["threshold"])

        ae_meta = json.loads((models_dir / "autoencoder_meta.json").read_text(encoding="utf-8"))
        ae_ckpt = torch.load(
            models_dir / ae_meta["weights_file"], map_location="cpu", weights_only=True
        )
        self.ae_model = _build_dense_autoencoder(
            int(ae_ckpt["input_dim"]), tuple(int(d) for d in ae_ckpt["hidden_dims"])
        )
        self.ae_model.load_state_dict(ae_ckpt["state_dict"])
        self.ae_model.eval()
        self.ae_scaler = joblib.load(models_dir / ae_meta["scaler_file"])
        self.ae_threshold = float(ae_meta["threshold"])

        xgb_meta = json.loads((models_dir / "xgboost_meta.json").read_text(encoding="utf-8"))
        self.xgb_model = joblib.load(models_dir / xgb_meta["model_file"])
        self.xgb_threshold = float(xgb_meta["threshold"])

    def score_windows(self, df_win: pd.DataFrame) -> dict[str, tuple[np.ndarray, float]]:
        """Tüm pencere tablosu için 3 modelin skor dizilerini ve eşiklerini döndürür."""
        X = df_win[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)

        X_iso = self.iso_scaler.transform(X)
        iso_scores = -self.iso_model.decision_function(X_iso)

        X_ae = self.ae_scaler.transform(X).astype(np.float32)
        with self._torch.no_grad():
            t_in = self._torch.from_numpy(X_ae)
            t_rec = self.ae_model(t_in)
            ae_scores = self._torch.mean((t_rec - t_in) ** 2, dim=1).numpy()

        probs = self.xgb_model.predict_proba(X)
        xgb_scores = probs[:, 1] + probs[:, 2]

        return {
            "isolation_forest": (iso_scores, self.iso_threshold),
            "autoencoder": (ae_scores, self.ae_threshold),
            "xgboost": (xgb_scores, self.xgb_threshold),
        }


def evaluate_mask_offline(
    df_slice: pd.DataFrame,
    received_mask: np.ndarray,
    scorer: OfflineMetroPTScorer,
    failure3_list: list[Any],
    baseline_window_count: int,
) -> list[dict[str, Any]]:
    """Verilen teslim maskesiyle kayıp satırları süzüp pencere özniteliği + ML çıkarımını değerlendirir."""
    df_recv = df_slice.loc[received_mask].reset_index(drop=True)
    if len(df_recv) < METROPT_MIN_SAMPLES:
        return [
            {
                "model": m_name,
                "windows_formed": 0,
                "windows_baseline": baseline_window_count,
                "window_survival_ratio": 0.0,
                "mean_samples_per_window": 0.0,
                "detected_pre_failure": False,
                "lead_time_pre_failure_min": np.nan,
                "detected_any_event": False,
                "offset_before_start_min": np.nan,
                "false_alarm_events": 0,
                "false_alarms_per_day": 0.0,
                "false_alarm_windows": 0,
                "observed_normal_days": 0.0,
                "f1_all_fault": 0.0,
                "recall_all_fault": 0.0,
                "precision_all_fault": 0.0,
            }
            for m_name in ("isolation_forest", "autoencoder", "xgboost")
        ]

    try:
        df_win = extract_sliding_windows(
            df_recv,
            window_seconds=METROPT_WINDOW_SECONDS,
            stride_seconds=METROPT_STRIDE_SECONDS,
            min_samples=METROPT_MIN_SAMPLES,
        )
    except ValueError:
        df_win = pd.DataFrame()

    if len(df_win) == 0:
        return [
            {
                "model": m_name,
                "windows_formed": 0,
                "windows_baseline": baseline_window_count,
                "window_survival_ratio": 0.0,
                "mean_samples_per_window": 0.0,
                "detected_pre_failure": False,
                "lead_time_pre_failure_min": np.nan,
                "detected_any_event": False,
                "offset_before_start_min": np.nan,
                "false_alarm_events": 0,
                "false_alarms_per_day": 0.0,
                "false_alarm_windows": 0,
                "observed_normal_days": 0.0,
                "f1_all_fault": 0.0,
                "recall_all_fault": 0.0,
                "precision_all_fault": 0.0,
            }
            for m_name in ("isolation_forest", "autoencoder", "xgboost")
        ]

    df_labeled = label_metropt_windows(
        df_win, failures=failure3_list, pre_failure_hours=METROPT_PRE_FAILURE_HOURS
    )
    score_map = scorer.score_windows(df_labeled)

    out_rows: list[dict[str, Any]] = []
    for m_name, (scores, threshold) in score_map.items():
        ev = evaluate_metropt_predictions(
            df_labeled,
            scores,
            threshold=threshold,
            failures=failure3_list,
            pre_failure_hours=METROPT_PRE_FAILURE_HOURS,
            k=METROPT_ALARM_CONSECUTIVE_K,
            stride_seconds=METROPT_STRIDE_SECONDS,
        )
        pf = ev["per_failure"][0] if ev["per_failure"] else {}
        out_rows.append(
            {
                "model": m_name,
                "windows_formed": int(len(df_labeled)),
                "windows_baseline": int(baseline_window_count),
                "window_survival_ratio": round(len(df_labeled) / max(baseline_window_count, 1), 6),
                "mean_samples_per_window": round(float(df_labeled["n_samples"].mean()), 2),
                "detected_pre_failure": bool(pf.get("detected_pre_failure", False)),
                "lead_time_pre_failure_min": (
                    float(pf["lead_time_minutes"])
                    if pf.get("lead_time_minutes") is not None
                    else np.nan
                ),
                "detected_any_event": bool(pf.get("detected_during_or_pre_failure", False)),
                "offset_before_start_min": (
                    float(pf["offset_before_start_minutes"])
                    if pf.get("offset_before_start_minutes") is not None
                    else np.nan
                ),
                "false_alarm_events": int(ev["false_alarms"]["total_false_alarm_events"]),
                "false_alarms_per_day": float(ev["false_alarms"]["false_alarms_per_day"]),
                "false_alarm_windows": int(ev["false_alarms"]["total_false_alarm_windows"]),
                "observed_normal_days": float(ev["observed_normal_days"]),
                "f1_all_fault": float(ev["window_metrics_all_fault"]["f1"]),
                "recall_all_fault": float(ev["window_metrics_all_fault"]["recall"]),
                "precision_all_fault": float(ev["window_metrics_all_fault"]["precision"]),
            }
        )
    return out_rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="E3-B — Kaynak kısıtlı cihaz (32 mesaj tampon) + hızlandırılmış oynatma"
    )
    parser.add_argument("--broker", default=DEFAULT_BROKER_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_BROKER_PORT)
    parser.add_argument("--iface", default=DEFAULT_IFACE)
    parser.add_argument("--losses", type=float, nargs="+", default=[0, 1, 5, 10, 20])
    parser.add_argument("--qos-list", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--delay-ms", type=float, default=25.0)
    parser.add_argument("--rate", type=float, default=1400.0)
    parser.add_argument("--qos0-max-buf", type=int, default=32)
    parser.add_argument("--merge-existing", action="store_true")
    args = parser.parse_args()

    ensure_output_dirs()
    mask_dir = RESULTS_NET_DIR / "e3b_masks"
    mask_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    print(f"[E3-B] MetroPT-3 Arıza #3 dilimi yükleniyor ({SLICE_START} -> {SLICE_END})...", flush=True)
    df_slice = load_metropt_failure3_slice()
    print(f"[E3-B] Dilim boyutu: {len(df_slice)} satır", flush=True)

    all_failures = load_failures()
    failure3_list = [f for f in all_failures if f.failure_id == 3]

    df_base_win = extract_sliding_windows(
        df_slice,
        window_seconds=METROPT_WINDOW_SECONDS,
        stride_seconds=METROPT_STRIDE_SECONDS,
        min_samples=METROPT_MIN_SAMPLES,
    )
    baseline_window_count = len(df_base_win)

    payloads = build_raw_payload_bytes(df_slice)
    scorer = OfflineMetroPTScorer(PROJECT_ROOT / "models" / "metropt")

    summary_rows: list[dict[str, Any]] = []
    try:
        for qos in args.qos_list:
            for loss_pct in args.losses:
                print(
                    f"\n[E3-B] Aktarım başlıyor | QoS={qos} | netem delay={args.delay_ms}ms loss={loss_pct}%",
                    flush=True,
                )
                mask, net_meta = transmit_and_capture_mask(
                    broker=args.broker,
                    port=args.port,
                    iface=args.iface,
                    payloads=payloads,
                    qos=qos,
                    loss_pct=loss_pct,
                    delay_ms=args.delay_ms,
                    rate_hz=args.rate,
                    qos0_max_buf=args.qos0_max_buf,
                )
                mask_file = mask_dir / f"mask_qos{qos}_loss{int(loss_pct)}.npy"
                np.save(mask_file, mask)

                print(
                    f"[E3-B] Bitti | QoS={qos} loss={loss_pct}% | "
                    f"teslim={net_meta['rows_received']}/{net_meta['rows_sent']} "
                    f"({net_meta['row_delivery_ratio']*100:.2f}%) | "
                    f"skipped_rows={net_meta['skipped_rows']} | buf_drops={net_meta['buf_drops']} | "
                    f"süre={net_meta['tx_duration_s']:.1f}s",
                    flush=True,
                )

                ml_results = evaluate_mask_offline(
                    df_slice=df_slice,
                    received_mask=mask,
                    scorer=scorer,
                    failure3_list=failure3_list,
                    baseline_window_count=baseline_window_count,
                )
                for mrow in ml_results:
                    summary_rows.append(
                        {
                            "qos": qos,
                            "netem_loss_pct": loss_pct,
                            "netem_delay_ms": args.delay_ms,
                            **net_meta,
                            **mrow,
                        }
                    )
                gc.collect()
                time.sleep(0.3)
    finally:
        clear_netem(args.iface)

    df_summary = pd.DataFrame(summary_rows)
    out_path = RESULTS_NET_DIR / "e3b_buffer_constrained_summary.csv"
    if args.merge_existing and out_path.exists():
        df_old = pd.read_csv(out_path)
        key_pairs = set(zip(df_summary["qos"], df_summary["netem_loss_pct"]))
        keep_mask = [
            (q, l) not in key_pairs
            for q, l in zip(df_old["qos"], df_old["netem_loss_pct"])
        ]
        df_summary = (
            pd.concat([df_old.loc[keep_mask], df_summary], ignore_index=True)
            .sort_values(["qos", "netem_loss_pct", "model"])
            .reset_index(drop=True)
        )
    df_summary.to_csv(out_path, index=False)
    print(f"\n[E3-B] Tamamlandı ({time.perf_counter() - t_all:.1f}s) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
