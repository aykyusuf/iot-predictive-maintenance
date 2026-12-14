"""Deney E4 — Edge vs Cloud Bant Genişliği ve Trafik Tasarrufu Analizi.

Üç mimari karşılaştırılır:
(a) Cloud : Tüm ham sensör satırları (10 sn aralık = 360 msg/saat, 8.640 msg/gün)
            broker üzerinden buluta gider (`factory/metro/compressor1/raw`).
(b) Edge  : Edge gateway 10 dk pencere / 1 dk adım özniteliklerini çıkarır; buluta
            yalnızca öznitelik mesajları (60 msg/saat, 1.440 msg/gün) gider
            (`factory/metro/compressor1/features`).
(c) Edge+ : Çıkarım (ML inference) da uçta çalışır; buluta yalnızca alarm geçiş
            olayları (`.../alerts`, P1 gözlenen olay sıklığıyla) ve saatlik sağlık
            özeti (`.../summary`, 1 msg/saat, 24 msg/gün) gönderilir.

Hem tam MQTT v3.1.1 başlık hesabı (sabit + değişken başlık + konu + PUBACK/PUBCOMP)
hem de Docker Linux arayüzünden (`/proc/net/dev`) gerçek tel (L2/L3/L4 + MQTT)
baytları ölçülerek saatlik, günlük, aylık (30 gün) ve 100 trenlik filo trafiği ile
yüzde tasarruflar hesaplanır.

Çıktılar:
- `results/network/e4_edge_vs_cloud_summary.csv`
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import threading
import time
from typing import Any

import numpy as np
import pandas as pd

from net_common import (
    DEFAULT_BROKER_HOST,
    DEFAULT_BROKER_PORT,
    DEFAULT_IFACE,
    METROPT_CSV,
    PROJECT_ROOT,
    RESULTS_NET_DIR,
    clear_netem,
    connect_and_wait,
    create_mqtt_client,
    ensure_output_dirs,
    read_net_dev,
    subscribe_and_wait,
)
from pdm.features import ALL_SENSOR_COLUMNS, extract_sliding_windows
from pdm.services import (
    DEFAULT_ALERTS_TOPIC,
    DEFAULT_DEVICE_ID,
    DEFAULT_FEATURES_TOPIC,
    DEFAULT_RAW_TOPIC,
    DEFAULT_TOPIC_PREFIX,
)

DEFAULT_SUMMARY_TOPIC = f"{DEFAULT_TOPIC_PREFIX}/summary"


def mqtt_varint_len(remaining_length: int) -> int:
    """MQTT v3.1.1 Remaining Length alanının bayt uzunluğunu (1–4 B) döndürür."""
    if remaining_length < 128:
        return 1
    if remaining_length < 16_384:
        return 2
    if remaining_length < 2_097_152:
        return 3
    return 4


def mqtt_publish_protocol_bytes(topic: str, payload_len: int, qos: int) -> int:
    """Tek bir MQTT v3.1.1 PUBLISH işleminin protokol baytını (başlıklar + ACK) hesaplar."""
    topic_len = len(topic.encode("utf-8"))
    packet_id_len = 2 if qos > 0 else 0
    remaining = 2 + topic_len + packet_id_len + payload_len
    fixed_hdr = 1 + mqtt_varint_len(remaining)
    publish_frame = fixed_hdr + remaining

    # Kontrol paketleri: QoS 0 -> 0 B, QoS 1 -> PUBACK (4 B), QoS 2 -> PUBREC+PUBREL+PUBCOMP (12 B)
    ack_bytes = 0 if qos == 0 else (4 if qos == 1 else 12)
    return publish_frame + ack_bytes


def sample_real_payloads() -> dict[str, list[bytes]]:
    """MetroPT-3 gerçek verisinden ham, öznitelik, alarm ve saatlik özet JSON örnekleri üretir."""
    df = pd.read_csv(METROPT_CSV, nrows=4000, usecols=["timestamp", *ALL_SENSOR_COLUMNS])
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # 1) Ham sensör satırları (500 gerçek örnek)
    raw_samples: list[bytes] = []
    for i in range(500):
        row = df.iloc[i]
        obj: dict[str, Any] = {
            "ts": row["timestamp"].isoformat(),
            "sent_at": 1700000000000000000 + i * 10_000_000_000,
            "seq": i + 1,
        }
        for col in ALL_SENSOR_COLUMNS:
            obj[col] = round(float(row[col]), 6)
        raw_samples.append(json.dumps(obj, separators=(",", ":")).encode("utf-8"))

    # 2) Pencere öznitelikleri (gerçek 10 dk/1 dk kayan pencereler)
    df_win = extract_sliding_windows(df, window_seconds=600, stride_seconds=60, min_samples=30)
    feat_cols = [c for c in df_win.columns if c not in ("timestamp", "window_start", "n_samples")]
    feat_samples: list[bytes] = []
    for i in range(min(200, len(df_win))):
        w = df_win.iloc[i]
        feats = {c: round(float(w[c]), 6) for c in feat_cols}
        obj = {
            "ts": w["timestamp"].isoformat(),
            "window_start": w["window_start"].isoformat(),
            "n_samples": int(w["n_samples"]),
            "sent_at": 1700000000000000000 + i * 60_000_000_000,
            "edge_sent_at": 1700000000005000000 + i * 60_000_000_000,
            "features": feats,
        }
        feat_samples.append(json.dumps(obj, separators=(",", ":")).encode("utf-8"))

    # 3) Alarm geçiş mesajları (P2 `inference_service.py` şemasıyla birebir aynı)
    alert_samples: list[bytes] = []
    for i, (m_name, ev_type, sev) in enumerate(
        [
            ("autoencoder", "triggered", "critical"),
            ("autoencoder", "cleared", "normal"),
            ("isolation_forest", "triggered", "warning"),
            ("isolation_forest", "cleared", "normal"),
            ("xgboost", "triggered", "critical"),
        ]
        * 20
    ):
        alert_obj = {
            "device": DEFAULT_DEVICE_ID,
            "model": m_name,
            "event": ev_type,
            "severity": sev,
            "alarm_active": ev_type == "triggered",
            "alarm_models_count": 2 if sev == "critical" else (1 if sev == "warning" else 0),
            "score": round(3.451234 + i * 0.001, 6),
            "threshold": 2.956627,
            "streak": 3 if ev_type == "triggered" else 0,
            "data_ts": "2020-06-05T09:59:00",
            "ts": datetime.now(timezone.utc).isoformat(),
            "e2e_ms": 14.523,
        }
        alert_samples.append(json.dumps(alert_obj, separators=(",", ":")).encode("utf-8"))

    # 4) Saatlik sağlık özeti mesajları (Edge+ mimarisi)
    summary_samples: list[bytes] = []
    for i in range(100):
        sum_obj = {
            "device": DEFAULT_DEVICE_ID,
            "hour_start": f"2020-06-05T{i % 24:02d}:00:00",
            "hour_end": f"2020-06-05T{i % 24:02d}:59:59",
            "windows_evaluated": 60,
            "raw_samples_ingested": 360,
            "iso_score_mean": 0.0214,
            "iso_score_max": 0.0681,
            "ae_score_mean": 0.6123,
            "ae_score_max": 2.1456,
            "xgb_score_mean": 0.0312,
            "xgb_score_max": 0.2845,
            "alarms_triggered": 0,
            "tp2_mean": 1.382,
            "tp3_mean": 8.954,
            "oil_temp_mean": 62.41,
            "motor_current_mean": 2.18,
            "health_status": "normal",
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        summary_samples.append(json.dumps(sum_obj, separators=(",", ":")).encode("utf-8"))

    return {
        "raw": raw_samples,
        "feature": feat_samples,
        "alert": alert_samples,
        "summary": summary_samples,
    }


def measure_empirical_wire_bytes_per_msg(
    *,
    broker: str,
    port: int,
    iface: str,
    topic: str,
    payloads: list[bytes],
    qos: int,
    n_send: int = 200,
) -> tuple[float, float]:
    """Gerçek Docker ağı + `/proc/net/dev` üzerinden mesaj başına uplink (TX) tel baytını ölçer.

    Not: Yalnızca publisher->broker uplink tel trafiğini yalıtmak için subscriber bu ölçümde
    ayrıca aktif tutulmaz (veya broker'a giden TX doğrudan sensör/edge çıkışını temsil eder).
    Ölçüm `10 ms` aralıkla gönderilerek TCP segment birleştirmesi (coalescing) engellenir;
    böylece gerçek zamanlı 10 sn / 60 sn periyotlu tekil mesajların gerçek TCP/IP/Ethernet
    başlık yükü doğru biçimde yansıtılır.
    """
    clear_netem(iface)
    cid = f"e4-pub-q{qos}-{int(time.time() * 1000) % 100000}"
    pub = create_mqtt_client(cid, clean_session=True, max_inflight=200, max_queued=5000)

    try:
        connect_and_wait(pub, broker, port, keepalive=60, tcp_nodelay=True)
        pub.publish(f"{topic}/warmup", b"ok", qos=qos).wait_for_publish(timeout=3.0)
        time.sleep(0.1)

        net_before = read_net_dev(iface)
        total_payload = 0
        for i in range(n_send):
            p = payloads[i % len(payloads)]
            total_payload += len(p)
            info = pub.publish(topic, payload=p, qos=qos)
            if qos > 0:
                info.wait_for_publish(timeout=3.0)
            # Gerçek zamanlı tekil gönderimi (Nagle/coalescing olmadan) temsil etmek için kısa aralık
            time.sleep(0.005)

        time.sleep(0.15)
        net_after = read_net_dev(iface)
    finally:
        pub.loop_stop()
        pub.disconnect()

    delta = net_after.delta(net_before)
    # Uplink (TX) + broker TCP/MQTT ACK (RX) = tek yönlü cihaz->broker bağlantısındaki toplam tel baytı
    uplink_tx_per_msg = delta.tx_bytes / n_send
    bidir_pub_per_msg = (delta.tx_bytes + delta.rx_bytes) / n_send
    return uplink_tx_per_msg, bidir_pub_per_msg


def get_p1_alert_events_per_day() -> float:
    """P1 `results/metrics_metropt.json` dosyasından gözlenen günlük alarm olay sayısını okur."""
    metrics_path = PROJECT_ROOT / "results" / "metrics_metropt.json"
    if not metrics_path.exists():
        return 1.0
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    # P1 en dengeli anomali modeli: Autoencoder (0.813 FA/gün + 4 gerçek arıza / 107.07 gün)
    ae = data["models"]["autoencoder"]
    fa_per_day = float(ae["false_alarms"]["false_alarms_per_day"])
    obs_days = float(ae["observed_normal_days"])
    true_events_per_day = float(ae["failures_detected_total_event"]) / max(obs_days, 1.0)
    return fa_per_day + true_events_per_day


def main() -> None:
    parser = argparse.ArgumentParser(description="E4 — Edge vs Cloud bant genişliği karşılaştırması")
    parser.add_argument("--broker", default=DEFAULT_BROKER_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_BROKER_PORT)
    parser.add_argument("--iface", default=DEFAULT_IFACE)
    parser.add_argument("--n-send", type=int, default=150, help="Ampirik tel ölçümü için mesaj sayısı")
    args = parser.parse_args()

    ensure_output_dirs()
    t_all = time.perf_counter()
    print("[E4] MetroPT-3 gerçek JSON şemaları örnekleniyor...", flush=True)
    samples = sample_real_payloads()

    topics = {
        "raw": DEFAULT_RAW_TOPIC,
        "feature": DEFAULT_FEATURES_TOPIC,
        "alert": DEFAULT_ALERTS_TOPIC,
        "summary": DEFAULT_SUMMARY_TOPIC,
    }

    avg_payload = {k: float(np.mean([len(b) for b in v])) for k, v in samples.items()}
    for k, v in avg_payload.items():
        print(f"[E4] Ortalama yük boyutu | {k:8s} ({topics[k]}): {v:.1f} B", flush=True)

    # P1 gözlenen alarm olay sıklığı (her olayda triggered + cleared = 2 MQTT mesajı)
    alarm_events_per_day = get_p1_alert_events_per_day()
    alert_msgs_per_day = alarm_events_per_day * 2.0
    alert_msgs_per_hour = alert_msgs_per_day / 24.0
    print(
        f"[E4] P1 Autoencoder gözlenen alarm olayı: {alarm_events_per_day:.3f} olay/gün "
        f"({alert_msgs_per_day:.3f} MQTT mesaj/gün, triggered+cleared)",
        flush=True,
    )

    # Sürekli 10 sn örnekleme (MetroPT-3 nominal çalışma hızı)
    raw_msgs_per_hour = 360.0       # 3600 / 10
    raw_msgs_per_day = 8640.0       # 86400 / 10
    feat_msgs_per_hour = 60.0       # stride = 60 s
    feat_msgs_per_day = 1440.0
    sum_msgs_per_hour = 1.0         # saatlik özet
    sum_msgs_per_day = 24.0

    rows: list[dict[str, Any]] = []

    for qos in (0, 1):
        # Her mesaj türü için gerçek Docker tel baytlarını ölç
        emp_tx: dict[str, float] = {}
        emp_bidir: dict[str, float] = {}
        mqtt_proto: dict[str, float] = {}

        for mtype in ("raw", "feature", "alert", "summary"):
            tx_b, bidir_b = measure_empirical_wire_bytes_per_msg(
                broker=args.broker,
                port=args.port,
                iface=args.iface,
                topic=topics[mtype],
                payloads=samples[mtype],
                qos=qos,
                n_send=args.n_send,
            )
            emp_tx[mtype] = tx_b
            emp_bidir[mtype] = bidir_b
            mqtt_proto[mtype] = float(
                np.mean([mqtt_publish_protocol_bytes(topics[mtype], len(b), qos) for b in samples[mtype]])
            )
            print(
                f"[E4] QoS={qos} | {mtype:8s} | payload={avg_payload[mtype]:6.1f} B | "
                f"mqtt_hdr_incl={mqtt_proto[mtype]:6.1f} B | wire_tx={tx_b:6.1f} B | wire_tx+rx={bidir_b:6.1f} B",
                flush=True,
            )

        # 3 mimariyi hesapla
        archs = [
            (
                "cloud",
                "Bulut (Tüm Ham Veri)",
                raw_msgs_per_hour,
                raw_msgs_per_day,
                raw_msgs_per_hour * avg_payload["raw"],
                raw_msgs_per_day * avg_payload["raw"],
                raw_msgs_per_hour * mqtt_proto["raw"],
                raw_msgs_per_day * mqtt_proto["raw"],
                raw_msgs_per_hour * emp_bidir["raw"],
                raw_msgs_per_day * emp_bidir["raw"],
            ),
            (
                "edge",
                "Uç (Yalnızca Pencere Öznitelikleri)",
                feat_msgs_per_hour,
                feat_msgs_per_day,
                feat_msgs_per_hour * avg_payload["feature"],
                feat_msgs_per_day * avg_payload["feature"],
                feat_msgs_per_hour * mqtt_proto["feature"],
                feat_msgs_per_day * mqtt_proto["feature"],
                feat_msgs_per_hour * emp_bidir["feature"],
                feat_msgs_per_day * emp_bidir["feature"],
            ),
            (
                "edge_plus",
                "Uç+ (Yalnızca Alarm + Saatlik Özet)",
                sum_msgs_per_hour + alert_msgs_per_hour,
                sum_msgs_per_day + alert_msgs_per_day,
                sum_msgs_per_hour * avg_payload["summary"] + alert_msgs_per_hour * avg_payload["alert"],
                sum_msgs_per_day * avg_payload["summary"] + alert_msgs_per_day * avg_payload["alert"],
                sum_msgs_per_hour * mqtt_proto["summary"] + alert_msgs_per_hour * mqtt_proto["alert"],
                sum_msgs_per_day * mqtt_proto["summary"] + alert_msgs_per_day * mqtt_proto["alert"],
                sum_msgs_per_hour * emp_bidir["summary"] + alert_msgs_per_hour * emp_bidir["alert"],
                sum_msgs_per_day * emp_bidir["summary"] + alert_msgs_per_day * emp_bidir["alert"],
            ),
        ]

        cloud_payload_day = archs[0][5]
        cloud_mqtt_day = archs[0][7]
        cloud_wire_day = archs[0][9]

        for (
            arch_id,
            arch_label,
            m_hr,
            m_day,
            p_hr,
            p_day,
            mq_hr,
            mq_day,
            w_hr,
            w_day,
        ) in archs:
            rows.append(
                {
                    "qos": qos,
                    "architecture": arch_id,
                    "architecture_label": arch_label,
                    "msgs_per_hour": round(m_hr, 3),
                    "msgs_per_day": round(m_day, 2),
                    "avg_payload_bytes_per_msg": round(p_day / m_day, 2),
                    "avg_mqtt_bytes_per_msg": round(mq_day / m_day, 2),
                    "avg_wire_bytes_per_msg": round(w_day / m_day, 2),
                    "payload_bytes_per_hour": round(p_hr, 1),
                    "payload_bytes_per_day": round(p_day, 1),
                    "mqtt_bytes_per_hour": round(mq_hr, 1),
                    "mqtt_bytes_per_day": round(mq_day, 1),
                    "mqtt_kb_per_day": round(mq_day / 1024.0, 2),
                    "mqtt_mb_per_month": round(mq_day * 30.0 / (1024.0 ** 2), 3),
                    "wire_bytes_per_hour": round(w_hr, 1),
                    "wire_bytes_per_day": round(w_day, 1),
                    "wire_kb_per_day": round(w_day / 1024.0, 2),
                    "wire_mb_per_month": round(w_day * 30.0 / (1024.0 ** 2), 3),
                    "fleet_100_wire_gb_per_month": round(w_day * 30.0 * 100.0 / (1024.0 ** 3), 4),
                    "payload_saving_vs_cloud_pct": round((1.0 - p_day / cloud_payload_day) * 100.0, 3),
                    "mqtt_saving_vs_cloud_pct": round((1.0 - mq_day / cloud_mqtt_day) * 100.0, 3),
                    "wire_saving_vs_cloud_pct": round((1.0 - w_day / cloud_wire_day) * 100.0, 3),
                }
            )

    df_out = pd.DataFrame(rows)
    out_path = RESULTS_NET_DIR / "e4_edge_vs_cloud_summary.csv"
    df_out.to_csv(out_path, index=False)
    print(f"[E4] Tamamlandı ({time.perf_counter() - t_all:.1f}s) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
