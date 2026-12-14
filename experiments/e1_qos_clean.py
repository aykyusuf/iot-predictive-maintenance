"""Deney E1 — Temiz Ağda MQTT QoS 0 / 1 / 2 Karşılaştırması.

Koşullar:
- Mesaj tipleri: ham sensör satırı (~330 B) ve 43 öznitelikli pencere mesajı (~1450 B)
- Yayın hızları: 10, 100, 1000 msg/s
- QoS düzeyleri: 0, 1, 2
- Tekrar sayısı: 3 (varsayılan)

Ölçümler:
- Uçtan uca gecikme (p50, p95, p99, ortalama) — aynı konteynerde tek monotonic saat
- Yayın ve teslim throughput (msg/s)
- Teslim oranı ve tekilleştirilmiş mesaj sayısı
- Mesaj başına tel baytı (`/proc/net/dev` RX, TX ve toplam farkı)

Çıktılar:
- `results/network/e1_qos_clean_trials.csv` (ham tekrarlar)
- `results/network/e1_qos_clean_summary.csv` (koşul bazlı ortalama ve std)
"""

from __future__ import annotations

import argparse
import gc
import threading
import time
from typing import Any

import numpy as np
import pandas as pd

from net_common import (
    DEFAULT_BROKER_HOST,
    DEFAULT_BROKER_PORT,
    DEFAULT_IFACE,
    RESULTS_NET_DIR,
    build_realistic_templates,
    clear_netem,
    connect_and_wait,
    create_mqtt_client,
    decode_seq_and_sent_ns,
    encode_fast_payload,
    ensure_output_dirs,
    latency_stats,
    prepare_fast_payload_parts,
    read_net_dev,
    subscribe_and_wait,
)


def run_single_trial(
    *,
    broker: str,
    port: int,
    iface: str,
    msg_type: str,
    prefix: bytes,
    suffix: bytes,
    qos: int,
    rate_hz: int,
    n_msgs: int,
    repeat: int,
    drain_timeout: float = 5.0,
) -> dict[str, Any]:
    """Tek bir E1 (mesaj tipi, hız, QoS, tekrar) denemesini yürütür."""
    clear_netem(iface)
    topic = f"bench/e1/{msg_type}/q{qos}/r{rate_hz}/t{repeat}"
    cid_base = f"e1-{msg_type}-q{qos}-r{rate_hz}-t{repeat}-{int(time.time() * 1000) % 100000}"

    recv_lock = threading.Lock()
    received_lat_ms: dict[int, float] = {}
    recv_timestamps_ns: list[int] = []
    total_callbacks = 0
    all_received_ev = threading.Event()

    sub = create_mqtt_client(f"{cid_base}-sub", clean_session=True, max_inflight=500, max_queued=20000)
    pub = create_mqtt_client(f"{cid_base}-pub", clean_session=True, max_inflight=500, max_queued=20000)

    def _on_message(_client: Any, _userdata: Any, msg: Any) -> None:
        nonlocal total_callbacks
        now_ns = time.perf_counter_ns()
        seq, sent_ns = decode_seq_and_sent_ns(msg.payload)
        lat_ms = max(0.0, (now_ns - sent_ns) / 1e6)
        with recv_lock:
            total_callbacks += 1
            if seq not in received_lat_ms:
                received_lat_ms[seq] = lat_ms
                recv_timestamps_ns.append(now_ns)
                if len(received_lat_ms) >= n_msgs:
                    all_received_ev.set()

    sub.on_message = _on_message

    try:
        connect_and_wait(sub, broker, port, keepalive=60, tcp_nodelay=True)
        subscribe_and_wait(sub, topic, qos=qos)
        connect_and_wait(pub, broker, port, keepalive=60, tcp_nodelay=True)

        # Isınma mesajı: ilk TCP/MQTT tampon ayarlarının ölçüme karışmasını önler
        warmup_topic = f"{topic}/warmup"
        pub.publish(warmup_topic, b"warmup", qos=qos).wait_for_publish(timeout=3.0)
        time.sleep(0.15)

        # Ağ arayüzü başlangıç sayaçlarını al
        net_before = read_net_dev(iface)
        total_payload_bytes = 0
        publish_errors = 0

        t_pub_start_ns = time.perf_counter_ns()
        interval_ns = int(1_000_000_000 / rate_hz)

        for seq in range(n_msgs):
            target_ns = t_pub_start_ns + seq * interval_ns
            now_ns = time.perf_counter_ns()
            sleep_sec = (target_ns - now_ns) / 1e9
            if sleep_sec > 0.0004:
                time.sleep(sleep_sec)
            elif sleep_sec > 0:
                # 1000 msg/s hızında kısa meşgul-bekleme ile daha kararlı adım zamanlaması
                while time.perf_counter_ns() < target_ns:
                    pass

            sent_ns = time.perf_counter_ns()
            payload = encode_fast_payload(prefix, suffix, seq, sent_ns)
            total_payload_bytes += len(payload)
            info = pub.publish(topic, payload=payload, qos=qos)
            if info.rc != 0:
                publish_errors += 1

        t_pub_end_ns = time.perf_counter_ns()

        # Tüm mesajların teslim edilmesini bekle (en fazla drain_timeout)
        all_received_ev.wait(timeout=drain_timeout)
        # QoS 1/2 son PUBACK/PUBCOMP paketlerinin de ağ sayaçlarına yansıması için kısa bekleme
        time.sleep(0.15)
        net_after = read_net_dev(iface)
    finally:
        pub.loop_stop()
        pub.disconnect()
        sub.loop_stop()
        sub.disconnect()

    net_delta = net_after.delta(net_before)
    n_unique = len(received_lat_ms)
    duplicates = max(0, total_callbacks - n_unique)
    delivery_ratio = n_unique / n_msgs if n_msgs > 0 else 0.0

    pub_dur_s = max((t_pub_end_ns - t_pub_start_ns) / 1e9, 1e-6)
    pub_throughput = n_msgs / pub_dur_s

    if len(recv_timestamps_ns) >= 2:
        recv_span_s = max((max(recv_timestamps_ns) - min(recv_timestamps_ns)) / 1e9, 1e-6)
        sub_throughput = (n_unique - 1) / recv_span_s if n_unique > 1 else n_unique / pub_dur_s
    else:
        sub_throughput = n_unique / pub_dur_s

    lstats = latency_stats(list(received_lat_ms.values()))
    avg_payload = total_payload_bytes / n_msgs
    denom_sent = max(n_msgs, 1)
    denom_recv = max(n_unique, 1)

    # Not: Publisher ve subscriber aynı konteynerde olduğundan:
    # - tx_bytes: Pub->Broker PUBLISH + QoS kontrol paketleri + Sub->Broker ACK paketleri
    # - rx_bytes: Broker->Sub PUBLISH + Broker->Pub ACK paketleri
    # - total_wire_bytes: Çift yönlü toplam (Pub->Broker + Broker->Sub) tel trafiği
    tx_per_msg = net_delta.tx_bytes / denom_sent
    rx_per_msg = net_delta.rx_bytes / denom_recv
    total_wire_per_msg = (net_delta.tx_bytes + net_delta.rx_bytes) / denom_sent

    return {
        "msg_type": msg_type,
        "qos": qos,
        "target_rate_msg_s": rate_hz,
        "repeat": repeat,
        "sent_msgs": n_msgs,
        "received_msgs": n_unique,
        "duplicates": duplicates,
        "publish_errors": publish_errors,
        "delivery_ratio": round(delivery_ratio, 6),
        "pub_duration_s": round(pub_dur_s, 4),
        "pub_throughput_msg_s": round(pub_throughput, 2),
        "sub_throughput_msg_s": round(sub_throughput, 2),
        "latency_mean_ms": round(lstats["mean_ms"], 4),
        "latency_p50_ms": round(lstats["p50_ms"], 4),
        "latency_p95_ms": round(lstats["p95_ms"], 4),
        "latency_p99_ms": round(lstats["p99_ms"], 4),
        "latency_max_ms": round(lstats["max_ms"], 4),
        "payload_bytes_per_msg": round(avg_payload, 2),
        "wire_tx_bytes_per_msg": round(tx_per_msg, 2),
        "wire_rx_bytes_per_msg": round(rx_per_msg, 2),
        "wire_total_bytes_per_msg": round(total_wire_per_msg, 2),
        "wire_tx_packets_per_msg": round(net_delta.tx_packets / denom_sent, 3),
        "wire_rx_packets_per_msg": round(net_delta.rx_packets / denom_recv, 3),
        "tx_overhead_ratio": round(tx_per_msg / avg_payload, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="E1 — Temiz ağda MQTT QoS 0/1/2 karşılaştırması")
    parser.add_argument("--broker", default=DEFAULT_BROKER_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_BROKER_PORT)
    parser.add_argument("--iface", default=DEFAULT_IFACE)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--rates", type=int, nargs="+", default=[10, 100, 1000])
    parser.add_argument("--qos-list", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--msg-types", nargs="+", default=["raw", "feature"])
    args = parser.parse_args()

    ensure_output_dirs()
    templates = build_realistic_templates()
    parts = {k: prepare_fast_payload_parts(v) for k, v in templates.items()}

    # Her hız için istatistiksel olarak yeterli örnek sayısı (p99 için >= 80 örnek)
    msgs_by_rate = {10: 80, 100: 400, 1000: 3000}

    rows: list[dict[str, Any]] = []
    total_runs = len(args.msg_types) * len(args.rates) * len(args.qos_list) * args.repeats
    idx = 0
    t_all = time.perf_counter()

    print(f"[E1] Başlıyor: toplam {total_runs} deneme ({args.repeats} tekrar)...", flush=True)
    for msg_type in args.msg_types:
        prefix, suffix = parts[msg_type]
        for rate_hz in args.rates:
            n_msgs = msgs_by_rate.get(rate_hz, max(100, rate_hz * 3))
            for qos in args.qos_list:
                for rep in range(1, args.repeats + 1):
                    idx += 1
                    res = run_single_trial(
                        broker=args.broker,
                        port=args.port,
                        iface=args.iface,
                        msg_type=msg_type,
                        prefix=prefix,
                        suffix=suffix,
                        qos=qos,
                        rate_hz=rate_hz,
                        n_msgs=n_msgs,
                        repeat=rep,
                    )
                    rows.append(res)
                    print(
                        f"[E1 {idx:02d}/{total_runs}] type={msg_type:7s} rate={rate_hz:4d} "
                        f"qos={qos} rep={rep} | deliv={res['delivery_ratio']*100:5.1f}% "
                        f"p50={res['latency_p50_ms']:6.2f}ms p95={res['latency_p95_ms']:6.2f}ms "
                        f"p99={res['latency_p99_ms']:6.2f}ms | sub_thr={res['sub_throughput_msg_s']:7.1f}/s "
                        f"| txB/msg={res['wire_tx_bytes_per_msg']:7.1f}",
                        flush=True,
                    )
                    gc.collect()
                    time.sleep(0.15)

    df_trials = pd.DataFrame(rows)
    trials_path = RESULTS_NET_DIR / "e1_qos_clean_trials.csv"
    df_trials.to_csv(trials_path, index=False)

    # Koşul bazlı özet (ortalama ± std)
    group_cols = ["msg_type", "target_rate_msg_s", "qos"]
    metric_cols = [
        "delivery_ratio",
        "pub_throughput_msg_s",
        "sub_throughput_msg_s",
        "latency_mean_ms",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_p99_ms",
        "payload_bytes_per_msg",
        "wire_tx_bytes_per_msg",
        "wire_rx_bytes_per_msg",
        "wire_total_bytes_per_msg",
        "wire_tx_packets_per_msg",
        "tx_overhead_ratio",
    ]
    agg_dict: dict[str, list[str]] = {c: ["mean", "std"] for c in metric_cols}
    summary = df_trials.groupby(group_cols, as_index=False).agg(agg_dict)
    summary.columns = [
        "_".join(col).rstrip("_") if isinstance(col, tuple) else col for col in summary.columns
    ]
    summary["repeats"] = args.repeats
    summary = summary.sort_values(["msg_type", "target_rate_msg_s", "qos"]).reset_index(drop=True)

    summary_path = RESULTS_NET_DIR / "e1_qos_clean_summary.csv"
    summary.to_csv(summary_path, index=False)
    elapsed = time.perf_counter() - t_all
    print(f"[E1] Tamamlandı ({elapsed:.1f}s) -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
