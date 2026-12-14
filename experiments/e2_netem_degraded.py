"""Deney E2 — Bozulmuş Ağda (`tc netem`) MQTT QoS 0 / 1 / 2 Performansı.

Koşullar:
- Paket kaybı: %0, %1, %5, %10, %20
- Ağ gecikmesi (±jitter): 0 ms (±0), 50 ms (±5 ms, %25 korelasyon), 200 ms (±20 ms, %25 korelasyon)
- QoS düzeyleri: 0, 1, 2
- Mesaj tipi: MetroPT-3 ham sensör satırı (~330 B), 20 msg/s
- Netem kuralı MQTT bağlantıları (CONNECT + SUBACK) kurulduktan SONRA egress arayüzüne uygulanır.

Not: E2'de 5x3x3 = 45 koşul bulunduğundan toplam çalışma süresini makul (<45 dk)
tutmak amacıyla varsayılan tekrar sayısı 2 (her koşulda toplam 120 mesaj) olarak
seçilmiştir; `--repeats 3` ile 3 tekrara çıkarılabilir.

Çıktılar:
- `results/network/e2_netem_degraded_trials.csv`
- `results/network/e2_netem_degraded_summary.csv`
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
    apply_netem,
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


DELAY_JITTER_PROFILES: dict[int, tuple[int, int]] = {
    0: (0, 0),       # 0 ms gecikme, 0 ms jitter
    50: (5, 25),     # 50 ms ± 5 ms (%25 korelasyon — yapay TCP yeniden sıralamasını önler)
    200: (20, 25),   # 200 ms ± 20 ms (%25 korelasyon)
}


def run_single_trial(
    *,
    broker: str,
    port: int,
    iface: str,
    prefix: bytes,
    suffix: bytes,
    qos: int,
    delay_ms: int,
    jitter_ms: int,
    corr_pct: int,
    loss_pct: float,
    rate_hz: float,
    n_msgs: int,
    drain_timeout: float,
    repeat: int,
) -> dict[str, Any]:
    """Tek bir E2 netem denemesini yürütür."""
    clear_netem(iface)
    topic = f"bench/e2/q{qos}/d{delay_ms}/l{int(loss_pct)}/t{repeat}"
    cid_base = f"e2-q{qos}-d{delay_ms}-l{int(loss_pct)}-r{repeat}-{int(time.time() * 1000) % 100000}"

    recv_lock = threading.Lock()
    received_lat_ms: dict[int, float] = {}
    total_callbacks = 0
    all_received_ev = threading.Event()

    pub_lock = threading.Lock()
    mid_sent_ns: dict[int, int] = {}
    pub_confirm_ms: list[float] = []

    sub = create_mqtt_client(
        f"{cid_base}-sub",
        clean_session=True,
        max_inflight=200,
        max_queued=10000,
    )
    pub = create_mqtt_client(
        f"{cid_base}-pub",
        clean_session=True,
        max_inflight=200,
        max_queued=10000,
    )

    def _on_message(_client: Any, _userdata: Any, msg: Any) -> None:
        nonlocal total_callbacks
        now_ns = time.perf_counter_ns()
        seq, sent_ns = decode_seq_and_sent_ns(msg.payload)
        lat_ms = max(0.0, (now_ns - sent_ns) / 1e6)
        with recv_lock:
            total_callbacks += 1
            if seq not in received_lat_ms:
                received_lat_ms[seq] = lat_ms
                if len(received_lat_ms) >= n_msgs:
                    all_received_ev.set()

    def _on_publish(_client: Any, _userdata: Any, mid: int, _rc: Any, _props: Any) -> None:
        now_ns = time.perf_counter_ns()
        with pub_lock:
            s_ns = mid_sent_ns.pop(mid, None)
        if s_ns is not None:
            pub_confirm_ms.append(max(0.0, (now_ns - s_ns) / 1e6))

    sub.on_message = _on_message
    pub.on_publish = _on_publish

    netem_cmd = "clean"
    try:
        # 1) Temiz ağda bağlantıları ve abonelikleri kur
        connect_and_wait(sub, broker, port, keepalive=60, tcp_nodelay=True)
        subscribe_and_wait(sub, topic, qos=qos)
        connect_and_wait(pub, broker, port, keepalive=60, tcp_nodelay=True)

        # Isınma mesajı (bağlantı doğrulama)
        pub.publish(f"{topic}/warmup", b"ok", qos=qos).wait_for_publish(timeout=3.0)
        time.sleep(0.1)

        # 2) Netem kuralını bağlantı kurulduktan SONRA egress arayüzüne uygula
        netem_cmd = apply_netem(
            delay_ms=delay_ms,
            jitter_ms=jitter_ms,
            loss_pct=loss_pct,
            corr_pct=corr_pct,
            iface=iface,
        )
        time.sleep(0.05)

        net_before = read_net_dev(iface)
        t_pub_start_ns = time.perf_counter_ns()
        interval_ns = int(1_000_000_000 / rate_hz)
        publish_errors = 0

        for seq in range(n_msgs):
            target_ns = t_pub_start_ns + seq * interval_ns
            now_ns = time.perf_counter_ns()
            sleep_sec = (target_ns - now_ns) / 1e9
            if sleep_sec > 0.0005:
                time.sleep(sleep_sec)

            sent_ns = time.perf_counter_ns()
            payload = encode_fast_payload(prefix, suffix, seq, sent_ns)
            info = pub.publish(topic, payload=payload, qos=qos)
            if info.rc != 0:
                publish_errors += 1
            else:
                with pub_lock:
                    mid_sent_ns[info.mid] = sent_ns

        t_pub_end_ns = time.perf_counter_ns()

        # 3) Sabit drain penceresi içinde gelen mesajları bekle
        all_received_ev.wait(timeout=drain_timeout)
        time.sleep(0.1)
        net_after = read_net_dev(iface)
    finally:
        # Bağlantıyı temiz kapatmak için önce netem'i kaldır
        clear_netem(iface)
        pub.loop_stop()
        pub.disconnect()
        sub.loop_stop()
        sub.disconnect()

    net_delta = net_after.delta(net_before)
    lat_vals = list(received_lat_ms.values())
    n_unique = len(lat_vals)
    duplicates = max(0, total_callbacks - n_unique)
    delivery_ratio = n_unique / n_msgs if n_msgs > 0 else 0.0
    sla_1s_count = sum(1 for x in lat_vals if x <= 1000.0)
    sla_1s_ratio = sla_1s_count / n_msgs if n_msgs > 0 else 0.0

    lstats = latency_stats(lat_vals)
    cstats = latency_stats(pub_confirm_ms)
    pub_dur_s = max((t_pub_end_ns - t_pub_start_ns) / 1e9, 1e-6)
    denom = max(n_msgs, 1)

    return {
        "qos": qos,
        "delay_ms": delay_ms,
        "jitter_ms": jitter_ms,
        "loss_pct": loss_pct,
        "repeat": repeat,
        "sent_msgs": n_msgs,
        "received_msgs": n_unique,
        "duplicates": duplicates,
        "publish_errors": publish_errors,
        "delivery_ratio": round(delivery_ratio, 6),
        "sla_1s_delivery_ratio": round(sla_1s_ratio, 6),
        "pub_duration_s": round(pub_dur_s, 3),
        "latency_mean_ms": round(lstats["mean_ms"], 3) if not np.isnan(lstats["mean_ms"]) else np.nan,
        "latency_p50_ms": round(lstats["p50_ms"], 3) if not np.isnan(lstats["p50_ms"]) else np.nan,
        "latency_p95_ms": round(lstats["p95_ms"], 3) if not np.isnan(lstats["p95_ms"]) else np.nan,
        "latency_p99_ms": round(lstats["p99_ms"], 3) if not np.isnan(lstats["p99_ms"]) else np.nan,
        "latency_max_ms": round(lstats["max_ms"], 3) if not np.isnan(lstats["max_ms"]) else np.nan,
        "pub_confirm_p50_ms": round(cstats["p50_ms"], 3) if not np.isnan(cstats["p50_ms"]) else np.nan,
        "pub_confirm_p95_ms": round(cstats["p95_ms"], 3) if not np.isnan(cstats["p95_ms"]) else np.nan,
        "wire_tx_bytes_per_msg": round(net_delta.tx_bytes / denom, 2),
        "wire_rx_bytes_per_msg": round(net_delta.rx_bytes / max(n_unique, 1), 2),
        "wire_tx_packets_per_msg": round(net_delta.tx_packets / denom, 3),
        "netem_rule": netem_cmd,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="E2 — Netem paket kaybı ve gecikme deneyi")
    parser.add_argument("--broker", default=DEFAULT_BROKER_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_BROKER_PORT)
    parser.add_argument("--iface", default=DEFAULT_IFACE)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--rate", type=float, default=20.0, help="Yayın hızı (msg/s)")
    parser.add_argument("--msgs", type=int, default=60, help="Deneme başına mesaj sayısı")
    parser.add_argument("--drain", type=float, default=3.0, help="Yayın sonrası bekleme (sn)")
    parser.add_argument("--losses", type=float, nargs="+", default=[0, 1, 5, 10, 20])
    parser.add_argument("--delays", type=int, nargs="+", default=[0, 50, 200])
    parser.add_argument("--qos-list", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    ensure_output_dirs()
    templates = build_realistic_templates()
    prefix, suffix = prepare_fast_payload_parts(templates["raw"])

    rows: list[dict[str, Any]] = []
    total_runs = len(args.delays) * len(args.losses) * len(args.qos_list) * args.repeats
    idx = 0
    t_all = time.perf_counter()

    print(
        f"[E2] Başlıyor: {total_runs} deneme (delays={args.delays}, losses={args.losses}, "
        f"qos={args.qos_list}, repeats={args.repeats}, msgs={args.msgs}@{args.rate}Hz)...",
        flush=True,
    )

    try:
        for delay_ms in args.delays:
            jitter_ms, corr_pct = DELAY_JITTER_PROFILES.get(delay_ms, (int(delay_ms * 0.1), 25))
            for loss_pct in args.losses:
                for qos in args.qos_list:
                    for rep in range(1, args.repeats + 1):
                        idx += 1
                        res = run_single_trial(
                            broker=args.broker,
                            port=args.port,
                            iface=args.iface,
                            prefix=prefix,
                            suffix=suffix,
                            qos=qos,
                            delay_ms=delay_ms,
                            jitter_ms=jitter_ms,
                            corr_pct=corr_pct,
                            loss_pct=loss_pct,
                            rate_hz=args.rate,
                            n_msgs=args.msgs,
                            drain_timeout=args.drain,
                            repeat=rep,
                        )
                        rows.append(res)
                        print(
                            f"[E2 {idx:02d}/{total_runs}] delay={delay_ms:3d}ms(±{jitter_ms:2d}) "
                            f"loss={loss_pct:4.1f}% qos={qos} rep={rep} | "
                            f"deliv={res['delivery_ratio']*100:5.1f}% (<=1s:{res['sla_1s_delivery_ratio']*100:5.1f}%) | "
                            f"p50={res['latency_p50_ms']:7.1f}ms p95={res['latency_p95_ms']:7.1f}ms "
                            f"p99={res['latency_p99_ms']:7.1f}ms | txPkt/m={res['wire_tx_packets_per_msg']:.2f}",
                            flush=True,
                        )
                        gc.collect()
                        time.sleep(0.1)
    finally:
        clear_netem(args.iface)

    df_trials = pd.DataFrame(rows)
    trials_path = RESULTS_NET_DIR / "e2_netem_degraded_trials.csv"
    df_trials.to_csv(trials_path, index=False)

    group_cols = ["delay_ms", "jitter_ms", "loss_pct", "qos"]
    metric_cols = [
        "delivery_ratio",
        "sla_1s_delivery_ratio",
        "latency_mean_ms",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_p99_ms",
        "pub_confirm_p50_ms",
        "pub_confirm_p95_ms",
        "wire_tx_bytes_per_msg",
        "wire_tx_packets_per_msg",
    ]
    agg_dict: dict[str, list[str]] = {c: ["mean", "std"] for c in metric_cols}
    summary = df_trials.groupby(group_cols, as_index=False).agg(agg_dict)
    summary.columns = [
        "_".join(col).rstrip("_") if isinstance(col, tuple) else col for col in summary.columns
    ]
    summary["repeats"] = args.repeats
    summary = summary.sort_values(["delay_ms", "loss_pct", "qos"]).reset_index(drop=True)

    summary_path = RESULTS_NET_DIR / "e2_netem_degraded_summary.csv"
    summary.to_csv(summary_path, index=False)
    elapsed = time.perf_counter() - t_all
    print(f"[E2] Tamamlandı ({elapsed:.1f}s) -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
