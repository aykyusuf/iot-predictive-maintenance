"""Deney E5 (Opsiyonel) — TLS (8883) Açık / Kapalı (1883) Ek Yük Analizi.

İki aşamalı ölçüm yapar:
1. Bağlantı el sıkışma (handshake) gecikmesi ve tel baytı (TCP+MQTT CONNECT vs
   TCP+TLS+MQTT CONNECT — 20 tekrar).
2. Kararlı durum (steady-state) yayın gecikmesi (p50, p95, p99), throughput ve
   mesaj başına tel baytı (QoS 0 ve QoS 1; 10, 100, 1000 msg/s; ham sensör satırı;
   3 tekrar).

Çıktılar:
- `results/network/e5_tls_handshake_summary.csv`
- `results/network/e5_tls_overhead_trials.csv`
- `results/network/e5_tls_overhead_summary.csv`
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
    DEFAULT_BROKER_TLS_PORT,
    DEFAULT_CA_CERT,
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


def measure_handshakes(
    *,
    broker: str,
    plain_port: int,
    tls_port: int,
    ca_cert: str,
    iface: str,
    n_repeats: int = 20,
) -> pd.DataFrame:
    """Plaintext (1883) vs TLS (8883) bağlantı kurma süresi ve bayt yükünü ölçer."""
    clear_netem(iface)
    rows: list[dict[str, Any]] = []

    for mode, port, use_tls in [("plain_1883", plain_port, False), ("tls_8883", tls_port, True)]:
        times_ms: list[float] = []
        tx_list: list[int] = []
        rx_list: list[int] = []
        for i in range(n_repeats):
            c = create_mqtt_client(
                f"e5-hs-{mode}-{i}-{int(time.time() * 1000) % 10000}",
                clean_session=True,
                use_tls=use_tls,
                ca_cert=ca_cert,
            )
            net_before = read_net_dev(iface)
            try:
                conn_ms = connect_and_wait(c, broker, port, keepalive=30, tcp_nodelay=True)
            finally:
                time.sleep(0.02)
                net_after = read_net_dev(iface)
                c.loop_stop()
                c.disconnect()
            delta = net_after.delta(net_before)
            times_ms.append(conn_ms)
            tx_list.append(delta.tx_bytes)
            rx_list.append(delta.rx_bytes)
            time.sleep(0.03)

        st = latency_stats(times_ms)
        rows.append(
            {
                "mode": mode,
                "port": port,
                "use_tls": use_tls,
                "repeats": n_repeats,
                "handshake_mean_ms": round(st["mean_ms"], 3),
                "handshake_std_ms": round(st["std_ms"], 3),
                "handshake_p50_ms": round(st["p50_ms"], 3),
                "handshake_p95_ms": round(st["p95_ms"], 3),
                "handshake_tx_bytes_mean": round(float(np.mean(tx_list)), 1),
                "handshake_rx_bytes_mean": round(float(np.mean(rx_list)), 1),
                "handshake_total_bytes_mean": round(float(np.mean(tx_list) + np.mean(rx_list)), 1),
            }
        )
        print(
            f"[E5-HS] {mode:10s} | p50={st['p50_ms']:.2f}ms p95={st['p95_ms']:.2f}ms | "
            f"bytes(tx+rx)={np.mean(tx_list) + np.mean(rx_list):.0f} B",
            flush=True,
        )

    return pd.DataFrame(rows)


def run_steady_trial(
    *,
    broker: str,
    port: int,
    use_tls: bool,
    ca_cert: str,
    iface: str,
    prefix: bytes,
    suffix: bytes,
    qos: int,
    rate_hz: int,
    n_msgs: int,
    repeat: int,
) -> dict[str, Any]:
    """Plaintext veya TLS üzerinde kararlı durum yayın testi."""
    clear_netem(iface)
    mode = "tls_8883" if use_tls else "plain_1883"
    topic = f"bench/e5/{mode}/q{qos}/r{rate_hz}/t{repeat}"
    cid_base = f"e5-{mode}-q{qos}-r{rate_hz}-t{repeat}-{int(time.time() * 1000) % 100000}"

    recv_lock = threading.Lock()
    received_lat_ms: dict[int, float] = {}
    recv_ts_ns: list[int] = []
    all_done = threading.Event()

    sub = create_mqtt_client(
        f"{cid_base}-sub", clean_session=True, use_tls=use_tls, ca_cert=ca_cert, max_inflight=500
    )
    pub = create_mqtt_client(
        f"{cid_base}-pub", clean_session=True, use_tls=use_tls, ca_cert=ca_cert, max_inflight=500
    )

    def _on_message(_c: Any, _u: Any, msg: Any) -> None:
        now_ns = time.perf_counter_ns()
        seq, sent_ns = decode_seq_and_sent_ns(msg.payload)
        lat_ms = max(0.0, (now_ns - sent_ns) / 1e6)
        with recv_lock:
            if seq not in received_lat_ms:
                received_lat_ms[seq] = lat_ms
                recv_ts_ns.append(now_ns)
                if len(received_lat_ms) >= n_msgs:
                    all_done.set()

    sub.on_message = _on_message

    try:
        connect_and_wait(sub, broker, port, keepalive=60, tcp_nodelay=True)
        subscribe_and_wait(sub, topic, qos=qos)
        connect_and_wait(pub, broker, port, keepalive=60, tcp_nodelay=True)

        pub.publish(f"{topic}/warmup", b"ok", qos=qos).wait_for_publish(timeout=3.0)
        time.sleep(0.15)

        net_before = read_net_dev(iface)
        total_payload = 0
        t0_ns = time.perf_counter_ns()
        interval_ns = int(1_000_000_000 / rate_hz)

        for seq in range(n_msgs):
            target_ns = t0_ns + seq * interval_ns
            now_ns = time.perf_counter_ns()
            sleep_sec = (target_ns - now_ns) / 1e9
            if sleep_sec > 0.0004:
                time.sleep(sleep_sec)
            elif sleep_sec > 0:
                while time.perf_counter_ns() < target_ns:
                    pass
            sent_ns = time.perf_counter_ns()
            payload = encode_fast_payload(prefix, suffix, seq, sent_ns)
            total_payload += len(payload)
            pub.publish(topic, payload=payload, qos=qos)

        t1_ns = time.perf_counter_ns()
        all_done.wait(timeout=5.0)
        time.sleep(0.15)
        net_after = read_net_dev(iface)
    finally:
        pub.loop_stop()
        pub.disconnect()
        sub.loop_stop()
        sub.disconnect()

    delta = net_after.delta(net_before)
    n_unique = len(received_lat_ms)
    lstats = latency_stats(list(received_lat_ms.values()))
    pub_dur_s = max((t1_ns - t0_ns) / 1e9, 1e-6)
    if len(recv_ts_ns) >= 2:
        span_s = max((max(recv_ts_ns) - min(recv_ts_ns)) / 1e9, 1e-6)
        sub_thr = (n_unique - 1) / span_s
    else:
        sub_thr = n_unique / pub_dur_s

    return {
        "mode": mode,
        "use_tls": use_tls,
        "port": port,
        "qos": qos,
        "target_rate_msg_s": rate_hz,
        "repeat": repeat,
        "sent_msgs": n_msgs,
        "received_msgs": n_unique,
        "delivery_ratio": round(n_unique / n_msgs, 6),
        "sub_throughput_msg_s": round(sub_thr, 2),
        "latency_mean_ms": round(lstats["mean_ms"], 4),
        "latency_p50_ms": round(lstats["p50_ms"], 4),
        "latency_p95_ms": round(lstats["p95_ms"], 4),
        "latency_p99_ms": round(lstats["p99_ms"], 4),
        "payload_bytes_per_msg": round(total_payload / n_msgs, 2),
        "wire_tx_bytes_per_msg": round(delta.tx_bytes / n_msgs, 2),
        "wire_rx_bytes_per_msg": round(delta.rx_bytes / max(n_unique, 1), 2),
        "wire_total_bytes_per_msg": round((delta.tx_bytes + delta.rx_bytes) / n_msgs, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="E5 — TLS (8883) vs Plaintext (1883) ek yük deneyi")
    parser.add_argument("--broker", default=DEFAULT_BROKER_HOST)
    parser.add_argument("--plain-port", type=int, default=DEFAULT_BROKER_PORT)
    parser.add_argument("--tls-port", type=int, default=DEFAULT_BROKER_TLS_PORT)
    parser.add_argument("--ca-cert", default=DEFAULT_CA_CERT)
    parser.add_argument("--iface", default=DEFAULT_IFACE)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--rates", type=int, nargs="+", default=[10, 100, 1000])
    parser.add_argument("--qos-list", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()

    ensure_output_dirs()
    t_all = time.perf_counter()

    # 1) Handshake ölçümü
    df_hs = measure_handshakes(
        broker=args.broker,
        plain_port=args.plain_port,
        tls_port=args.tls_port,
        ca_cert=args.ca_cert,
        iface=args.iface,
        n_repeats=20,
    )
    hs_path = RESULTS_NET_DIR / "e5_tls_handshake_summary.csv"
    df_hs.to_csv(hs_path, index=False)

    # 2) Kararlı durum yayın ölçümü
    templates = build_realistic_templates()
    prefix, suffix = prepare_fast_payload_parts(templates["raw"])
    msgs_by_rate = {10: 60, 100: 300, 1000: 2500}

    rows: list[dict[str, Any]] = []
    total_runs = 2 * len(args.rates) * len(args.qos_list) * args.repeats
    idx = 0
    for use_tls, port in [(False, args.plain_port), (True, args.tls_port)]:
        for rate_hz in args.rates:
            n_msgs = msgs_by_rate.get(rate_hz, 300)
            for qos in args.qos_list:
                for rep in range(1, args.repeats + 1):
                    idx += 1
                    res = run_steady_trial(
                        broker=args.broker,
                        port=port,
                        use_tls=use_tls,
                        ca_cert=args.ca_cert,
                        iface=args.iface,
                        prefix=prefix,
                        suffix=suffix,
                        qos=qos,
                        rate_hz=rate_hz,
                        n_msgs=n_msgs,
                        repeat=rep,
                    )
                    rows.append(res)
                    print(
                        f"[E5 {idx:02d}/{total_runs}] mode={res['mode']:10s} rate={rate_hz:4d} "
                        f"qos={qos} rep={rep} | p50={res['latency_p50_ms']:6.2f}ms "
                        f"p99={res['latency_p99_ms']:6.2f}ms | txB/m={res['wire_tx_bytes_per_msg']:6.1f} "
                        f"| totB/m={res['wire_total_bytes_per_msg']:6.1f}",
                        flush=True,
                    )
                    gc.collect()
                    time.sleep(0.1)

    df_trials = pd.DataFrame(rows)
    df_trials.to_csv(RESULTS_NET_DIR / "e5_tls_overhead_trials.csv", index=False)

    group_cols = ["mode", "use_tls", "target_rate_msg_s", "qos"]
    metric_cols = [
        "delivery_ratio",
        "sub_throughput_msg_s",
        "latency_mean_ms",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_p99_ms",
        "payload_bytes_per_msg",
        "wire_tx_bytes_per_msg",
        "wire_rx_bytes_per_msg",
        "wire_total_bytes_per_msg",
    ]
    summary = df_trials.groupby(group_cols, as_index=False).agg({c: ["mean", "std"] for c in metric_cols})
    summary.columns = [
        "_".join(col).rstrip("_") if isinstance(col, tuple) else col for col in summary.columns
    ]
    summary["repeats"] = args.repeats
    summary = summary.sort_values(["target_rate_msg_s", "qos", "use_tls"]).reset_index(drop=True)

    out_path = RESULTS_NET_DIR / "e5_tls_overhead_summary.csv"
    summary.to_csv(out_path, index=False)
    print(f"[E5] Tamamlandı ({time.perf_counter() - t_all:.1f}s) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
