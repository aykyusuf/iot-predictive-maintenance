"""Deney E3 — Bağlantı Kesintilerinin (Tünel/Hücresel Kopma) Kestirimci Bakım Tahminine Etkisi.

Metodoloji (P3b Düzeltmesi):
- MQTT TCP üzerinde çalıştığından gerçek örnekleme hızında (10 sn/satır) rastgele paket
  kayıpları TCP yeniden iletimiyle absorbe edilir. Buna karşılık tünel veya hücresel
  kapsama kayıplarında ağ tamamen kopar (`tc netem loss 100%`), MQTT keepalive süresi
  dolar ve oturum gerçekten düşer (`MQTT_ERR_KEEPALIVE`), ardından paho otomatik olarak
  yeniden bağlanır.
- MetroPT-3 Arıza #3'ün 12 saatlik kesintisiz dilimi (`2020-06-05 00:00:00` –
  `2020-06-05 12:00:00`; 8 saat normal + 2 saat arıza öncesi + 2 saat arıza içi;
  4.359 satır, 710 temel pencere) 60× zaman sıkıştırması ile oynatılır
  (1 veri-dakikası = 1 duvar-saniyesi, 1 veri-saniyesi = 1/60 duvar-saniyesi; toplam
  oynatma 720 sn = 12 dk).
- Kesinti süreleri (30 sn, 2 dk, 5 dk, 8 dk veri zamanı) AYNI 60× oranıyla ölçeklenerek
  (0,5 sn, 2 sn, 5 sn, 8 sn duvar zamanı) parametrik kesinti oranlarına (%0, %1, %5,
  %10, %20) göre sabit seed (`seed=42`) ile rastgele dağıtılır.
- 10 koşul (5 kesinti oranı × 2 QoS) paralel olarak 10 yalıtılmış Mosquitto yayın
  portu (`1890–1899`) ve bağımsız `tc htb + u32 + netem` kuyrukları üzerinden yürütülür;
  bulut abonesi netem uygulanmayan temiz `1884` portundan dinler.
- QoS 0: `clean_session=True`, yapay tampon limiti YOK (`max_queued=0`) — kesinti ve
  yeniden bağlanma sırasında paho'nun doğal kayıp davranışı ölçülür.
- QoS 1: `clean_session=False` (kalıcı oturum) + istemci tarafı çevrimdışı kuyruk
  (`max_queued=0`, `max_inflight=200`) — yeniden bağlanınca mesajlar teslim edilir.
- Hem veri-zamanı (event-time / backfill) hem alım-zamanı (arrival-time / gerçek zamanlı)
  alarm değerlendirmesi yapılır; QoS 1 gecikmeli tesliminin gerçek zamanlı erken uyarı
  süresine etkisi (alarm gecikmesi) doğrudan ölçülür.

Zaman sıkıştırmanın TCP/MQTT sınırları (dürüst raporlama):
- TCP yeniden iletim zaman aşımları (RTO: ~0,2–1,6 sn) ve paho yeniden bağlanma
  beklemesi (`reconnect_delay_set(1, 2)`) duvar saatinde çalıştığından 60× ile
  ölçeklenmez; kesinti sonrası ~1–2 duvar-saniyelik yeniden bağlanma süresi veri
  zamanında ~1–2 dakikalık ek çevrimdışı pencereye karşılık gelir.
- MQTT `keepalive` protokol gereği tamsayı duvar-saniyesidir; 60× sıkıştırmada
  `keepalive=2 sn` (veri zamanında 120 sn eşdeğeri, ~3–4 dk kesintide oturum düşmesi)
  kullanılarak 5–8 dk tünel kesintilerinde gerçek keepalive zaman aşımı sağlanır.

Çıktılar:
- `results/network/e3_loss_prediction_summary.csv`
- `results/network/e3_outage_events.csv`
- `results/network/e3_masks/outage_qos{q}_pct{p}.npz`
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import gc
import subprocess
import threading
import time
from typing import Any

import numpy as np
import pandas as pd

from e3b_buffer_constrained import (
    OfflineMetroPTScorer,
    apply_consecutive_alarm,
    build_raw_payload_bytes,
    evaluate_metropt_predictions,
    load_metropt_failure3_slice,
)
from net_common import (
    DEFAULT_BROKER_HOST,
    DEFAULT_IFACE,
    PROJECT_ROOT,
    RESULTS_NET_DIR,
    clear_netem,
    connect_and_wait,
    create_mqtt_client,
    ensure_output_dirs,
    subscribe_and_wait,
)
from pdm.config import (
    METROPT_ALARM_CONSECUTIVE_K,
    METROPT_MIN_SAMPLES,
    METROPT_PRE_FAILURE_HOURS,
    METROPT_STRIDE_SECONDS,
    METROPT_WINDOW_SECONDS,
)
from pdm.features import extract_sliding_windows
from pdm.metropt_data import (
    FailureEvent,
    LABEL_NORMAL,
    label_metropt_windows,
    load_failures,
)

# MetroPT-3 Arıza #3: 2020-06-05 10:00:00 -> 2020-06-07 14:30:00
# 12 saatlik kesintisiz dilim: 8 saat normal + 2 saat arıza öncesi + 2 saat arıza içi
OUTAGE_SLICE_START = "2020-06-05 00:00:00"
OUTAGE_SLICE_END = "2020-06-05 12:00:00"
DEFAULT_SUB_PORT = 1884
DEFAULT_PUB_BASE_PORT = 1890


def generate_outage_schedule(
    total_data_s: float,
    outage_pct: float,
    *,
    seed: int = 42,
    duration_pool_s: tuple[float, ...] = (30.0, 120.0, 300.0, 480.0),
    min_gap_s: float = 240.0,
    margin_s: float = 300.0,
    min_long_outage_s: float = 300.0,
) -> list[tuple[float, float]]:
    """Sabit seed ile rastgele, çakışmayan kesinti aralıkları üretir (veri-saniyesi cinsinden)."""
    if outage_pct <= 0.0:
        return []

    rng = np.random.default_rng(seed + int(round(outage_pct * 100)))
    target_s = total_data_s * (outage_pct / 100.0)

    durations: list[float] = []
    acc = 0.0
    long_cands = [d for d in duration_pool_s if d >= min_long_outage_s]
    if target_s >= min_long_outage_s and long_cands:
        feasible_long = [d for d in long_cands if d <= target_s]
        d0 = float(rng.choice(feasible_long)) if feasible_long else float(min(long_cands))
        durations.append(d0)
        acc += d0

    while acc < target_s - 20.0:
        rem = target_s - acc
        cands = [d for d in duration_pool_s if d <= rem + 30.0]
        if not cands:
            if rem >= 30.0:
                durations.append(round(rem, 1))
                acc += rem
            break
        d = float(rng.choice(cands))
        if d > rem and rem >= 30.0:
            d = round(rem, 1)
        durations.append(d)
        acc += d

    rng.shuffle(durations)

    avail_start = margin_s
    avail_end = total_data_s - margin_s
    n = len(durations)
    slack = (avail_end - avail_start) - sum(durations) - max(0, n - 1) * min_gap_s
    if slack <= 0:
        raise ValueError(
            f"Kesintiler dilime sığmıyor (outage_pct={outage_pct}%, n={n}, slack={slack:.1f}s)"
        )

    cuts = np.sort(rng.uniform(0.0, slack, size=n))
    gaps = np.diff(np.concatenate([[0.0], cuts, [slack]]))

    intervals: list[tuple[float, float]] = []
    cur = avail_start
    for idx, d in enumerate(durations):
        cur += float(gaps[idx])
        if idx > 0:
            cur += min_gap_s
        intervals.append((round(cur, 1), round(cur + d, 1)))
        cur += d
    return intervals


@dataclass
class FlowSpec:
    """Paralel bir (QoS, kesinti oranı) MQTT+netem akışının tanımı ve canlı istatistikleri."""

    flow_id: int
    qos: int
    outage_pct: float
    pub_port: int
    tc_class_id: int
    topic: str
    intervals_data_s: list[tuple[float, float]]
    n_rows: int
    received_mask: np.ndarray = field(init=False)
    sent_wall_s: np.ndarray = field(init=False)
    recv_wall_s: np.ndarray = field(init=False)
    recv_count: int = 0
    disconnect_episodes: int = 0
    keepalive_disconnect_callbacks: int = 0
    reconnect_count: int = 0
    session_present_reconnects: int = 0
    publish_no_conn_count: int = 0
    publish_other_err_count: int = 0
    is_connected: bool = True
    events_log: list[dict[str, Any]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self.received_mask = np.zeros(self.n_rows, dtype=bool)
        self.sent_wall_s = np.full(self.n_rows, np.nan, dtype=np.float64)
        self.recv_wall_s = np.full(self.n_rows, np.nan, dtype=np.float64)


def _run_tc(args: list[str]) -> None:
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def setup_htb_per_port_netem(
    flows: list[FlowSpec],
    *,
    iface: str,
    base_delay_ms: float,
) -> None:
    """Her yayın portu için bağımsız `tc htb + u32 + netem` sınıfı kurar; abone portu temiz kalır."""
    clear_netem(iface)
    _run_tc(["tc", "qdisc", "add", "dev", iface, "root", "handle", "1:", "htb", "r2q", "1000", "default", "10"])
    _run_tc(["tc", "class", "add", "dev", iface, "parent", "1:", "classid", "1:1", "htb", "rate", "1000mbit"])
    _run_tc(["tc", "class", "add", "dev", iface, "parent", "1:1", "classid", "1:10", "htb", "rate", "1000mbit"])

    for fl in flows:
        cid = fl.tc_class_id
        _run_tc(["tc", "class", "add", "dev", iface, "parent", "1:1", "classid", f"1:{cid}", "htb", "rate", "100mbit"])
        _run_tc(
            [
                "tc",
                "qdisc",
                "add",
                "dev",
                iface,
                "parent",
                f"1:{cid}",
                "handle",
                f"{cid}:",
                "netem",
                "delay",
                f"{base_delay_ms:g}ms",
            ]
        )
        _run_tc(
            [
                "tc",
                "filter",
                "add",
                "dev",
                iface,
                "protocol",
                "ip",
                "parent",
                "1:0",
                "prio",
                "1",
                "u32",
                "match",
                "ip",
                "protocol",
                "6",
                "0xff",
                "match",
                "ip",
                "dport",
                str(fl.pub_port),
                "0xffff",
                "flowid",
                f"1:{cid}",
            ]
        )


def set_port_outage_state(
    iface: str,
    tc_class_id: int,
    *,
    outage_active: bool,
    base_delay_ms: float,
) -> None:
    """Belirli yayın portunun netem kuralını %100 kayıp (kesinti) veya temel gecikmeye geçirir."""
    if outage_active:
        cmd = [
            "tc",
            "qdisc",
            "change",
            "dev",
            iface,
            "parent",
            f"1:{tc_class_id}",
            "handle",
            f"{tc_class_id}:",
            "netem",
            "loss",
            "100%",
        ]
    else:
        cmd = [
            "tc",
            "qdisc",
            "change",
            "dev",
            iface,
            "parent",
            f"1:{tc_class_id}",
            "handle",
            f"{tc_class_id}:",
            "netem",
            "delay",
            f"{base_delay_ms:g}ms",
        ]
    _run_tc(cmd)


def run_parallel_outage_experiment(
    *,
    broker: str,
    sub_port: int,
    pub_base_port: int,
    iface: str,
    df_slice: pd.DataFrame,
    payloads: list[bytes],
    qos_list: list[int],
    outage_pcts: list[float],
    compression: float,
    keepalive_wall_s: int,
    base_delay_ms: float,
    seed: int,
    duration_pool_s: tuple[float, ...],
    min_gap_s: float,
    margin_s: float,
    drain_seconds: float = 20.0,
) -> tuple[list[FlowSpec], int]:
    """Tüm (QoS, kesinti oranı) akışlarını gerçek MQTT + per-port netem ile paralel çalıştırır."""
    ts_sec = df_slice["timestamp"].astype("datetime64[s]").astype(np.int64).to_numpy()
    data_offsets_s = (ts_sec - ts_sec[0]).astype(np.float64)
    total_data_s = float(data_offsets_s[-1])
    total_wall_s = total_data_s / compression
    n_rows = len(payloads)

    # Kesinti oranı başına ortak (eşleştirilmiş) kesinti takvimi üret
    schedule_by_pct: dict[float, list[tuple[float, float]]] = {}
    for pct in outage_pcts:
        schedule_by_pct[pct] = generate_outage_schedule(
            total_data_s,
            pct,
            seed=seed,
            duration_pool_s=duration_pool_s,
            min_gap_s=min_gap_s,
            margin_s=margin_s,
        )

    flows: list[FlowSpec] = []
    topic_to_flow: dict[str, FlowSpec] = {}
    fid = 0
    for pct in outage_pcts:
        for qos in qos_list:
            topic = f"bench/e3/outage/q{qos}/p{int(round(pct))}"
            fl = FlowSpec(
                flow_id=fid,
                qos=qos,
                outage_pct=pct,
                pub_port=pub_base_port + fid,
                tc_class_id=101 + fid,
                topic=topic,
                intervals_data_s=schedule_by_pct[pct],
                n_rows=n_rows,
            )
            flows.append(fl)
            topic_to_flow[topic] = fl
            fid += 1

    print(
        f"[E3] Paralel kesinti düzeneği: {len(flows)} akış | veri={total_data_s/3600:.2f} saat "
        f"({n_rows} satır) | sıkıştırma={compression:g}× (duvar={total_wall_s:.1f} sn = {total_wall_s/60:.2f} dk) | "
        f"keepalive={keepalive_wall_s} sn (veri eşdeğeri={keepalive_wall_s*compression:.0f} sn)",
        flush=True,
    )
    for pct in outage_pcts:
        ivs = schedule_by_pct[pct]
        tot_m = sum(b - a for a, b in ivs) / 60.0
        n_long = sum(1 for a, b in ivs if (b - a) >= 300.0)
        print(
            f"     kesinti=%{pct:4.1f} -> {len(ivs):2d} olay (≥5dk: {n_long:2d}), "
            f"toplam={tot_m:5.1f} veri-dk ({tot_m*60/compression:5.1f} duvar-sn)",
            flush=True,
        )

    # 1) Temiz bulut abonesi (port 1884 — netem dışı)
    run_tag = int(time.time() * 1000) % 100000
    sub = create_mqtt_client(
        f"e3-outage-sub-{run_tag}",
        clean_session=True,
        max_inflight=500,
        max_queued=0,
    )
    sub_disconnects = 0
    experiment_active = threading.Event()
    t0_box: list[float] = []

    def _sub_on_disconnect(_c: Any, _u: Any, _fl: Any, _rc: Any, _pr: Any) -> None:
        nonlocal sub_disconnects
        if experiment_active.is_set():
            sub_disconnects += 1

    def _sub_on_message(_c: Any, _u: Any, msg: Any) -> None:
        if not t0_box:
            return
        recv_t = time.perf_counter() - t0_box[0]
        fl = topic_to_flow.get(msg.topic)
        if fl is None:
            return
        p = msg.payload
        # Format: {"seq":123,...}
        i2 = p.index(b",", 7)
        seq = int(p[7:i2])
        if 0 <= seq < fl.n_rows:
            with fl.lock:
                if not fl.received_mask[seq]:
                    fl.received_mask[seq] = True
                    fl.recv_wall_s[seq] = recv_t
                    fl.recv_count += 1

    sub.on_disconnect = _sub_on_disconnect
    sub.on_message = _sub_on_message

    pubs: dict[int, Any] = {}
    try:
        # 2) Önce per-port HTB + netem temel gecikmeyi kur
        setup_htb_per_port_netem(flows, iface=iface, base_delay_ms=base_delay_ms)

        # 3) Temiz aboneyi bağla ve tüm akış konularına abone ol
        connect_and_wait(sub, broker, sub_port, keepalive=60, tcp_nodelay=True)
        for fl in flows:
            subscribe_and_wait(sub, fl.topic, qos=fl.qos)

        # 4) Her akış için bağımsız MQTT yayıncı istemcisini kendi portuna bağla
        for fl in flows:
            pub = create_mqtt_client(
                f"e3-outage-pub-{run_tag}-f{fl.flow_id}-q{fl.qos}",
                clean_session=(fl.qos == 0),
                max_inflight=200,
                max_queued=0,  # Yapay kuyruk limiti YOK
            )
            pub.reconnect_delay_set(min_delay=1, max_delay=2)

            def _make_on_disc(flow: FlowSpec):
                def _on_disc(_c: Any, _u: Any, _fl: Any, rc: Any, _pr: Any) -> None:
                    if not experiment_active.is_set() or not t0_box:
                        return
                    now_s = time.perf_counter() - t0_box[0]
                    rc_str = str(rc)
                    with flow.lock:
                        if "Keep alive" in rc_str or "keep alive" in rc_str.lower():
                            flow.keepalive_disconnect_callbacks += 1
                        if flow.is_connected:
                            flow.is_connected = False
                            flow.disconnect_episodes += 1
                            flow.events_log.append(
                                {
                                    "qos": flow.qos,
                                    "outage_pct": flow.outage_pct,
                                    "event_type": "mqtt_disconnect",
                                    "wall_s": round(now_s, 3),
                                    "data_min": round(now_s * compression / 60.0, 2),
                                    "detail": rc_str,
                                }
                            )
                return _on_disc

            def _make_on_conn(flow: FlowSpec):
                def _on_conn(_c: Any, _u: Any, flags: Any, rc: Any, _pr: Any) -> None:
                    if not experiment_active.is_set() or not t0_box:
                        return
                    now_s = time.perf_counter() - t0_box[0]
                    sp = bool(getattr(flags, "session_present", False))
                    with flow.lock:
                        flow.is_connected = True
                        flow.reconnect_count += 1
                        if sp:
                            flow.session_present_reconnects += 1
                        flow.events_log.append(
                            {
                                "qos": flow.qos,
                                "outage_pct": flow.outage_pct,
                                "event_type": "mqtt_reconnect",
                                "wall_s": round(now_s, 3),
                                "data_min": round(now_s * compression / 60.0, 2),
                                "detail": f"rc={rc},session_present={sp}",
                            }
                        )
                return _on_conn

            pub.on_disconnect = _make_on_disc(fl)
            connect_and_wait(pub, broker, fl.pub_port, keepalive=keepalive_wall_s, tcp_nodelay=True)
            pub.on_connect = _make_on_conn(fl)
            pubs[fl.flow_id] = pub

        # Isınma
        for fl in flows:
            pubs[fl.flow_id].publish(f"{fl.topic}/warmup", b"ok", qos=fl.qos).wait_for_publish(timeout=3.0)
        time.sleep(0.2)

        # 5) Merkezi netem kesinti zamanlayıcı olay listesi (wall_s sıralı)
        tc_events: list[tuple[float, bool, FlowSpec, float]] = []
        for fl in flows:
            for start_d, end_d in fl.intervals_data_s:
                start_w = start_d / compression
                end_w = end_d / compression
                tc_events.append((start_w, True, fl, end_d - start_d))
                tc_events.append((end_w, False, fl, end_d - start_d))
        tc_events.sort(key=lambda item: item[0])

        t0 = time.perf_counter() + 0.5
        t0_box.append(t0)
        experiment_active.set()

        # Kesinti zamanlayıcı iş parçacığı
        stop_sched = threading.Event()

        def _tc_scheduler() -> None:
            for ev_wall_s, is_start, fl, dur_data_s in tc_events:
                if stop_sched.is_set():
                    break
                while True:
                    rem = (t0 + ev_wall_s) - time.perf_counter()
                    if rem <= 0 or stop_sched.is_set():
                        break
                    time.sleep(min(rem, 0.25))
                if stop_sched.is_set():
                    break
                set_port_outage_state(
                    iface,
                    fl.tc_class_id,
                    outage_active=is_start,
                    base_delay_ms=base_delay_ms,
                )
                now_s = time.perf_counter() - t0
                with fl.lock:
                    fl.events_log.append(
                        {
                            "qos": fl.qos,
                            "outage_pct": fl.outage_pct,
                            "event_type": "outage_start" if is_start else "outage_end",
                            "wall_s": round(now_s, 3),
                            "data_min": round(now_s * compression / 60.0, 2),
                            "detail": f"dur_data_s={dur_data_s:.1f}",
                        }
                    )

        # Akış başına hafif yayıncı iş parçacığı
        def _publisher_worker(fl: FlowSpec) -> None:
            pub = pubs[fl.flow_id]
            topic = fl.topic
            qos = fl.qos
            for i in range(n_rows):
                target = t0 + data_offsets_s[i] / compression
                dt = target - time.perf_counter()
                if dt > 0.0005:
                    time.sleep(dt)
                sent_rel = time.perf_counter() - t0
                fl.sent_wall_s[i] = sent_rel
                info = pub.publish(topic, payload=payloads[i], qos=qos)
                rc_int = int(info.rc)
                if rc_int == 4:  # MQTT_ERR_NO_CONN
                    fl.publish_no_conn_count += 1
                elif rc_int != 0:
                    fl.publish_other_err_count += 1

        # İlerleme izleyicisi (her 60 sn'de bir özet basar)
        def _progress_monitor() -> None:
            next_report = t0 + 60.0
            while not stop_sched.is_set():
                now = time.perf_counter()
                if now >= next_report:
                    elapsed = now - t0
                    pct_done = min(100.0, 100.0 * elapsed / max(total_wall_s, 1.0))
                    q0_20 = [f for f in flows if f.qos == 0 and f.outage_pct == max(outage_pcts)]
                    q1_20 = [f for f in flows if f.qos == 1 and f.outage_pct == max(outage_pcts)]
                    extra = ""
                    if q0_20 and q1_20:
                        f0, f1 = q0_20[0], q1_20[0]
                        extra = (
                            f" | %20 QoS0 recv={f0.recv_count} disc={f0.disconnect_episodes} | "
                            f"%20 QoS1 recv={f1.recv_count} disc={f1.disconnect_episodes} reconn={f1.reconnect_count}"
                        )
                    print(
                        f"[E3] İlerleme: {elapsed:5.0f}/{total_wall_s:.0f}s ({pct_done:5.1f}%){extra}",
                        flush=True,
                    )
                    next_report += 60.0
                time.sleep(1.0)

        sched_thr = threading.Thread(target=_tc_scheduler, daemon=True)
        mon_thr = threading.Thread(target=_progress_monitor, daemon=True)
        pub_thrs = [threading.Thread(target=_publisher_worker, args=(fl,)) for fl in flows]

        sched_thr.start()
        mon_thr.start()
        for t in pub_thrs:
            t.start()
        for t in pub_thrs:
            t.join()

        # Tüm portları temiz duruma döndür ve QoS 1 kuyruğunun boşalmasını bekle
        stop_sched.set()
        sched_thr.join(timeout=2.0)
        for fl in flows:
            set_port_outage_state(iface, fl.tc_class_id, outage_active=False, base_delay_ms=base_delay_ms)

        drain_deadline = time.perf_counter() + drain_seconds
        while time.perf_counter() < drain_deadline:
            q1_pending = [fl for fl in flows if fl.qos == 1 and fl.recv_count < fl.n_rows]
            if not q1_pending:
                # QoS 0 son paketleri için de kısa süre bekle
                time.sleep(1.0)
                break
            time.sleep(0.25)

        experiment_active.clear()
        mon_thr.join(timeout=2.0)
    finally:
        experiment_active.clear()
        clear_netem(iface)
        for pub in pubs.values():
            pub.loop_stop()
            pub.disconnect()
        sub.loop_stop()
        sub.disconnect()

    return flows, sub_disconnects


def compute_loss_bursts(received_mask: np.ndarray) -> tuple[int, int, float]:
    """Ardışık kayıp satır patlamalarının sayısını, en uzununu ve ortalamasını hesaplar."""
    lost = ~received_mask
    bursts: list[int] = []
    cur = 0
    for is_lost in lost:
        if is_lost:
            cur += 1
        elif cur > 0:
            bursts.append(cur)
            cur = 0
    if cur > 0:
        bursts.append(cur)
    if not bursts:
        return 0, 0, 0.0
    return len(bursts), max(bursts), round(float(np.mean(bursts)), 2)


def evaluate_flow_offline_and_realtime(
    *,
    df_slice: pd.DataFrame,
    flow: FlowSpec,
    compression: float,
    scorer: OfflineMetroPTScorer,
    failure3_list: list[FailureEvent],
    baseline_window_count: int,
) -> list[dict[str, Any]]:
    """Hem veri-zamanı (event-time) hem alım-zamanı (real-time) ML değerlendirmesi yapar."""
    mask = flow.received_mask
    df_recv = df_slice.loc[mask].reset_index(drop=True)

    # Satır düzeyi ağ teslim gecikmeleri (duvar-sn ve eşdeğer veri-sn)
    sent_recv = flow.sent_wall_s[mask]
    recv_recv = flow.recv_wall_s[mask]
    row_delay_wall_s = np.maximum(0.0, recv_recv - sent_recv)
    row_delay_wall_s = np.nan_to_num(row_delay_wall_s, nan=0.0)

    def _empty_rows() -> list[dict[str, Any]]:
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
                "realtime_detected_pre_failure": False,
                "realtime_offset_before_start_min": np.nan,
                "first_alarm_delay_data_min": np.nan,
                "first_alarm_delay_wall_s": np.nan,
                "alarm_delay_p50_data_min": np.nan,
                "alarm_delay_p95_data_min": np.nan,
                "alarm_delay_max_data_min": np.nan,
                "alarm_delay_max_wall_s": np.nan,
                "n_delayed_alarm_windows_gt1m": 0,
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

    if len(df_recv) < METROPT_MIN_SAMPLES:
        return _empty_rows()

    try:
        df_win = extract_sliding_windows(
            df_recv,
            window_seconds=METROPT_WINDOW_SECONDS,
            stride_seconds=METROPT_STRIDE_SECONDS,
            min_samples=METROPT_MIN_SAMPLES,
        )
    except ValueError:
        return _empty_rows()

    if len(df_win) == 0:
        return _empty_rows()

    # Her pencerenin gerçek alım-zamanında hazır olma anını hesapla (extract_sliding_windows ile birebir)
    ts_recv_sec = pd.to_datetime(df_recv["timestamp"]).astype("datetime64[s]").astype(np.int64).to_numpy()
    avail_data_sec = ts_recv_sec.astype(np.float64) + row_delay_wall_s * compression

    win_end_sec = pd.to_datetime(df_win["timestamp"]).astype("datetime64[s]").astype(np.int64).to_numpy()
    left = np.searchsorted(ts_recv_sec, win_end_sec - int(METROPT_WINDOW_SECONDS), side="left")
    right = np.searchsorted(ts_recv_sec, win_end_sec, side="right")

    win_ready_sec = np.empty(len(df_win), dtype=np.float64)
    for j in range(len(df_win)):
        l_idx, r_idx = int(left[j]), int(right[j])
        if r_idx > l_idx:
            win_ready_sec[j] = max(float(win_end_sec[j]), float(np.max(avail_data_sec[l_idx:r_idx])))
        else:
            win_ready_sec[j] = float(win_end_sec[j])

    df_labeled = label_metropt_windows(
        df_win, failures=failure3_list, pre_failure_hours=METROPT_PRE_FAILURE_HOURS
    )
    score_map = scorer.score_windows(df_labeled)

    ev_f3 = failure3_list[0]
    f3_start_sec = float(pd.Timestamp(ev_f3.start).value // 10**9)
    f3_end_sec = float(pd.Timestamp(ev_f3.end).value // 10**9)
    pre_start_sec = f3_start_sec - float(METROPT_PRE_FAILURE_HOURS * 3600.0)
    k_consec = METROPT_ALARM_CONSECUTIVE_K

    out_rows: list[dict[str, Any]] = []
    for m_name, (scores, threshold) in score_map.items():
        # 1) Veri-zamanı (event-time) değerlendirmesi
        ev = evaluate_metropt_predictions(
            df_labeled,
            scores,
            threshold=threshold,
            failures=failure3_list,
            pre_failure_hours=METROPT_PRE_FAILURE_HOURS,
            k=k_consec,
            stride_seconds=METROPT_STRIDE_SECONDS,
        )
        pf = ev["per_failure"][0] if ev["per_failure"] else {}

        # 2) Alım-zamanı (gerçek zamanlı) alarm değerlendirmesi
        alarm_active, _alarm_trigger = apply_consecutive_alarm(
            scores,
            df_labeled["timestamp"],
            threshold=threshold,
            k=k_consec,
            max_gap_seconds=METROPT_STRIDE_SECONDS * 2,
        )

        # Ardışık k pencerenin tamamı geldiğinde alarm gerçek zamanda tetiklenir
        alarm_emit_sec = np.full(len(df_labeled), np.nan, dtype=np.float64)
        for j in range(len(df_labeled)):
            if alarm_active[j]:
                j0 = max(0, j - k_consec + 1)
                alarm_emit_sec[j] = float(np.max(win_ready_sec[j0 : j + 1]))

        in_event = (win_end_sec >= pre_start_sec) & (win_end_sec <= f3_end_sec) & alarm_active
        event_indices = np.flatnonzero(in_event)

        if len(event_indices) > 0:
            first_idx = int(event_indices[0])
            first_data_sec = float(win_end_sec[first_idx])
            # Gerçek zamanda ilk ulaşan olay alarmı
            first_emit_sec = float(np.min(alarm_emit_sec[event_indices]))
            rt_offset_min = (f3_start_sec - first_emit_sec) / 60.0
            rt_detected_pre = rt_offset_min > 0.0
            first_delay_data_s = max(0.0, first_emit_sec - first_data_sec)
            first_delay_data_min = first_delay_data_s / 60.0
            first_delay_wall_s = first_delay_data_s / compression

            # Tüm arıza/ön-arıza alarm pencerelerindeki gecikme dağılımı
            all_alarm_delays_data_s = np.maximum(
                0.0, alarm_emit_sec[event_indices] - win_end_sec[event_indices].astype(np.float64)
            )
            all_alarm_delays_min = all_alarm_delays_data_s / 60.0
            ad_p50 = float(np.percentile(all_alarm_delays_min, 50))
            ad_p95 = float(np.percentile(all_alarm_delays_min, 95))
            ad_max = float(np.max(all_alarm_delays_min))
            ad_max_wall = float(np.max(all_alarm_delays_data_s) / compression)
            n_delayed_gt1m = int(np.sum(all_alarm_delays_min > 1.0))
        else:
            rt_offset_min = np.nan
            rt_detected_pre = False
            first_delay_data_min = np.nan
            first_delay_wall_s = np.nan
            ad_p50 = np.nan
            ad_p95 = np.nan
            ad_max = np.nan
            ad_max_wall = np.nan
            n_delayed_gt1m = 0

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
                "realtime_detected_pre_failure": bool(rt_detected_pre),
                "realtime_offset_before_start_min": (
                    round(float(rt_offset_min), 2) if not np.isnan(rt_offset_min) else np.nan
                ),
                "first_alarm_delay_data_min": (
                    round(float(first_delay_data_min), 2)
                    if not np.isnan(first_delay_data_min)
                    else np.nan
                ),
                "first_alarm_delay_wall_s": (
                    round(float(first_delay_wall_s), 3)
                    if not np.isnan(first_delay_wall_s)
                    else np.nan
                ),
                "alarm_delay_p50_data_min": round(ad_p50, 2) if not np.isnan(ad_p50) else np.nan,
                "alarm_delay_p95_data_min": round(ad_p95, 2) if not np.isnan(ad_p95) else np.nan,
                "alarm_delay_max_data_min": round(ad_max, 2) if not np.isnan(ad_max) else np.nan,
                "alarm_delay_max_wall_s": round(ad_max_wall, 3) if not np.isnan(ad_max_wall) else np.nan,
                "n_delayed_alarm_windows_gt1m": n_delayed_gt1m,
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
        description="E3 — Bağlantı kesintilerinin (tünel/hücresel kopma) MetroPT-3 tahminine etkisi"
    )
    parser.add_argument("--broker", default=DEFAULT_BROKER_HOST)
    parser.add_argument("--sub-port", type=int, default=DEFAULT_SUB_PORT)
    parser.add_argument("--pub-base-port", type=int, default=DEFAULT_PUB_BASE_PORT)
    parser.add_argument("--iface", default=DEFAULT_IFACE)
    parser.add_argument("--slice-start", default=OUTAGE_SLICE_START)
    parser.add_argument("--slice-end", default=OUTAGE_SLICE_END)
    parser.add_argument("--outage-pcts", type=float, nargs="+", default=[0, 1, 5, 10, 20])
    parser.add_argument("--qos-list", type=int, nargs="+", default=[0, 1])
    parser.add_argument(
        "--compression",
        type=float,
        default=60.0,
        help="Zaman sıkıştırma oranı (1 veri-sn = 1/compression duvar-sn; varsayılan 60x)",
    )
    parser.add_argument(
        "--keepalive",
        type=int,
        default=2,
        help="MQTT keepalive (duvar-sn; 60x sıkıştırmada 2 sn = 120 veri-sn eşdeğeri)",
    )
    parser.add_argument("--delay-ms", type=float, default=25.0, help="Çevrimiçi temel ağ gecikmesi (ms)")
    parser.add_argument("--seed", type=int, default=42, help="Sabit kesinti dağılım tohumu")
    parser.add_argument(
        "--duration-pool-s",
        type=float,
        nargs="+",
        default=[30.0, 120.0, 300.0, 480.0],
        help="Kesinti süre havuzu (veri-sn; varsayılan 30s, 2dk, 5dk, 8dk)",
    )
    parser.add_argument("--min-gap-s", type=float, default=240.0)
    parser.add_argument("--margin-s", type=float, default=300.0)
    args = parser.parse_args()

    ensure_output_dirs()
    mask_dir = RESULTS_NET_DIR / "e3_masks"
    mask_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    print(f"[E3] MetroPT-3 Arıza #3 dilimi yükleniyor ({args.slice_start} -> {args.slice_end})...", flush=True)
    df_slice = load_metropt_failure3_slice(start_str=args.slice_start, end_str=args.slice_end)
    print(f"[E3] Dilim boyutu: {len(df_slice)} satır", flush=True)

    all_failures = load_failures()
    failure3_list = [f for f in all_failures if f.failure_id == 3]

    df_base_win = extract_sliding_windows(
        df_slice,
        window_seconds=METROPT_WINDOW_SECONDS,
        stride_seconds=METROPT_STRIDE_SECONDS,
        min_samples=METROPT_MIN_SAMPLES,
    )
    baseline_window_count = len(df_base_win)
    print(f"[E3] Referans (kesintisiz) pencere sayısı: {baseline_window_count}", flush=True)

    print("[E3] Gerçek JSON sensör yükleri hazırlanıyor...", flush=True)
    payloads = build_raw_payload_bytes(df_slice)

    print("[E3] P1 modelleri yükleniyor (IsolationForest, Autoencoder, XGBoost)...", flush=True)
    scorer = OfflineMetroPTScorer(PROJECT_ROOT / "models" / "metropt")

    flows, sub_disconnects = run_parallel_outage_experiment(
        broker=args.broker,
        sub_port=args.sub_port,
        pub_base_port=args.pub_base_port,
        iface=args.iface,
        df_slice=df_slice,
        payloads=payloads,
        qos_list=args.qos_list,
        outage_pcts=args.outage_pcts,
        compression=args.compression,
        keepalive_wall_s=args.keepalive,
        base_delay_ms=args.delay_ms,
        seed=args.seed,
        duration_pool_s=tuple(args.duration_pool_s),
        min_gap_s=args.min_gap_s,
        margin_s=args.margin_s,
    )
    print(f"\n[E3] Ağ aktarımı bitti (temiz abone kopma sayısı={sub_disconnects}). ML değerlendirmesi başlıyor...", flush=True)

    summary_rows: list[dict[str, Any]] = []
    all_events: list[dict[str, Any]] = []

    for fl in flows:
        all_events.extend(fl.events_log)

        mask_file = mask_dir / f"outage_qos{fl.qos}_pct{int(round(fl.outage_pct))}.npz"
        np.savez_compressed(
            mask_file,
            received_mask=fl.received_mask,
            sent_wall_s=fl.sent_wall_s,
            recv_wall_s=fl.recv_wall_s,
        )

        n_bursts, max_burst, mean_burst = compute_loss_bursts(fl.received_mask)
        recv_delays = np.maximum(
            0.0, fl.recv_wall_s[fl.received_mask] - fl.sent_wall_s[fl.received_mask]
        )
        recv_delays = np.nan_to_num(recv_delays, nan=0.0)
        if recv_delays.size > 0:
            d_p50_w = round(float(np.percentile(recv_delays, 50)), 4)
            d_p95_w = round(float(np.percentile(recv_delays, 95)), 4)
            d_max_w = round(float(np.max(recv_delays)), 3)
            d_max_data_min = round(float(np.max(recv_delays) * args.compression / 60.0), 2)
        else:
            d_p50_w = d_p95_w = d_max_w = d_max_data_min = np.nan

        scheduled_outage_data_min = round(sum(b - a for a, b in fl.intervals_data_s) / 60.0, 2)
        net_meta = {
            "qos": fl.qos,
            "outage_pct": fl.outage_pct,
            "compression_x": args.compression,
            "keepalive_wall_s": args.keepalive,
            "keepalive_data_equiv_s": round(args.keepalive * args.compression, 1),
            "base_delay_ms": args.delay_ms,
            "seed": args.seed,
            "n_outages_scheduled": len(fl.intervals_data_s),
            "n_outages_ge_5min": sum(1 for a, b in fl.intervals_data_s if (b - a) >= 300.0),
            "scheduled_outage_data_min": scheduled_outage_data_min,
            "disconnect_episodes": fl.disconnect_episodes,
            "keepalive_disconnect_callbacks": fl.keepalive_disconnect_callbacks,
            "reconnect_count": fl.reconnect_count,
            "session_present_reconnects": fl.session_present_reconnects,
            "publish_no_conn_count": fl.publish_no_conn_count,
            "sub_disconnects": sub_disconnects,
            "rows_sent": fl.n_rows,
            "rows_received": int(fl.received_mask.sum()),
            "rows_lost": int((~fl.received_mask).sum()),
            "skipped_rows": 0,
            "row_delivery_ratio": round(float(fl.received_mask.mean()), 6),
            "n_loss_bursts": n_bursts,
            "max_loss_burst_rows": max_burst,
            "mean_loss_burst_rows": mean_burst,
            "row_delay_p50_wall_s": d_p50_w,
            "row_delay_p95_wall_s": d_p95_w,
            "row_delay_max_wall_s": d_max_w,
            "row_delay_max_data_min": d_max_data_min,
        }

        print(
            f"\n[E3] QoS={fl.qos} | kesinti=%{fl.outage_pct:4.1f} | "
            f"teslim={net_meta['rows_received']}/{net_meta['rows_sent']} ({net_meta['row_delivery_ratio']*100:.2f}%) | "
            f"kopma={fl.disconnect_episodes} reconn={fl.reconnect_count} (sp={fl.session_present_reconnects}) | "
            f"maks_satır_gecikme={d_max_w}s ({d_max_data_min} veri-dk)",
            flush=True,
        )

        ml_results = evaluate_flow_offline_and_realtime(
            df_slice=df_slice,
            flow=fl,
            compression=args.compression,
            scorer=scorer,
            failure3_list=failure3_list,
            baseline_window_count=baseline_window_count,
        )
        for mrow in ml_results:
            summary_rows.append({**net_meta, **mrow})
            print(
                f"     -> {mrow['model']:16s} | pencere={mrow['windows_formed']:3d}/{baseline_window_count} "
                f"({mrow['window_survival_ratio']*100:5.1f}%) | "
                f"veri_ofset={mrow['offset_before_start_min']} dk (ön={str(mrow['detected_pre_failure']):5s}) | "
                f"gerçek_zaman_ofset={mrow['realtime_offset_before_start_min']} dk (ön={str(mrow['realtime_detected_pre_failure']):5s}) | "
                f"ilk_alarm_gecikme={mrow['first_alarm_delay_data_min']} dk | "
                f"p95_alarm_gecikme={mrow['alarm_delay_p95_data_min']} dk | "
                f"maks_alarm_gecikme={mrow['alarm_delay_max_data_min']} dk",
                flush=True,
            )
        gc.collect()

    df_summary = pd.DataFrame(summary_rows).sort_values(["qos", "outage_pct", "model"]).reset_index(drop=True)
    out_path = RESULTS_NET_DIR / "e3_loss_prediction_summary.csv"
    df_summary.to_csv(out_path, index=False)

    df_events = pd.DataFrame(all_events)
    events_path = RESULTS_NET_DIR / "e3_outage_events.csv"
    df_events.to_csv(events_path, index=False)

    print(
        f"\n[E3] Tamamlandı ({time.perf_counter() - t_all:.1f}s) -> {out_path} ve {events_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
