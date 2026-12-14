"""P3 ağ deneyleri (E1–E5) için ortak yardımcı modül.

Bu modül Linux konteyneri içinde:
- `/proc/net/dev` arayüz sayaçlarını okuma (sıfır ek yük ile tel baytı ölçümü)
- `tc netem` kurallarını güvenli biçimde uygulama ve temizleme
- MetroPT-3 gerçek ham satır (~330 B) ve pencere özniteliği (~1450 B) JSON yükleri üretme
- Eş-saatli (publisher + subscriber aynı konteynerde) MQTT istemci yapılandırması
- Gecikme yüzdelikleri (p50, p95, p99) hesaplama
işlevlerini sağlar.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import socket
import subprocess
import threading
import time
from typing import Any

import numpy as np
import paho.mqtt.client as mqtt
import pandas as pd

from pdm.features import ALL_SENSOR_COLUMNS, window_features

# Varsayılan ortam ayarları
DEFAULT_BROKER_HOST = os.getenv("EXP_BROKER_HOST", "exp-broker")
DEFAULT_BROKER_PORT = int(os.getenv("EXP_BROKER_PORT", "1883"))
DEFAULT_BROKER_TLS_PORT = int(os.getenv("EXP_BROKER_TLS_PORT", "8883"))
DEFAULT_CA_CERT = os.getenv("EXP_CA_CERT", "/app/experiments/certs/ca.crt")
DEFAULT_IFACE = os.getenv("EXP_NET_IFACE", "eth0")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METROPT_CSV = PROJECT_ROOT / "data" / "raw" / "metropt3" / "MetroPT3(AirCompressor).csv"
RESULTS_NET_DIR = PROJECT_ROOT / "results" / "network"
FIGURES_NET_DIR = PROJECT_ROOT / "results" / "figures" / "network"


def ensure_output_dirs() -> None:
    """Deney sonuç ve grafik klasörlerini oluşturur."""
    RESULTS_NET_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_NET_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class NetDevCounters:
    """Linux `/proc/net/dev` üzerinden okunan ağ arayüzü sayaçları."""

    rx_bytes: int
    rx_packets: int
    tx_bytes: int
    tx_packets: int

    def delta(self, prev: NetDevCounters) -> NetDevCounters:
        """İki ölçüm arasındaki farkı döndürür."""
        return NetDevCounters(
            rx_bytes=max(0, self.rx_bytes - prev.rx_bytes),
            rx_packets=max(0, self.rx_packets - prev.rx_packets),
            tx_bytes=max(0, self.tx_bytes - prev.tx_bytes),
            tx_packets=max(0, self.tx_packets - prev.tx_packets),
        )


def read_net_dev(iface: str = DEFAULT_IFACE) -> NetDevCounters:
    """Belirtilen ağ arayüzünün `/proc/net/dev` RX/TX bayt ve paket sayaçlarını okur."""
    with open("/proc/net/dev", "r", encoding="utf-8") as f:
        for line in f:
            if ":" not in line:
                continue
            name, rest = line.split(":", 1)
            if name.strip() == iface:
                parts = rest.split()
                return NetDevCounters(
                    rx_bytes=int(parts[0]),
                    rx_packets=int(parts[1]),
                    tx_bytes=int(parts[8]),
                    tx_packets=int(parts[9]),
                )
    raise RuntimeError(f"Ağ arayüzü /proc/net/dev içinde bulunamadı: {iface}")


def clear_netem(iface: str = DEFAULT_IFACE) -> None:
    """Arayüzdeki kök `tc qdisc` (netem) kuralını temizler."""
    subprocess.run(
        ["tc", "qdisc", "del", "dev", iface, "root"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def apply_netem(
    delay_ms: float = 0.0,
    jitter_ms: float = 0.0,
    loss_pct: float = 0.0,
    corr_pct: float = 0.0,
    iface: str = DEFAULT_IFACE,
) -> str:
    """Egress arayüzüne `tc netem` gecikme, jitter ve paket kaybı uygular.

    Önce mevcut kuralı temizler; tüm parametreler 0 ise arayüzü temiz bırakır.
    """
    clear_netem(iface)
    args: list[str] = ["tc", "qdisc", "add", "dev", iface, "root", "netem"]
    has_rule = False

    if delay_ms > 0:
        has_rule = True
        args += ["delay", f"{delay_ms:g}ms"]
        if jitter_ms > 0:
            args += [f"{jitter_ms:g}ms"]
            if corr_pct > 0:
                args += [f"{corr_pct:g}%"]

    if loss_pct > 0:
        has_rule = True
        args += ["loss", f"{loss_pct:g}%"]

    if not has_rule:
        return "clean"

    subprocess.run(args, check=True)
    return " ".join(args)


def build_realistic_templates(csv_path: Path = METROPT_CSV) -> dict[str, dict[str, Any]]:
    """MetroPT-3 gerçek sensör verisinden ham satır ve öznitelik penceresi şablonları üretir.

    Gönderim sırasında yalnızca `seq` ve `sent_at` alanları güncellenerek
    yüksek yayın hızlarında (1000 msg/s) JSON serileştirme darboğazı en aza indirilir.
    """
    df = pd.read_csv(csv_path, nrows=120)
    row = df.iloc[0]

    raw_base: dict[str, Any] = {
        "ts": str(row["timestamp"]).replace(" ", "T"),
        "sent_at": 0,
        "seq": 0,
    }
    for col in ALL_SENSOR_COLUMNS:
        raw_base[col] = round(float(row[col]), 6)

    feats = window_features(df.iloc[:60])
    feats_rounded = {k: round(float(v), 6) for k, v in feats.items()}
    feat_base: dict[str, Any] = {
        "ts": str(df.iloc[59]["timestamp"]).replace(" ", "T"),
        "window_start": str(df.iloc[0]["timestamp"]).replace(" ", "T"),
        "n_samples": 60,
        "sent_at": 0,
        "edge_sent_at": 0,
        "seq": 0,
        "features": feats_rounded,
    }

    return {
        "raw": raw_base,
        "feature": feat_base,
    }


def make_payload_bytes(template: dict[str, Any], seq: int, sent_ns: int) -> bytes:
    """Şablon sözlüğe sıra numarası ve nanosaniye zaman damgası gömerek JSON baytı üretir.

    Not: Yüksek hızda (1000 msg/s) en düşük CPU maliyeti için önceden serileştirilmiş
    sabit gövde yerine doğrudan hızlı biçimlendirme kullanılır.
    """
    body = dict(template)
    body["seq"] = seq
    body["sent_at"] = sent_ns
    return json.dumps(body, separators=(",", ":")).encode("utf-8")


def prepare_fast_payload_parts(template: dict[str, Any]) -> tuple[bytes, bytes]:
    """1000 msg/s hızında düşük CPU kullanımı için ön-serileştirilmiş JSON önek/sonek üretir.

    Üretilen JSON geçerli ve gerçek MetroPT-3 şemasıyla aynı boyuttadır:
    `{"seq":<int>,"sent_at":<int>,"ts":..., ...}`
    """
    rest = {k: v for k, v in template.items() if k not in ("seq", "sent_at")}
    rest_json = json.dumps(rest, separators=(",", ":")).encode("utf-8")
    # rest_json '{' ile başlar; başındaki '{' karakterini atıp seq ve sent_at öneki ekleriz
    suffix = b"," + rest_json[1:]
    prefix = b'{"seq":'
    return prefix, suffix


def encode_fast_payload(prefix: bytes, suffix: bytes, seq: int, sent_ns: int) -> bytes:
    """Ön-serileştirilmiş önek/sonek ile geçerli JSON yükü oluşturur."""
    return prefix + str(seq).encode("ascii") + b',"sent_at":' + str(sent_ns).encode("ascii") + suffix


def decode_seq_and_sent_ns(payload: bytes) -> tuple[int, int]:
    """Hızlı ön-serileştirilmiş JSON yükünden `seq` ve `sent_at` değerlerini çıkarır."""
    # Format: {"seq":123,"sent_at":456789,...}
    if payload.startswith(b'{"seq":'):
        i1 = 7
        i2 = payload.index(b',', i1)
        seq = int(payload[i1:i2])
        j1 = i2 + 11  # b',"sent_at":' uzunluğu 11
        j2 = payload.index(b',', j1)
        sent_ns = int(payload[j1:j2])
        return seq, sent_ns
    data = json.loads(payload.decode("utf-8"))
    return int(data["seq"]), int(data["sent_at"])


def create_mqtt_client(
    client_id: str,
    *,
    clean_session: bool = True,
    use_tls: bool = False,
    ca_cert: str = DEFAULT_CA_CERT,
    max_inflight: int = 200,
    max_queued: int = 10000,
) -> mqtt.Client:
    """Standart P3 deney MQTT istemcisi oluşturur."""
    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id=client_id,
        clean_session=clean_session,
        protocol=mqtt.MQTTv311,
    )
    client.max_inflight_messages_set(max_inflight)
    client.max_queued_messages_set(max_queued)
    if use_tls:
        client.tls_set(ca_certs=ca_cert)
    return client


def connect_and_wait(
    client: mqtt.Client,
    host: str,
    port: int,
    *,
    keepalive: int = 60,
    tcp_nodelay: bool = True,
    timeout: float = 10.0,
) -> float:
    """MQTT broker'a bağlanır, CONNACK gelene kadar bekler ve bağlantı süresini (ms) döndürür."""
    connected = threading.Event()
    rc_box: list[Any] = []

    orig_on_connect = client.on_connect

    def _on_connect(c: Any, u: Any, flags: Any, rc: Any, props: Any) -> None:
        rc_box.append(rc)
        connected.set()
        if orig_on_connect is not None:
            orig_on_connect(c, u, flags, rc, props)

    client.on_connect = _on_connect
    t0 = time.perf_counter_ns()
    client.connect(host, port, keepalive=keepalive)
    if tcp_nodelay:
        sock = client.socket()
        if sock is not None:
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
    client.loop_start()
    if not connected.wait(timeout=timeout):
        client.loop_stop()
        raise TimeoutError(f"MQTT bağlantı zaman aşımı: {host}:{port}")
    conn_ms = (time.perf_counter_ns() - t0) / 1e6
    if rc_box and rc_box[0] != 0:
        client.loop_stop()
        raise RuntimeError(f"MQTT bağlantı reddedildi: rc={rc_box[0]}")
    return conn_ms


def subscribe_and_wait(
    client: mqtt.Client, topic: str, qos: int, timeout: float = 10.0
) -> None:
    """Konuya abone olur ve SUBACK gelene kadar bekler."""
    sub_done = threading.Event()

    def _on_sub(_c: Any, _u: Any, _mid: Any, _reasons: Any, _props: Any) -> None:
        sub_done.set()

    client.on_subscribe = _on_sub
    client.subscribe(topic, qos=qos)
    if not sub_done.wait(timeout=timeout):
        raise TimeoutError(f"MQTT SUBACK zaman aşımı: {topic}")


def latency_stats(latencies_ms: list[float] | np.ndarray) -> dict[str, float]:
    """Gecikme dizisinden p50, p95, p99, ortalama ve standart sapma hesaplar."""
    arr = np.asarray(latencies_ms, dtype=np.float64)
    if arr.size == 0:
        return {
            "mean_ms": float("nan"),
            "std_ms": float("nan"),
            "min_ms": float("nan"),
            "p50_ms": float("nan"),
            "p95_ms": float("nan"),
            "p99_ms": float("nan"),
            "max_ms": float("nan"),
        }
    return {
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
        "min_ms": float(np.min(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "max_ms": float(np.max(arr)),
    }
