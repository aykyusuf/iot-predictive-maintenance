"""Canlı IoT Edge Gateway servisi.

`factory/metro/compressor1/raw` konusundaki ham sensör mesajlarını dinler,
kayan zaman penceresini bellekte tamponlar ve çevrimdışı eğitimle (P1)
birebir aynı `pdm.features.window_features` fonksiyonu ile 43 pencere
özniteliğini hesaplayarak `factory/metro/compressor1/features` konusuna yayınlar.

Ayrıca alınan ham veri baytları ile gönderilen öznitelik baytlarını sayar ve
10 saniyede bir `factory/metro/compressor1/stats` konusuna bant genişliği
karşılaştırma istatistikleri yayınlar.
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import json
import os
import queue
import signal
import threading
import time
from typing import Any

import paho.mqtt.client as mqtt
import pandas as pd

from pdm.config import METROPT_MIN_SAMPLES, METROPT_STRIDE_SECONDS, METROPT_WINDOW_SECONDS
from pdm.features import ALL_SENSOR_COLUMNS, window_features
from pdm.services import (
    DEFAULT_FEATURES_TOPIC,
    DEFAULT_RAW_TOPIC,
    DEFAULT_STATS_TOPIC,
    configure_logging,
    format_data_ts,
    parse_data_ts,
)


def build_arg_parser() -> argparse.ArgumentParser:
    """Komut satırı argüman ayrıştırıcısını oluşturur."""
    parser = argparse.ArgumentParser(
        description="MetroPT-3 ham MQTT akışından kayan pencere öznitelikleri üreten Edge Gateway."
    )
    parser.add_argument(
        "--broker",
        type=str,
        default=os.getenv("MQTT_BROKER", "localhost"),
        help="MQTT broker adresi.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("MQTT_PORT", "1883")),
        help="MQTT broker portu.",
    )
    parser.add_argument(
        "--raw-topic",
        type=str,
        default=os.getenv("MQTT_RAW_TOPIC", DEFAULT_RAW_TOPIC),
        help="Dinlenecek ham sensör MQTT konusu.",
    )
    parser.add_argument(
        "--features-topic",
        type=str,
        default=os.getenv("MQTT_FEATURES_TOPIC", DEFAULT_FEATURES_TOPIC),
        help="Pencere özniteliklerinin yayınlanacağı MQTT konusu.",
    )
    parser.add_argument(
        "--stats-topic",
        type=str,
        default=os.getenv("MQTT_STATS_TOPIC", DEFAULT_STATS_TOPIC),
        help="Bant genişliği ve mesaj istatistiklerinin yayınlanacağı MQTT konusu.",
    )
    parser.add_argument(
        "--qos",
        type=int,
        choices=(0, 1, 2),
        default=int(os.getenv("MQTT_QOS", "1")),
        help="MQTT abonelik ve yayın QoS düzeyi.",
    )
    parser.add_argument(
        "--window-seconds",
        type=int,
        default=int(os.getenv("WINDOW_SECONDS", str(METROPT_WINDOW_SECONDS))),
        help="Pencere genişliği (saniye). Varsayılan: 600 (10 dk).",
    )
    parser.add_argument(
        "--stride-seconds",
        type=int,
        default=int(os.getenv("STRIDE_SECONDS", str(METROPT_STRIDE_SECONDS))),
        help="Pencere kaydırma adımı (saniye). Varsayılan: 60 (1 dk).",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=int(os.getenv("MIN_SAMPLES", str(METROPT_MIN_SAMPLES))),
        help="Geçerli pencere için gereken en az örnek sayısı. Varsayılan: 30.",
    )
    parser.add_argument(
        "--stats-interval",
        type=float,
        default=float(os.getenv("STATS_INTERVAL", "10.0")),
        help="İstatistik yayın periyodu (saniye). Varsayılan: 10.",
    )
    parser.add_argument(
        "--client-id",
        type=str,
        default=os.getenv("MQTT_CLIENT_ID", "pdm-edge-gateway"),
        help="MQTT istemci kimliği.",
    )
    return parser


class EdgeGateway:
    """Ham MQTT mesajlarını tamponlayıp kayan pencere öznitelikleri üreten servis."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.logger = configure_logging("edge_gateway")
        self.stop_event = threading.Event()

        # Ham mesaj kuyruğu: ağ iş parçacığını (MQTT callback) bloklamamak için kullanılır
        self.msg_queue: queue.Queue[tuple[bytes, int]] = queue.Queue(maxsize=20_000)

        # Kayan pencere tamponu: (data_ts_sec, satır_sözlüğü, sent_at_ns)
        self.buffer: deque[tuple[float, dict[str, Any], int]] = deque()
        self.next_window_end: float | None = None
        self.last_data_ts: float | None = None

        # Bant genişliği ve mesaj sayaçları (iş parçacığı güvenli kilit altında)
        self.stats_lock = threading.Lock()
        self.raw_msgs_interval = 0
        self.raw_bytes_interval = 0
        self.raw_msgs_total = 0
        self.raw_bytes_total = 0
        self.feature_msgs_interval = 0
        self.feature_bytes_interval = 0
        self.feature_msgs_total = 0
        self.feature_bytes_total = 0

        self.client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=args.client_id,
            protocol=mqtt.MQTTv311,
        )
        self.client.max_inflight_messages_set(200)
        self.client.max_queued_messages_set(5000)
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message

    def _on_connect(
        self, client: mqtt.Client, _userdata: Any, _flags: Any, rc: Any, _props: Any
    ) -> None:
        if rc == 0:
            client.subscribe(self.args.raw_topic, qos=self.args.qos)
            self.logger.info(
                "MQTT broker'a bağlanıldı ve '%s' (QoS=%d) konusuna abone olundu.",
                self.args.raw_topic,
                self.args.qos,
            )
        else:
            self.logger.warning("MQTT bağlantı yanıt kodu: %s", rc)

    def _on_message(self, _client: mqtt.Client, _userdata: Any, msg: mqtt.MQTTMessage) -> None:
        raw_len = len(msg.payload)
        with self.stats_lock:
            self.raw_msgs_interval += 1
            self.raw_bytes_interval += raw_len
            self.raw_msgs_total += 1
            self.raw_bytes_total += raw_len

        try:
            self.msg_queue.put_nowait((msg.payload, time.time_ns()))
        except queue.Full:
            self.logger.warning("Ham mesaj kuyruğu dolu; en eski yerine yeni mesaj atlandı.")

    def _process_raw_message(self, payload_bytes: bytes) -> None:
        """Gelen tek bir ham mesajı tampona ekler ve hazır pencereleri hesaplar."""
        try:
            data = json.loads(payload_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self.logger.warning("Geçersiz JSON ham mesajı atlandı: %s", exc)
            return

        ts_str = data.get("ts")
        if not ts_str:
            return

        data_dt, data_ts = parse_data_ts(str(ts_str))
        sent_at = int(data.get("sent_at", time.time_ns()))

        # Simülatör yeniden başlatıldıysa (zaman geriye sıçradıysa) tamponu sıfırla
        if self.last_data_ts is not None and data_ts < self.last_data_ts - self.args.window_seconds:
            self.logger.info(
                "Zaman geriye sıçradı (%s -> %s); pencere tamponu sıfırlanıyor.",
                format_data_ts(self.last_data_ts),
                data_dt.isoformat(),
            )
            self.buffer.clear()
            self.next_window_end = None

        self.last_data_ts = data_ts

        # `window_features` fonksiyonunun beklediği satır sözlüğünü hazırla
        row_dict: dict[str, Any] = {"timestamp": data_dt}
        for col in ALL_SENSOR_COLUMNS:
            val = data.get(col)
            if val is None:
                return
            row_dict[col] = float(val)

        self.buffer.append((data_ts, row_dict, sent_at))

        if self.next_window_end is None:
            self.next_window_end = data_ts + float(self.args.window_seconds)
            return

        # Büyük bir kayıt boşluğu atlandıysa gereksiz boş adımları hızla geç
        if data_ts - self.next_window_end > float(self.args.window_seconds) * 2.0:
            self._emit_window_if_ready(self.next_window_end)
            self.next_window_end = data_ts + float(self.args.window_seconds)
            self._evict_old(self.next_window_end - float(self.args.window_seconds))
            return

        # Nedensel kayan pencere: `next_window_end <= data_ts` olduğu sürece pencereleri üret
        while self.next_window_end <= data_ts:
            self._emit_window_if_ready(self.next_window_end)
            self.next_window_end += float(self.args.stride_seconds)
            self._evict_old(self.next_window_end - float(self.args.window_seconds))

    def _evict_old(self, cutoff_ts: float) -> None:
        """Tampondan artık hiçbir gelecek pencereye girmeyecek eski örnekleri atar."""
        while self.buffer and self.buffer[0][0] < cutoff_ts:
            self.buffer.popleft()

    def _emit_window_if_ready(self, window_end: float) -> None:
        """[window_end - window_seconds, window_end] aralığından öznitelik çıkarır ve yayınlar."""
        window_start = window_end - float(self.args.window_seconds)
        window_rows: list[dict[str, Any]] = []
        latest_sent_at = 0

        for item_ts, row_dict, item_sent_at in self.buffer:
            if item_ts < window_start:
                continue
            if item_ts > window_end:
                break
            window_rows.append(row_dict)
            if item_sent_at > latest_sent_at:
                latest_sent_at = item_sent_at

        if len(window_rows) < self.args.min_samples:
            return

        # P1 çevrimdışı eğitimle birebir aynı öznitelik çıkarım fonksiyonu
        df_window = pd.DataFrame(window_rows)
        feats = window_features(df_window)

        edge_sent_at = time.time_ns()
        out_payload = {
            "ts": format_data_ts(window_end),
            "window_start": format_data_ts(window_start),
            "n_samples": len(window_rows),
            "sent_at": latest_sent_at or edge_sent_at,
            "edge_sent_at": edge_sent_at,
            "features": feats,
        }
        encoded = json.dumps(out_payload, separators=(",", ":")).encode("utf-8")
        info = self.client.publish(self.args.features_topic, payload=encoded, qos=self.args.qos)
        if info.rc != mqtt.MQTT_ERR_SUCCESS:
            self.logger.warning("Feature MQTT publish hatası (rc=%s)", info.rc)

        feat_len = len(encoded)
        with self.stats_lock:
            self.feature_msgs_interval += 1
            self.feature_bytes_interval += feat_len
            self.feature_msgs_total += 1
            self.feature_bytes_total += feat_len

    def _worker_loop(self) -> None:
        """Kuyruktaki ham mesajları sırayla işleyen çalışan iş parçacığı."""
        while not self.stop_event.is_set():
            try:
                payload_bytes, _recv_ns = self.msg_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self._process_raw_message(payload_bytes)
            except Exception as exc:  # pragma: no cover - canlı servis dayanıklılığı
                self.logger.exception("Ham mesaj işleme hatası: %s", exc)
            finally:
                self.msg_queue.task_done()

    def _stats_loop(self) -> None:
        """Periyodik olarak edge vs cloud bant genişliği istatistiklerini yayınlar."""
        interval = max(1.0, float(self.args.stats_interval))
        last_tick = time.monotonic()

        while not self.stop_event.wait(timeout=interval):
            now_tick = time.monotonic()
            elapsed = max(now_tick - last_tick, 1e-6)
            last_tick = now_tick

            with self.stats_lock:
                raw_m_int = self.raw_msgs_interval
                raw_b_int = self.raw_bytes_interval
                feat_m_int = self.feature_msgs_interval
                feat_b_int = self.feature_bytes_interval
                raw_m_tot = self.raw_msgs_total
                raw_b_tot = self.raw_bytes_total
                feat_m_tot = self.feature_msgs_total
                feat_b_tot = self.feature_bytes_total

                self.raw_msgs_interval = 0
                self.raw_bytes_interval = 0
                self.feature_msgs_interval = 0
                self.feature_bytes_interval = 0

            raw_bps = raw_b_int / elapsed
            feat_bps = feat_b_int / elapsed
            if raw_b_int > 0:
                saving_pct = max(0.0, (1.0 - (feat_b_int / raw_b_int)) * 100.0)
            elif raw_b_tot > 0:
                saving_pct = max(0.0, (1.0 - (feat_b_tot / raw_b_tot)) * 100.0)
            else:
                saving_pct = 0.0

            stats_payload = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "interval_seconds": round(elapsed, 3),
                "raw_msgs_interval": raw_m_int,
                "raw_bytes_interval": raw_b_int,
                "feature_msgs_interval": feat_m_int,
                "feature_bytes_interval": feat_b_int,
                "raw_msgs_total": raw_m_tot,
                "raw_bytes_total": raw_b_tot,
                "feature_msgs_total": feat_m_tot,
                "feature_bytes_total": feat_b_tot,
                "raw_bytes_per_sec": round(raw_bps, 2),
                "feature_bytes_per_sec": round(feat_bps, 2),
                "raw_msg_rate": round(raw_m_int / elapsed, 2),
                "feature_msg_rate": round(feat_m_int / elapsed, 2),
                "bandwidth_saving_pct": round(saving_pct, 2),
                "buffer_size": len(self.buffer),
            }
            encoded = json.dumps(stats_payload, separators=(",", ":")).encode("utf-8")
            self.client.publish(self.args.stats_topic, payload=encoded, qos=0)

            self.logger.info(
                "İstatistik (%.1fs) | raw=%d msg (%.1f B/s) | features=%d msg (%.1f B/s) | tasarruf=%.1f%% | tampon=%d",
                elapsed,
                raw_m_int,
                raw_bps,
                feat_m_int,
                feat_bps,
                saving_pct,
                len(self.buffer),
            )

    def run(self) -> None:
        """Edge Gateway servisini başlatır ve durdurma sinyaline kadar çalıştırır."""

        def _handle_signal(signum: int, _frame: Any) -> None:
            self.logger.info("Durdurma sinyali alındı (%s); edge gateway kapatılıyor...", signum)
            self.stop_event.set()

        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)

        # Broker hazır olana kadar yeniden dene
        for attempt in range(1, 31):
            try:
                self.client.connect(self.args.broker, self.args.port, keepalive=60)
                break
            except OSError as exc:
                self.logger.warning(
                    "MQTT broker erişilemiyor (%s:%d, deneme %d/30): %s",
                    self.args.broker,
                    self.args.port,
                    attempt,
                    exc,
                )
                if self.stop_event.wait(2.0):
                    return
        else:
            raise RuntimeError(f"MQTT broker'a bağlanılamadı: {self.args.broker}:{self.args.port}")

        worker = threading.Thread(target=self._worker_loop, name="edge-worker", daemon=True)
        stats_thread = threading.Thread(target=self._stats_loop, name="edge-stats", daemon=True)
        worker.start()
        stats_thread.start()

        self.client.loop_start()
        self.logger.info(
            "Edge Gateway çalışıyor | pencere=%ds | adım=%ds | min_örnek=%d | stats=%ss",
            self.args.window_seconds,
            self.args.stride_seconds,
            self.args.min_samples,
            self.args.stats_interval,
        )

        try:
            while not self.stop_event.wait(timeout=0.5):
                pass
        finally:
            self.stop_event.set()
            worker.join(timeout=3.0)
            self.client.loop_stop()
            self.client.disconnect()
            self.logger.info(
                "Edge Gateway durdu | toplam_raw=%d (%d B) | toplam_feature=%d (%d B)",
                self.raw_msgs_total,
                self.raw_bytes_total,
                self.feature_msgs_total,
                self.feature_bytes_total,
            )


def main() -> None:
    """CLI giriş noktası."""
    parser = build_arg_parser()
    args = parser.parse_args()
    EdgeGateway(args).run()


if __name__ == "__main__":
    main()
