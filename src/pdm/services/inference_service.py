"""Canlı IoT çıkarım (inference) ve alarm servisi.

MQTT üzerinden pencere özniteliklerini (`.../features`), alt örneklenen ham
sensör okumalarını (`.../raw`) ve edge istatistiklerini (`.../stats`) dinler.
`models/metropt/` altından eğitilmiş IsolationForest, PyTorch Dense Autoencoder
ve XGBoost modellerini yükleyerek her pencere için anomali skorlarını ve
ardışık `k` pencere alarm durumunu hesaplar.

Sonuçları InfluxDB 2.x'e (`sensors`, `scores`, `alarms`, `latency`,
`network_stats` measurement'ları) yazar ve alarm geçişlerini `.../alerts`
MQTT konusuna yayınlar.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import queue
import signal
import threading
import time
from typing import Any

from influxdb_client import InfluxDBClient, Point, WriteOptions, WritePrecision
import joblib
import numpy as np
import paho.mqtt.client as mqtt

from pdm.config import METROPT_ALARM_CONSECUTIVE_K, METROPT_STRIDE_SECONDS, MODELS_DIR
from pdm.features import ALL_SENSOR_COLUMNS, FEATURE_COLUMNS
from pdm.services import (
    DEFAULT_ALERTS_TOPIC,
    DEFAULT_DEVICE_ID,
    DEFAULT_FEATURES_TOPIC,
    DEFAULT_RAW_TOPIC,
    DEFAULT_STATS_TOPIC,
    configure_logging,
    parse_data_ts,
)


def _build_dense_autoencoder(input_dim: int, hidden_dims: tuple[int, int, int]) -> Any:
    """`metropt_models.build_dense_autoencoder` ile birebir aynı PyTorch mimarisi.

    Canlı çıkarım imajında `matplotlib` bağımlılığını çekmemek için hafif
    olarak burada tanımlanmıştır.
    """
    import torch
    from torch import nn

    class DenseAutoencoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            h1, h2, h3 = hidden_dims
            self.input_dim = input_dim
            self.hidden_dims = hidden_dims

            self.encoder = nn.Sequential(
                nn.Linear(input_dim, h1),
                nn.LayerNorm(h1),
                nn.SiLU(),
                nn.Linear(h1, h2),
                nn.LayerNorm(h2),
                nn.SiLU(),
                nn.Linear(h2, h3),
                nn.SiLU(),
            )
            self.decoder = nn.Sequential(
                nn.Linear(h3, h2),
                nn.LayerNorm(h2),
                nn.SiLU(),
                nn.Linear(h2, h1),
                nn.LayerNorm(h1),
                nn.SiLU(),
                nn.Linear(h1, input_dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.decoder(self.encoder(x))

    return DenseAutoencoder()


@dataclass
class AlarmUpdate:
    """Tek bir model için ardışık-k alarm değerlendirme çıktısı."""

    above: bool
    active: bool
    triggered: bool
    cleared: bool
    streak: int


class ConsecutiveAlarmTracker:
    """P1'deki `apply_consecutive_alarm` mantığının çevrimiçi (streaming) eşdeğeri."""

    def __init__(self, threshold: float, k: int = 3, max_gap_seconds: int = 120) -> None:
        self.threshold = float(threshold)
        self.k = int(k)
        self.max_gap_seconds = int(max_gap_seconds)
        self.streak = 0
        self.in_alarm = False
        self.last_data_ts: float | None = None

    def update(self, score: float, data_ts: float) -> AlarmUpdate:
        """Yeni pencere skoru ile ardışık alarm durumunu günceller."""
        prev_alarm = self.in_alarm

        # Kayıt boşluğu veya simülatör başa sarması durumunda sayacı sıfırla
        if self.last_data_ts is not None:
            gap = data_ts - self.last_data_ts
            if gap < 0 or gap > self.max_gap_seconds:
                self.streak = 0
                self.in_alarm = False
        self.last_data_ts = data_ts

        above = float(score) >= self.threshold
        if above:
            self.streak += 1
        else:
            self.streak = 0
            self.in_alarm = False

        active = self.streak >= self.k
        triggered = False
        if active and not self.in_alarm:
            triggered = True
            self.in_alarm = True

        cleared = prev_alarm and not active
        return AlarmUpdate(
            above=above,
            active=active,
            triggered=triggered,
            cleared=cleared,
            streak=self.streak,
        )


class MetroPTModelEnsemble:
    """IsolationForest, PyTorch Dense Autoencoder ve XGBoost modellerini birlikte yürütür."""

    def __init__(self, models_dir: Path, logger: Any) -> None:
        import torch

        torch.set_num_threads(1)
        self._torch = torch
        self.models_dir = models_dir

        # 1) IsolationForest
        iso_meta = json.loads((models_dir / "isolation_forest_meta.json").read_text(encoding="utf-8"))
        iso_bundle = joblib.load(models_dir / iso_meta["model_file"])
        self.iso_model = iso_bundle["model"]
        self.iso_model.n_jobs = 1  # Tek örnek tahmininde iş parçacığı yükünü önle
        self.iso_scaler = iso_bundle["scaler"]
        self.iso_threshold = float(iso_meta["threshold"])
        self.iso_features = list(iso_meta["features"])

        # 2) PyTorch Dense Autoencoder (CPU)
        ae_meta = json.loads((models_dir / "autoencoder_meta.json").read_text(encoding="utf-8"))
        ae_ckpt = torch.load(
            models_dir / ae_meta["weights_file"], map_location="cpu", weights_only=True
        )
        self.ae_model = _build_dense_autoencoder(
            int(ae_ckpt["input_dim"]),
            tuple(int(d) for d in ae_ckpt["hidden_dims"]),
        )
        self.ae_model.load_state_dict(ae_ckpt["state_dict"])
        self.ae_model.eval()
        self.ae_scaler = joblib.load(models_dir / ae_meta["scaler_file"])
        self.ae_threshold = float(ae_meta["threshold"])
        self.ae_features = list(ae_meta["features"])

        # 3) XGBoost 3-sınıflı risk sınıflandırıcısı
        xgb_meta = json.loads((models_dir / "xgboost_meta.json").read_text(encoding="utf-8"))
        self.xgb_model = joblib.load(models_dir / xgb_meta["model_file"])
        self.xgb_model.set_params(n_jobs=1)
        self.xgb_threshold = float(xgb_meta["threshold"])
        self.xgb_features = list(xgb_meta["features"])

        # Öznitelik sırası doğrulaması
        expected = list(FEATURE_COLUMNS)
        if not (self.iso_features == expected and self.ae_features == expected and self.xgb_features == expected):
            raise ValueError("Model meta verisindeki öznitelik listesi FEATURE_COLUMNS ile uyuşmuyor.")

        self.default_k = int(iso_meta.get("alarm_consecutive_k", METROPT_ALARM_CONSECUTIVE_K))
        self.stride_seconds = int(iso_meta.get("stride_seconds", METROPT_STRIDE_SECONDS))

        logger.info(
            "3 model başarıyla yüklendi (%s) | eşikler: ISO=%.5f, AE=%.4f, XGB=%.2f | k=%d",
            models_dir,
            self.iso_threshold,
            self.ae_threshold,
            self.xgb_threshold,
            self.default_k,
        )

    def predict(self, feature_dict: dict[str, float]) -> dict[str, float]:
        """Tek bir pencerenin 43 özniteliği için 3 modelin anomali skorunu hesaplar."""
        vec = np.array([[float(feature_dict[col]) for col in FEATURE_COLUMNS]], dtype=np.float32)

        # IsolationForest: -decision_function (yüksek = daha anomal)
        iso_x = self.iso_scaler.transform(vec)
        iso_score = float(-self.iso_model.decision_function(iso_x)[0])

        # Autoencoder: MSE yeniden yapılandırma hatası
        ae_x = self.ae_scaler.transform(vec).astype(np.float32)
        with self._torch.no_grad():
            t_in = self._torch.from_numpy(ae_x)
            t_rec = self.ae_model(t_in)
            ae_score = float(self._torch.mean((t_rec - t_in) ** 2).item())

        # XGBoost: P(pre_failure) + P(during_failure)
        probs = self.xgb_model.predict_proba(vec)[0]
        xgb_score = float(probs[1] + probs[2])

        return {
            "iso_score": iso_score,
            "ae_score": ae_score,
            "xgb_score": xgb_score,
        }


def build_arg_parser() -> argparse.ArgumentParser:
    """Komut satırı argüman ayrıştırıcısını oluşturur."""
    parser = argparse.ArgumentParser(
        description="MQTT pencere özniteliklerini skorlayan ve InfluxDB'ye yazan Inference servisi."
    )
    parser.add_argument("--broker", type=str, default=os.getenv("MQTT_BROKER", "localhost"))
    parser.add_argument("--port", type=int, default=int(os.getenv("MQTT_PORT", "1883")))
    parser.add_argument("--raw-topic", type=str, default=os.getenv("MQTT_RAW_TOPIC", DEFAULT_RAW_TOPIC))
    parser.add_argument(
        "--features-topic", type=str, default=os.getenv("MQTT_FEATURES_TOPIC", DEFAULT_FEATURES_TOPIC)
    )
    parser.add_argument(
        "--stats-topic", type=str, default=os.getenv("MQTT_STATS_TOPIC", DEFAULT_STATS_TOPIC)
    )
    parser.add_argument(
        "--alerts-topic", type=str, default=os.getenv("MQTT_ALERTS_TOPIC", DEFAULT_ALERTS_TOPIC)
    )
    parser.add_argument(
        "--qos",
        type=int,
        choices=(0, 1, 2),
        default=int(os.getenv("MQTT_QOS", "1")),
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path(os.getenv("MODELS_DIR", str(MODELS_DIR / "metropt"))),
        help="Eğitilmiş MetroPT-3 model dosyalarının dizini.",
    )
    parser.add_argument(
        "--influx-url",
        type=str,
        default=os.getenv("INFLUXDB_URL", "http://localhost:8086"),
        help="InfluxDB 2.x HTTP adresi.",
    )
    parser.add_argument(
        "--influx-token",
        type=str,
        default=os.getenv("INFLUXDB_TOKEN", ""),
        help="InfluxDB erişim jetonu.",
    )
    parser.add_argument(
        "--influx-org",
        type=str,
        default=os.getenv("INFLUXDB_ORG", "pdm"),
        help="InfluxDB organizasyon adı.",
    )
    parser.add_argument(
        "--influx-bucket",
        type=str,
        default=os.getenv("INFLUXDB_BUCKET", "sensors"),
        help="InfluxDB bucket adı.",
    )
    parser.add_argument(
        "--sensor-downsample",
        type=int,
        default=int(os.getenv("SENSOR_DOWNSAMPLE", "6")),
        help="Ham sensör yazım alt örnekleme oranı (her N mesajda 1 yazılır; 6 ≈ 1 veri-dk).",
    )
    parser.add_argument(
        "--alarm-k",
        type=int,
        default=int(os.getenv("ALARM_CONSECUTIVE_K", "0")),
        help="Ardışık pencere alarm eşiği (0 ise model meta verisindeki değer kullanılır).",
    )
    parser.add_argument(
        "--device-id",
        type=str,
        default=os.getenv("DEVICE_ID", DEFAULT_DEVICE_ID),
        help="InfluxDB device etiketi.",
    )
    parser.add_argument(
        "--client-id",
        type=str,
        default=os.getenv("MQTT_CLIENT_ID", "pdm-inference-service"),
        help="MQTT istemci kimliği.",
    )
    return parser


class InferenceService:
    """MQTT -> 3'lü ML çıkarım -> InfluxDB + MQTT Alarm servisi."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.logger = configure_logging("inference_service")
        self.stop_event = threading.Event()

        if not args.influx_token:
            raise ValueError("INFLUXDB_TOKEN ortam değişkeni veya --influx-token zorunludur.")

        # Modelleri yükle
        self.ensemble = MetroPTModelEnsemble(args.models_dir, self.logger)
        alarm_k = args.alarm_k if args.alarm_k > 0 else self.ensemble.default_k
        max_gap = self.ensemble.stride_seconds * 2

        self.trackers: dict[str, ConsecutiveAlarmTracker] = {
            "isolation_forest": ConsecutiveAlarmTracker(
                self.ensemble.iso_threshold, k=alarm_k, max_gap_seconds=max_gap
            ),
            "autoencoder": ConsecutiveAlarmTracker(
                self.ensemble.ae_threshold, k=alarm_k, max_gap_seconds=max_gap
            ),
            "xgboost": ConsecutiveAlarmTracker(
                self.ensemble.xgb_threshold, k=alarm_k, max_gap_seconds=max_gap
            ),
        }

        # InfluxDB istemcisi (asenkron yığın yazımı)
        self.influx_client = InfluxDBClient(
            url=args.influx_url,
            token=args.influx_token,
            org=args.influx_org,
            timeout=10_000,
        )
        self.write_api = self.influx_client.write_api(
            write_options=WriteOptions(
                batch_size=200,
                flush_interval=1_000,
                jitter_interval=0,
                retry_interval=2_000,
                max_retries=3,
            )
        )

        # Zaman damgası çakışmasını önlemek için tekdüze nanosaniye saati
        self._ts_lock = threading.Lock()
        self._last_ns = 0

        # Gelen MQTT mesajları için iş kuyruğu
        self.msg_queue: queue.Queue[tuple[str, bytes]] = queue.Queue(maxsize=25_000)
        self.raw_counter = 0
        self.windows_scored = 0
        self.alarms_triggered = 0
        self.sensors_written = 0
        self._last_log_wall = time.monotonic()

        self.client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=args.client_id,
            protocol=mqtt.MQTTv311,
        )
        self.client.max_inflight_messages_set(200)
        self.client.max_queued_messages_set(5000)
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message

    def _next_monotonic_ns(self) -> int:
        """InfluxDB'de aynı nanosaniyede nokta üzerine yazımını önler."""
        with self._ts_lock:
            now_ns = time.time_ns()
            if now_ns <= self._last_ns:
                now_ns = self._last_ns + 1
            self._last_ns = now_ns
            return now_ns

    def _on_connect(
        self, client: mqtt.Client, _userdata: Any, _flags: Any, rc: Any, _props: Any
    ) -> None:
        if rc == 0:
            subs = [
                (self.args.features_topic, self.args.qos),
                (self.args.raw_topic, 0),
                (self.args.stats_topic, 0),
            ]
            client.subscribe(subs)
            self.logger.info(
                "MQTT broker'a bağlanıldı; abonelikler: %s, %s, %s",
                self.args.features_topic,
                self.args.raw_topic,
                self.args.stats_topic,
            )
        else:
            self.logger.warning("MQTT bağlantı yanıt kodu: %s", rc)

    def _on_message(self, _client: mqtt.Client, _userdata: Any, msg: mqtt.MQTTMessage) -> None:
        try:
            self.msg_queue.put_nowait((msg.topic, msg.payload))
        except queue.Full:
            self.logger.warning("Inference mesaj kuyruğu dolu; mesaj atlandı (%s).", msg.topic)

    def _handle_raw(self, payload: dict[str, Any]) -> None:
        """Ham sensör akışını alt örnekleyerek `sensors` measurement'ına yazar."""
        self.raw_counter += 1
        step = max(1, int(self.args.sensor_downsample))
        if self.raw_counter % step != 0:
            return

        pt = Point("sensors").tag("device", self.args.device_id)
        for col in ALL_SENSOR_COLUMNS:
            val = payload.get(col)
            if val is not None:
                pt.field(col, float(val))
        if "ts" in payload:
            pt.field("data_ts", str(payload["ts"]))
        pt.time(self._next_monotonic_ns(), WritePrecision.NS)

        self.write_api.write(bucket=self.args.influx_bucket, org=self.args.influx_org, record=pt)
        self.sensors_written += 1

    def _handle_stats(self, payload: dict[str, Any]) -> None:
        """Edge gateway bant genişliği istatistiklerini `network_stats` measurement'ına yazar."""
        numeric_fields = (
            "interval_seconds",
            "raw_msgs_interval",
            "raw_bytes_interval",
            "feature_msgs_interval",
            "feature_bytes_interval",
            "raw_msgs_total",
            "raw_bytes_total",
            "feature_msgs_total",
            "feature_bytes_total",
            "raw_bytes_per_sec",
            "feature_bytes_per_sec",
            "raw_msg_rate",
            "feature_msg_rate",
            "bandwidth_saving_pct",
            "buffer_size",
        )
        pt = Point("network_stats").tag("device", self.args.device_id)
        for key in numeric_fields:
            if key in payload and payload[key] is not None:
                pt.field(key, float(payload[key]))
        pt.time(self._next_monotonic_ns(), WritePrecision.NS)
        self.write_api.write(bucket=self.args.influx_bucket, org=self.args.influx_org, record=pt)

    def _handle_features(self, payload: dict[str, Any]) -> None:
        """Pencere özniteliklerini 3 modelle skorlar, alarm ve gecikme noktalarını yazar."""
        feats = payload.get("features")
        ts_str = payload.get("ts")
        if not isinstance(feats, dict) or not ts_str:
            return

        _data_dt, data_ts = parse_data_ts(str(ts_str))
        sent_at_ns = int(payload.get("sent_at", 0))
        edge_sent_at_ns = int(payload.get("edge_sent_at", 0))
        n_samples = int(payload.get("n_samples", 0))

        # 3 model için çıkarım süresi ölçümü
        t0_ns = time.perf_counter_ns()
        scores = self.ensemble.predict(feats)
        compute_ms = (time.perf_counter_ns() - t0_ns) / 1e6
        done_wall_ns = self._next_monotonic_ns()

        # Ardışık k pencere alarm kuralını her model için güncelle
        model_map = {
            "isolation_forest": (scores["iso_score"], self.ensemble.iso_threshold),
            "autoencoder": (scores["ae_score"], self.ensemble.ae_threshold),
            "xgboost": (scores["xgb_score"], self.ensemble.xgb_threshold),
        }
        updates: dict[str, AlarmUpdate] = {}
        for m_name, (m_score, _m_thr) in model_map.items():
            updates[m_name] = self.trackers[m_name].update(m_score, data_ts)

        iso_u = updates["isolation_forest"]
        ae_u = updates["autoencoder"]
        xgb_u = updates["xgboost"]

        alarm_models_count = int(iso_u.active) + int(ae_u.active) + int(xgb_u.active)
        alarm_active = 1 if alarm_models_count > 0 else 0

        # 1) `scores` measurement'ı
        score_pt = (
            Point("scores")
            .tag("device", self.args.device_id)
            .field("iso_score", scores["iso_score"])
            .field("iso_threshold", self.ensemble.iso_threshold)
            .field("iso_ratio", scores["iso_score"] / max(abs(self.ensemble.iso_threshold), 1e-9))
            .field("iso_above", int(iso_u.above))
            .field("iso_alarm", int(iso_u.active))
            .field("ae_score", scores["ae_score"])
            .field("ae_threshold", self.ensemble.ae_threshold)
            .field("ae_ratio", scores["ae_score"] / max(abs(self.ensemble.ae_threshold), 1e-9))
            .field("ae_above", int(ae_u.above))
            .field("ae_alarm", int(ae_u.active))
            .field("xgb_score", scores["xgb_score"])
            .field("xgb_threshold", self.ensemble.xgb_threshold)
            .field("xgb_ratio", scores["xgb_score"] / max(abs(self.ensemble.xgb_threshold), 1e-9))
            .field("xgb_above", int(xgb_u.above))
            .field("xgb_alarm", int(xgb_u.active))
            .field("alarm_active", alarm_active)
            .field("alarm_models_count", alarm_models_count)
            .field("n_samples", n_samples)
            .field("data_ts", str(ts_str))
            .time(done_wall_ns, WritePrecision.NS)
        )
        records: list[Point] = [score_pt]

        # 2) `latency` measurement'ı (sent_at -> inference tamamlanma anı)
        e2e_ms = max(0.0, (done_wall_ns - sent_at_ns) / 1e6) if sent_at_ns > 0 else compute_ms
        edge_to_inf_ms = (
            max(0.0, (done_wall_ns - edge_sent_at_ns) / 1e6) if edge_sent_at_ns > 0 else compute_ms
        )
        lat_pt = (
            Point("latency")
            .tag("device", self.args.device_id)
            .tag("stage", "end_to_end")
            .field("e2e_ms", float(e2e_ms))
            .field("edge_to_inference_ms", float(edge_to_inf_ms))
            .field("inference_compute_ms", float(compute_ms))
            .field("data_ts", str(ts_str))
            .time(done_wall_ns, WritePrecision.NS)
        )
        records.append(lat_pt)

        # 3) `alarms` measurement'ı + MQTT `.../alerts` bildirimi (tetikleme ve temizleme olayları)
        for m_name, upd in updates.items():
            if not (upd.triggered or upd.cleared):
                continue

            m_score, m_thr = model_map[m_name]
            event_type = "triggered" if upd.triggered else "cleared"
            severity = "critical" if alarm_models_count >= 2 else ("warning" if upd.active else "normal")

            alarm_pt = (
                Point("alarms")
                .tag("device", self.args.device_id)
                .tag("model", m_name)
                .field("event", event_type)
                .field("severity", severity)
                .field("alarm_active", int(upd.active))
                .field("alarm_models_count", alarm_models_count)
                .field("score", float(m_score))
                .field("threshold", float(m_thr))
                .field("streak", int(upd.streak))
                .field("data_ts", str(ts_str))
                .time(self._next_monotonic_ns(), WritePrecision.NS)
            )
            records.append(alarm_pt)

            alert_msg = {
                "device": self.args.device_id,
                "model": m_name,
                "event": event_type,
                "severity": severity,
                "alarm_active": upd.active,
                "alarm_models_count": alarm_models_count,
                "score": round(float(m_score), 6),
                "threshold": round(float(m_thr), 6),
                "streak": upd.streak,
                "data_ts": str(ts_str),
                "ts": datetime.now(timezone.utc).isoformat(),
                "e2e_ms": round(float(e2e_ms), 3),
            }
            self.client.publish(
                self.args.alerts_topic,
                payload=json.dumps(alert_msg, separators=(",", ":")).encode("utf-8"),
                qos=self.args.qos,
            )

            if upd.triggered:
                self.alarms_triggered += 1
                self.logger.warning(
                    "ALARM TETİKLENDİ | model=%s | data_ts=%s | skor=%.4f >= eşik=%.4f | ardışık=%d | aktif_model=%d | e2e=%.1f ms",
                    m_name,
                    ts_str,
                    m_score,
                    m_thr,
                    upd.streak,
                    alarm_models_count,
                    e2e_ms,
                )
            else:
                self.logger.info(
                    "Alarm normale döndü | model=%s | data_ts=%s | skor=%.4f",
                    m_name,
                    ts_str,
                    m_score,
                )

        self.write_api.write(
            bucket=self.args.influx_bucket, org=self.args.influx_org, record=records
        )
        self.windows_scored += 1

        now_wall = time.monotonic()
        if now_wall - self._last_log_wall >= 10.0:
            self._last_log_wall = now_wall
            self.logger.info(
                "Durum | pencere=%d | sensör_nokta=%d | alarm_olayı=%d | son_veri=%s | "
                "ISO=%.4f AE=%.3f XGB=%.3f | e2e=%.2f ms (hesap=%.2f ms)",
                self.windows_scored,
                self.sensors_written,
                self.alarms_triggered,
                ts_str,
                scores["iso_score"],
                scores["ae_score"],
                scores["xgb_score"],
                e2e_ms,
                compute_ms,
            )

    def _worker_loop(self) -> None:
        """Kuyruktaki MQTT mesajlarını konusuna göre işleyen çalışan döngü."""
        while not self.stop_event.is_set():
            try:
                topic, payload_bytes = self.msg_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                payload = json.loads(payload_bytes.decode("utf-8"))
                if topic == self.args.features_topic:
                    self._handle_features(payload)
                elif topic == self.args.raw_topic:
                    self._handle_raw(payload)
                elif topic == self.args.stats_topic:
                    self._handle_stats(payload)
            except Exception as exc:  # pragma: no cover - canlı servis dayanıklılığı
                self.logger.exception("Mesaj işleme hatası (%s): %s", topic, exc)
            finally:
                self.msg_queue.task_done()

    def run(self) -> None:
        """Inference servisini başlatır ve durdurma sinyaline kadar yürütür."""

        def _handle_signal(signum: int, _frame: Any) -> None:
            self.logger.info("Durdurma sinyali alındı (%s); inference servisi kapatılıyor...", signum)
            self.stop_event.set()

        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)

        # InfluxDB sağlık kontrolü
        for attempt in range(1, 31):
            try:
                if self.influx_client.ping():
                    self.logger.info("InfluxDB bağlantısı doğrulandı (%s).", self.args.influx_url)
                    break
            except Exception as exc:
                self.logger.warning(
                    "InfluxDB erişilemiyor (%s, deneme %d/30): %s",
                    self.args.influx_url,
                    attempt,
                    exc,
                )
            if self.stop_event.wait(2.0):
                return

        # MQTT broker bağlantısı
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

        worker = threading.Thread(target=self._worker_loop, name="inference-worker", daemon=True)
        worker.start()
        self.client.loop_start()
        self.logger.info(
            "Inference servisi hazır | bucket=%s | sensor_downsample=1/%d",
            self.args.influx_bucket,
            self.args.sensor_downsample,
        )

        try:
            while not self.stop_event.wait(timeout=0.5):
                pass
        finally:
            self.stop_event.set()
            worker.join(timeout=3.0)
            self.client.loop_stop()
            self.client.disconnect()
            self.write_api.close()
            self.influx_client.close()
            self.logger.info(
                "Inference servisi durdu | pencere=%d | sensör_nokta=%d | alarm_olayı=%d",
                self.windows_scored,
                self.sensors_written,
                self.alarms_triggered,
            )


def main() -> None:
    """CLI giriş noktası."""
    parser = build_arg_parser()
    args = parser.parse_args()
    InferenceService(args).run()


if __name__ == "__main__":
    main()
