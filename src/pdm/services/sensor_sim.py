"""MetroPT-3 canlı sensör simülatörü.

MetroPT-3 CSV dosyasını zaman damgası sırasıyla okuyarak parametreli hız
çarpanıyla (`--speed`) MQTT broker'a JSON satırları olarak yayınlar.
Her satırda sensör değerleri, veri zamanı (`ts`) ve gönderim anı
(`sent_at`, nanosaniye cinsinden duvar saati) yer alır.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any

import paho.mqtt.client as mqtt

from pdm.config import METROPT_CSV_PATH
from pdm.features import ALL_SENSOR_COLUMNS
from pdm.services import DEFAULT_RAW_TOPIC, configure_logging, parse_data_ts


def _parse_iso_datetime(value: str) -> datetime:
    """Kullanıcıdan veya CSV'den gelen tarih/saat metnini datetime nesnesine çevirir."""
    text = value.strip()
    if len(text) == 10:
        # Sadece tarih verildiyse (örn. 2020-05-29) gün başlangıcı olarak yorumla
        return datetime.fromisoformat(f"{text}T00:00:00")
    return datetime.fromisoformat(text.replace(" ", "T"))


def _format_csv_cutoff(dt: datetime) -> str:
    """MetroPT-3 CSV timestamp biçimine ('YYYY-MM-DD HH:MM:SS') dönüştürür."""
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def build_arg_parser() -> argparse.ArgumentParser:
    """Komut satırı argüman ayrıştırıcısını oluşturur."""
    parser = argparse.ArgumentParser(
        description="MetroPT-3 sensör verisini MQTT üzerinden canlı yeniden oynatır."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path(os.getenv("SIM_CSV_PATH", str(METROPT_CSV_PATH))),
        help="MetroPT-3 CSV dosya yolu.",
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
        "--topic",
        type=str,
        default=os.getenv("MQTT_RAW_TOPIC", DEFAULT_RAW_TOPIC),
        help="Ham sensör verisinin yayınlanacağı MQTT konusu.",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=float(os.getenv("SIM_SPEED", "600")),
        help="Hız çarpanı (örn. 600 = 10 dk veri / 1 sn; <=0 beklemesiz tam hız).",
    )
    parser.add_argument(
        "--start",
        type=str,
        default=os.getenv("SIM_START", ""),
        help="Başlangıç veri zamanı (örn. '2020-05-29' veya '2020-05-27 00:00:00').",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=os.getenv("SIM_END", ""),
        help="İsteğe bağlı bitiş veri zamanı.",
    )
    parser.add_argument(
        "--qos",
        type=int,
        choices=(0, 1, 2),
        default=int(os.getenv("SIM_QOS", "1")),
        help="MQTT QoS düzeyi (0, 1 veya 2).",
    )
    parser.add_argument(
        "--max-gap-sleep",
        type=float,
        default=float(os.getenv("SIM_MAX_GAP_SLEEP", "2.0")),
        help="Veri setindeki uzun kayıt boşluklarında en fazla beklenecek gerçek süre (sn).",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=int(os.getenv("SIM_MAX_ROWS", "0")),
        help="Yayınlanacak azami satır sayısı (0 = sınırsız).",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        default=os.getenv("SIM_LOOP", "false").lower() in ("1", "true", "yes"),
        help="Veri sonuna gelindiğinde başlangıç zamanından yeniden oynat.",
    )
    parser.add_argument(
        "--client-id",
        type=str,
        default=os.getenv("MQTT_CLIENT_ID", "pdm-sensor-sim"),
        help="MQTT istemci kimliği.",
    )
    return parser


def _connect_mqtt(broker: str, port: int, client_id: str, logger: Any) -> mqtt.Client:
    """MQTT broker'a bağlanır; geçici erişim hatalarında yeniden dener."""
    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id=client_id,
        protocol=mqtt.MQTTv311,
    )
    client.max_inflight_messages_set(200)
    client.max_queued_messages_set(5000)

    def _on_connect(_client: Any, _userdata: Any, _flags: Any, rc: Any, _props: Any) -> None:
        if rc == 0:
            logger.info("MQTT broker bağlantısı kuruldu (%s:%d).", broker, port)
        else:
            logger.warning("MQTT bağlantı yanıt kodu: %s", rc)

    client.on_connect = _on_connect

    for attempt in range(1, 31):
        try:
            client.connect(broker, port, keepalive=60)
            client.loop_start()
            return client
        except OSError as exc:
            logger.warning(
                "MQTT broker erişilemiyor (%s:%d, deneme %d/30): %s",
                broker,
                port,
                attempt,
                exc,
            )
            time.sleep(2.0)

    raise RuntimeError(f"MQTT broker'a bağlanılamadı: {broker}:{port}")


def run_simulator(args: argparse.Namespace) -> None:
    """CSV'yi zaman sırasıyla okuyup MQTT'ye yayınlayan ana döngü."""
    logger = configure_logging("sensor_sim")

    csv_path: Path = args.csv
    if not csv_path.exists():
        raise FileNotFoundError(f"MetroPT-3 CSV dosyası bulunamadı: {csv_path}")

    start_cutoff = _format_csv_cutoff(_parse_iso_datetime(args.start)) if args.start else ""
    end_cutoff = _format_csv_cutoff(_parse_iso_datetime(args.end)) if args.end else ""

    stop_requested = False

    def _handle_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        logger.info("Durdurma sinyali alındı (%s); simülatör kapatılıyor...", signum)
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    client = _connect_mqtt(args.broker, args.port, args.client_id, logger)

    logger.info(
        "Simülatör başlatılıyor | csv=%s | topic=%s | speed=%.1fx | qos=%d | start=%s | end=%s",
        csv_path,
        args.topic,
        args.speed,
        args.qos,
        start_cutoff or "(başlangıç)",
        end_cutoff or "(son)",
    )

    total_sent = 0
    total_bytes = 0
    last_log_wall = time.monotonic()
    last_log_count = 0
    last_log_bytes = 0

    try:
        while not stop_requested:
            origin_data_ts: float | None = None
            origin_wall: float | None = None
            prev_data_ts: float | None = None
            skipped_rows = 0

            with open(csv_path, "r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if stop_requested:
                        break

                    ts_raw = row["timestamp"]
                    # ISO biçimli tarih metinleri sözlük sırasıyla hızlıca süzülebilir
                    if start_cutoff and ts_raw < start_cutoff:
                        skipped_rows += 1
                        continue
                    if end_cutoff and ts_raw > end_cutoff:
                        break

                    if skipped_rows > 0 and origin_data_ts is None:
                        logger.info(
                            "Başlangıç zamanına atlandı: %d satır geçildi, ilk satır=%s",
                            skipped_rows,
                            ts_raw,
                        )

                    data_dt, data_ts = parse_data_ts(ts_raw)
                    now_wall = time.monotonic()

                    if origin_data_ts is None or origin_wall is None:
                        origin_data_ts = data_ts
                        origin_wall = now_wall
                    elif args.speed > 0:
                        # Uzun kayıt boşluklarında demoyu kilitlememek için boşluk uykusunu sınırla
                        step_data = data_ts - (prev_data_ts if prev_data_ts is not None else data_ts)
                        if step_data > 600.0 and args.max_gap_sleep > 0:
                            gap_sleep = min(step_data / args.speed, args.max_gap_sleep)
                            if gap_sleep > 0.001:
                                time.sleep(gap_sleep)
                            origin_data_ts = data_ts
                            origin_wall = time.monotonic()
                        else:
                            target_wall = origin_wall + (data_ts - origin_data_ts) / args.speed
                            sleep_sec = target_wall - now_wall
                            if sleep_sec > 0.0005:
                                time.sleep(sleep_sec)

                    prev_data_ts = data_ts

                    # JSON mesajını oluştur: sensör alanları + ts + sent_at + seq
                    payload_dict: dict[str, Any] = {
                        "ts": data_dt.isoformat(),
                        "sent_at": time.time_ns(),
                        "seq": total_sent + 1,
                    }
                    for col in ALL_SENSOR_COLUMNS:
                        payload_dict[col] = float(row[col])

                    payload_bytes = json.dumps(payload_dict, separators=(",", ":")).encode("utf-8")
                    info = client.publish(args.topic, payload=payload_bytes, qos=args.qos)
                    if info.rc != mqtt.MQTT_ERR_SUCCESS:
                        logger.warning("MQTT publish hatası (rc=%s, seq=%d)", info.rc, total_sent + 1)

                    total_sent += 1
                    total_bytes += len(payload_bytes)

                    now_log = time.monotonic()
                    if now_log - last_log_wall >= 10.0:
                        dt_wall = now_log - last_log_wall
                        msg_rate = (total_sent - last_log_count) / dt_wall
                        bps = (total_bytes - last_log_bytes) / dt_wall
                        logger.info(
                            "Gönderilen=%d | veri_zamanı=%s | hız=%.1f msg/s | bant=%.1f B/s",
                            total_sent,
                            ts_raw,
                            msg_rate,
                            bps,
                        )
                        last_log_wall = now_log
                        last_log_count = total_sent
                        last_log_bytes = total_bytes

                    if args.max_rows > 0 and total_sent >= args.max_rows:
                        stop_requested = True
                        break

            if not args.loop or stop_requested:
                break
            logger.info("Veri sonuna ulaşıldı; --loop etkin olduğu için baştan başlanıyor...")

    finally:
        # Kuyruktaki son mesajların gitmesi için kısa bekleme
        time.sleep(0.5)
        client.loop_stop()
        client.disconnect()
        logger.info(
            "Simülatör durdu | toplam_mesaj=%d | toplam_byte=%d",
            total_sent,
            total_bytes,
        )


def main() -> None:
    """CLI giriş noktası."""
    parser = build_arg_parser()
    args = parser.parse_args()
    run_simulator(args)


if __name__ == "__main__":
    main()
