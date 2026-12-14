"""Canlı IoT kestirimci bakım servisleri (simülatör, edge gateway, inference) ortak sabitleri."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import os

# Varsayılan MQTT konu (topic) öneki ve alt konuları
DEFAULT_TOPIC_PREFIX = "factory/metro/compressor1"
DEFAULT_RAW_TOPIC = f"{DEFAULT_TOPIC_PREFIX}/raw"
DEFAULT_FEATURES_TOPIC = f"{DEFAULT_TOPIC_PREFIX}/features"
DEFAULT_STATS_TOPIC = f"{DEFAULT_TOPIC_PREFIX}/stats"
DEFAULT_ALERTS_TOPIC = f"{DEFAULT_TOPIC_PREFIX}/alerts"

DEFAULT_DEVICE_ID = "compressor1"


def parse_data_ts(value: str) -> tuple[datetime, float]:
    """Veri seti zaman damgasını DST etkisinden bağımsız (UTC tabanlı) saniyeye çevirir."""
    dt = datetime.fromisoformat(str(value).strip().replace(" ", "T"))
    if dt.tzinfo is None:
        sec = dt.replace(tzinfo=timezone.utc).timestamp()
    else:
        sec = dt.timestamp()
    return dt, sec


def format_data_ts(epoch_sec: float) -> str:
    """UTC tabanlı epoch saniyesini MetroPT-3 ISO zaman damgası metnine dönüştürür."""
    return datetime.fromtimestamp(epoch_sec, tz=timezone.utc).replace(tzinfo=None).isoformat()


def configure_logging(service_name: str, level: str | None = None) -> logging.Logger:
    """Servisler için standart biçimli Türkçe günlükleme (logging) yapılandırır."""
    lvl_name = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    lvl = getattr(logging, lvl_name, logging.INFO)
    logging.basicConfig(
        level=lvl,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    return logging.getLogger(service_name)
