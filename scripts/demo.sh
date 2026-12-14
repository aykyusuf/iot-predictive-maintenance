#!/usr/bin/env bash
# MetroPT-3 Canlı IoT Kestirimci Bakım Demo Başlatma Betiği
# Stack'i (Mosquitto, InfluxDB, Grafana, Edge, Inference) kaldırır ve
# simülatörü Arıza #2'den (2020-05-29 23:30) birkaç gün önceden başlatır.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

# Varsayılan demo parametreleri (ortam değişkenleriyle geçersiz kılınabilir):
# Arıza #2: 2020-05-29 23:30:00 - 2020-05-30 06:00:00
# 2020-05-27 00:00:00'dan (~3 gün önce) 1800x hızla (30 dk/sn) ≈ 2.4 dk sonra arızaya ulaşır.
export SIM_START="${SIM_START:-2020-05-27 00:00:00}"
export SIM_SPEED="${SIM_SPEED:-1800}"
export SIM_QOS="${SIM_QOS:-1}"

echo "================================================================"
echo " MetroPT-3 Canlı IoT Kestirimci Bakım Demo Başlatılıyor"
echo "----------------------------------------------------------------"
echo " Başlangıç veri zamanı : ${SIM_START} (Arıza #2: 2020-05-29 23:30)"
echo " Oynatma hız çarpanı   : ${SIM_SPEED}x"
echo " MQTT QoS düzeyi       : ${SIM_QOS}"
echo "================================================================"

# 1. Çekirdek stack + edge + inference + sim servislerini ayağa kaldır
docker compose --profile demo up -d --build

# 2. Grafana sağlık kontrolü
echo "Grafana servisinin hazır olması bekleniyor..."
for i in $(seq 1 30); do
  if curl -fsS http://localhost:3000/api/health >/dev/null 2>&1; then
    break
  fi
  sleep 2
done

# Yeni eklenen dashboard ve alert dosyalarını Grafana yeniden başlatmadan da yükle
curl -fsS -X POST -u "${GRAFANA_ADMIN_USER:-admin}:${GRAFANA_ADMIN_PASSWORD:-admin}" \
  http://localhost:3000/api/admin/provisioning/dashboards/reload >/dev/null 2>&1 || true
curl -fsS -X POST -u "${GRAFANA_ADMIN_USER:-admin}:${GRAFANA_ADMIN_PASSWORD:-admin}" \
  http://localhost:3000/api/admin/provisioning/alerting/reload >/dev/null 2>&1 || true

echo ""
echo "================================================================"
echo " Demo Hazır!"
echo " Grafana URL      : http://localhost:3000"
echo " Canlı Pano URL   : http://localhost:3000/d/pdm-compressor-live?refresh=5s"
echo " Giriş bilgileri  : admin / admin"
echo " InfluxDB UI      : http://localhost:8086"
echo "----------------------------------------------------------------"
echo " Canlı loglar     : docker compose --profile demo logs -f sim edge inference"
echo " Simülatörü durdur: docker compose --profile demo stop sim"
echo "================================================================"
