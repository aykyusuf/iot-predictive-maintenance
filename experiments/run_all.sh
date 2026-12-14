#!/usr/bin/env bash
# P3 Ağ Deneyleri (E1–E5 + isteğe bağlı E3-B) Tek Komutla Yeniden Çalıştırma Betiği
# Kullanım:
#   ./experiments/run_all.sh             # Ana E1–E5 deneyleri (E3 bağlantı kesintisi dahil)
#   ./experiments/run_all.sh --with-e3b  # Ek olarak E3-B (32 mesaj tampon + hızlandırılmış oynatma)
#
# Bu betik:
# 1. TLS sertifikalarını (yoksa) üretir.
# 2. Yalıtılmış deney konteynerlerini (`pdm-exp-broker`, `pdm-exp-client`) ayağa kaldırır.
# 3. E1, E2, E3 (bağlantı kesintileri), [isteğe bağlı E3-B], E4 ve E5 deneylerini yürütür.
# 4. Host ortamında (uv venv) Türkçe grafikleri üretir.
# 5. Çıkışta (hata olsa bile) deney konteynerlerini kaldırır; ana stack'e dokunmaz.

set -euo pipefail

WITH_E3B=0
for arg in "$@"; do
  case "${arg}" in
    --with-e3b) WITH_E3B=1 ;;
    *)
      echo "Bilinmeyen argüman: ${arg}" >&2
      echo "Kullanım: $0 [--with-e3b]" >&2
      exit 1
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
COMPOSE_FILE="${SCRIPT_DIR}/docker-compose.netbench.yml"

cleanup() {
  echo ""
  echo "[run_all] Deney konteynerleri ve netem kuralları temizleniyor..."
  docker exec pdm-exp-client tc qdisc del dev eth0 root >/dev/null 2>&1 || true
  docker compose -f "${COMPOSE_FILE}" down -v --remove-orphans >/dev/null 2>&1 || true
  echo "[run_all] Deney ortamı kaldırıldı. Ana stack durumu:"
  docker compose -f "${PROJECT_ROOT}/docker-compose.yml" ps
}
trap cleanup EXIT

cd "${PROJECT_ROOT}"

echo "============================================================"
echo "  P3 Ağ Deneyleri (E1–E5) Başlıyor"
echo "============================================================"

# 1) TLS sertifikaları
bash "${SCRIPT_DIR}/gen_certs.sh"

# 2) Yalıtılmış deney ortamını başlat
docker compose -f "${COMPOSE_FILE}" up -d --build

# 3) E1 — Temiz ağ QoS 0/1/2 (3 tekrar)
echo ""
echo ">>> [1/5] Deney E1 (Temiz Ağ QoS 0/1/2)..."
docker exec pdm-exp-client python /app/experiments/e1_qos_clean.py --repeats 3

# 4) E2 — Bozulmuş ağ netem kayıp + gecikme (2 tekrar)
echo ""
echo ">>> [2/5] Deney E2 (Netem Paket Kaybı ve Gecikme)..."
docker exec pdm-exp-client python /app/experiments/e2_netem_degraded.py --repeats 2

# 5) Ana E3 — Bağlantı kesintilerinin (tünel/hücresel kopma) MetroPT-3 Arıza #3 tahminine etkisi
echo ""
echo ">>> [3/5] Deney E3 (Bağlantı Kesintileri — QoS 0 vs QoS 1, 60x sıkıştırma)..."
docker exec pdm-exp-client python /app/experiments/e3_loss_prediction.py

# 5b) İsteğe bağlı E3-B — Kaynak kısıtlı cihaz (32 mesaj tampon) + hızlandırılmış oynatma
if [[ "${WITH_E3B}" -eq 1 ]]; then
  echo ""
  echo ">>> [3b/5] Deney E3-B (Kaynak Kısıtlı Cihaz — 32 Mesaj Tampon)..."
  docker exec pdm-exp-client python /app/experiments/e3b_buffer_constrained.py
fi

# 6) E4 — Edge vs Cloud bant genişliği
echo ""
echo ">>> [4/5] Deney E4 (Edge vs Cloud Bant Genişliği)..."
docker exec pdm-exp-client python /app/experiments/e4_edge_vs_cloud.py

# 7) E5 — TLS (8883) açık/kapalı ek yükü
echo ""
echo ">>> [5/5] Deney E5 (TLS 8883 Ek Yük Analizi)..."
docker exec pdm-exp-client python /app/experiments/e5_tls_overhead.py --repeats 3

# 8) Türkçe grafikleri üret (E1–E5 + E3-B)
echo ""
echo ">>> Grafikler üretiliyor (results/figures/network/)..."
uv run python "${SCRIPT_DIR}/plot_network_results.py"

echo ""
echo "============================================================"
echo "  P3 Ağ Deneyleri Tamamlandı!"
echo "  CSV sonuçları : results/network/"
echo "  Grafikler     : results/figures/network/"
echo "============================================================"
