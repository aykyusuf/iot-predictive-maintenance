#!/usr/bin/env bash
# Türkçe IEEEtran makale derleme betiği (tectonic)
# Çıktı: report/main.pdf

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

if ! command -v tectonic >/dev/null 2>&1; then
  echo "HATA: 'tectonic' bulunamadı. macOS: 'brew install tectonic', Windows: 'scoop install tectonic' ile kurabilirsiniz." >&2
  exit 1
fi

echo "[build.sh] report/main.tex tectonic ile derleniyor..."
tectonic -X compile main.tex --outdir "${SCRIPT_DIR}"

if [[ -f "${SCRIPT_DIR}/main.pdf" ]]; then
  echo "[build.sh] Başarılı: ${SCRIPT_DIR}/main.pdf"
  if command -v pdfinfo >/dev/null 2>&1; then
    pdfinfo "${SCRIPT_DIR}/main.pdf" | grep -E "Pages|Page size|Title" || true
  fi
else
  echo "HATA: main.pdf üretilemedi." >&2
  exit 1
fi
