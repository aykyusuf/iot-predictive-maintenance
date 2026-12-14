#!/usr/bin/env bash
# E5 TLS deneyi için kendi imzalı (self-signed) CA ve broker sertifikası üretir.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CERT_DIR="${SCRIPT_DIR}/certs"
mkdir -p "${CERT_DIR}"

if [[ -f "${CERT_DIR}/ca.crt" && -f "${CERT_DIR}/server.crt" && -f "${CERT_DIR}/server.key" ]]; then
  echo "[gen_certs] Mevcut sertifikalar bulundu: ${CERT_DIR}"
  exit 0
fi

echo "[gen_certs] RSA-2048 CA ve broker sertifikası oluşturuluyor..."

# 1) Kök CA anahtarı ve sertifikası
openssl req -x509 -newkey rsa:2048 -nodes -days 365 \
  -keyout "${CERT_DIR}/ca.key" \
  -out "${CERT_DIR}/ca.crt" \
  -subj "/CN=pdm-exp-ca/O=IoT-PdM-NetBench"

# 2) Broker anahtarı ve CSR
openssl req -newkey rsa:2048 -nodes \
  -keyout "${CERT_DIR}/server.key" \
  -out "${CERT_DIR}/server.csr" \
  -subj "/CN=exp-broker/O=IoT-PdM-NetBench"

# 3) SAN (Subject Alternative Name) uzantısı ile broker sertifikasını imzala
cat > "${CERT_DIR}/server_ext.cnf" <<EOF
authorityKeyIdentifier=keyid,issuer
basicConstraints=CA:FALSE
keyUsage = digitalSignature, keyEncipherment
extendedKeyUsage = serverAuth
subjectAltName = DNS:exp-broker,DNS:localhost,IP:127.0.0.1
EOF

openssl x509 -req -in "${CERT_DIR}/server.csr" \
  -CA "${CERT_DIR}/ca.crt" -CAkey "${CERT_DIR}/ca.key" -CAcreateserial \
  -out "${CERT_DIR}/server.crt" -days 365 \
  -extfile "${CERT_DIR}/server_ext.cnf"

# Mosquitto konteyneri (uid 1883) okuyabilsin
chmod 644 "${CERT_DIR}/ca.crt" "${CERT_DIR}/server.crt" "${CERT_DIR}/server.key"
rm -f "${CERT_DIR}/server.csr" "${CERT_DIR}/server_ext.cnf" "${CERT_DIR}/ca.srl"

echo "[gen_certs] Sertifikalar hazır: ${CERT_DIR}"
