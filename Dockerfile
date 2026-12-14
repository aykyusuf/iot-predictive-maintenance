# Canlı IoT Kestirimci Bakım servisleri (sim, edge, inference) için ortak imaj
# Python 3.12-slim + uv + CPU-only PyTorch wheel
FROM python:3.12-slim

# XGBoost ve scikit-learn OpenMP çalışma zamanı için libgomp1 kur
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# uv paket yöneticisini resmi imajdan kopyala
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_NO_CACHE=1

# Önce PyTorch CPU wheel'ini, ardından canlı servislerin çalışma zamanı bağımlılıklarını kur
# Not: scikit-learn, xgboost, numpy ve joblib sürümleri P1'de eğitilen modellerle uyumlu tutulur.
RUN uv pip install --system \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple \
    --index-strategy unsafe-best-match \
    "torch" \
    && uv pip install --system \
    "numpy==2.5.5" \
    "pandas==3.1.2" \
    "scikit-learn==1.10.0" \
    "xgboost==3.4.1" \
    "joblib==1.6.0" \
    "paho-mqtt>=2.0.0" \
    "influxdb-client" \
    "pyyaml"

# Uygulama kaynak kodunu kopyala (data/ ve models/ compose volume ile bağlanır)
COPY src/ /app/src/

CMD ["python", "-m", "pdm.services.edge_gateway"]
