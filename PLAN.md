# IoT ile Kestirimci Bakım — Proje Planı

## Kararlar
- Donanım yok: tam simülasyon, tek laptop (Apple M4, 8 GB Docker RAM).
- Ana veri seti: **MetroPT-3** (UCI, CC BY 4.0) — metro hava kompresörü, gerçek sensör zaman serisi, 4 hava kaçağı arızası (etiket sütunu yok, arıza aralıkları makaleden/UCI sayfasından alınır).
- İkincil benchmark: **NASA C-MAPSS FD001** — RUL tahmini (RUL cap = 125, RMSE + NASA score).
- Python 3.12 (uv venv), host'taki 3.14 kullanılmaz.
- Stack (docker compose): Mosquitto 2.x (MQTT) → Python edge gateway (pencereleme + öznitelik) → Python inference servisi → InfluxDB 2.x → Grafana (provisioned dashboard + alarm).
- Dil: rapor ve kod yorumları Türkçe.

## Fazlar
| Faz | İş | Kontrol |
|---|---|---|
| P0 | uv venv, docker compose stack, veri indirme | import check, `docker compose ps` healthy |
| P1 | Offline ML: MetroPT-3 anomali/arıza öncesi uyarı (IsolationForest, autoencoder, XGBoost) + FD001 RUL (XGBoost, LSTM, 1D-CNN) | `results/metrics_*.json` makul |
| P2 | Canlı pipeline: simulator → MQTT → gateway → model → InfluxDB → Grafana | Influx'ta nokta, Grafana panelleri |
| P3 | Ağ deneyleri: QoS 0/1/2 gecikme/throughput, netem paket kaybı/gecikme etkisi, edge vs cloud bant genişliği | CSV + grafikler |
| P4 | Türkçe IEEE rapor (pandoc/tectonic), README, demo script | PDF derleniyor |

## Metodoloji kuralları
- Zaman bazlı split, shuffle yok. Anomali modeli sadece ilk arızadan önceki normal dönemle eğitilir.
- Olay bazlı metrik: arıza yakalandı mı, kaç saat önce (lead time), günlük yanlış alarm.
- Kaynakçadaki her DOI `doi.org` üzerinden doğrulanır; doğrulanamayan kaynak girmez.
