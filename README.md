# Endüstriyel IoT ile Kestirimci Bakım (Predictive Maintenance)

Bu proje, gerçek metro hava kompresörü zaman serisi (**MetroPT-3**) ve turbofan motor bozulma kıyaslama veri seti (**NASA C-MAPSS FD001**) üzerinde çalışan **uçtan uca konteynerleştirilmiş bir IIoT kestirimci bakım sistemi** ile **MQTT iletişim katmanı performans ve dayanıklılık deneylerini** bir araya getirir.

---

## Proje Özeti

- **Çevrimdışı Makine Öğrenmesi (P1):**
  - **MetroPT-3 (Anomali ve Erken Uyarı):** 1.516.948 ham satırdan çıkarılan 252.709 kayan pencere (10 dk genişlik, 1 dk adım, 43 öznitelik) üzerinde denetimsiz modellerde (**Isolation Forest**, **PyTorch Dense Autoencoder**) sızıntısız kronolojik ayrımla, 3 sınıflı denetimli **XGBoost**'ta ise **Leave-One-Failure-Out (LOFO)** zaman bloklarıyla olay bazlı metriklerin (arıza yakalama, erken uyarı süresi, günlük yanlış alarm) değerlendirilmesi.
  - **NASA C-MAPSS FD001 (RUL Kestirimi):** Motor bazlı ayrımla (80 eğitim / 20 doğrulama / 100 test motoru, RUL üst sınırı = 125, pencere = 30 döngü) **XGBoost**, tek yönlü **LSTM** ve **1D-CNN** modellerinin RMSE, MAE ve asimetrik NASA skoru ile karşılaştırılması.
- **Canlı IoT Hattı (P2):** MetroPT-3 verisinin parametrik hızla MQTT üzerinden yeniden oynatılması, Edge Gateway'de gerçek zamanlı kayan pencere öznitelik çıkarımı, 3 modelin paralel çıkarımı ve ardışık k ≥ 3 pencere alarm kuralı, InfluxDB 2.7'ye kayıt ve Grafana canlı izleme panosu + Unified Alerting.
- **Ağ ve İletişim Deneyleri (P3):** Yalıtılmış Docker + Linux `tc netem` test düzeneğinde temiz ağ QoS 0/1/2 (E1), bozulmuş ağ paket kaybı/gecikme (E2), gerçek tünel/hücresel bağlantı kesintilerinin ML tahminine etkisi (E3), kaynak kısıtlı cihaz tampon politikası (E3-B), Bulut vs Uç vs Uç+ bant genişliği (E4) ve TLS 8883 güvenlik ek yükü (E5).
- **Rapor ve Sunum (P4):** Ders proje raporu (`report/IoT_Proje_Raporu.pdf`), 12 slaytlık sunum notları (`report/sunum_notlari.md`) ve çevrimdışı gösterim sayfası (`demo/index.html`).

---

## Sistem Mimarisi

```mermaid
flowchart LR
    SIM["1. Sensör Simülatörü<br/>(pdm-sim)<br/>MetroPT-3 CSV, 15 sensör"]
    MQTT["2. MQTT Broker<br/>(pdm-mosquitto)<br/>Eclipse Mosquitto 2.x<br/>1883 / 8883 TLS"]
    EDGE["3. Uç Ağ Geçidi<br/>(pdm-edge)<br/>10 dk pencere / 1 dk adım<br/>43 öznitelik + istatistik"]
    INF["4. Çıkarım Servisi<br/>(pdm-inference)<br/>IF + Autoencoder + XGBoost<br/>Ardışık k≥3 alarm"]
    DB["5. Zaman Serisi VT<br/>(pdm-influxdb)<br/>InfluxDB 2.7<br/>sensors / scores / alarms / latency / network_stats"]
    GRAF["6. Görselleştirme<br/>(pdm-grafana)<br/>Canlı Pano +<br/>Unified Alerting"]

    SIM -->|"factory/metro/compressor1/raw"| MQTT
    MQTT -->|"raw"| EDGE
    EDGE -->|"features, stats"| MQTT
    MQTT -->|"features, raw (1/6), stats"| INF
    INF -.->|"alerts (tetikleme/normale dönüş)"| MQTT
    INF -->|"Yığın Yazım (200 nokta / 1 sn)"| DB
    DB -->|"Flux Sorguları (5 sn)"| GRAF
```

---

## Klasör Yapısı

```text
iot-predictive-maintenance/
├── docker-compose.yml              # Ana IIoT yığını (mosquitto, influxdb, grafana, edge, inference, sim)
├── Dockerfile                      # Python 3.12 + uv + CPU PyTorch ortak servis imajı
├── pyproject.toml                  # Python bağımlılıkları (uv)
├── .env.example                    # InfluxDB ve Grafana ortam değişkenleri şablonu
├── data/
│   ├── metropt3_failures.yaml      # UCI ID 791 resmi 4 hava kaçağı arıza aralığı
│   ├── raw/                        # İndirilen MetroPT-3 ve C-MAPSS ham verileri
│   └── processed/                  # MetroPT-3 pencere parquet önbelleği
├── src/pdm/
│   ├── config.py                   # Sabitler, yollar ve hiperparametreler
│   ├── features.py                 # Çevrimdışı ve canlı Edge ortak 43-öznitelik çıkarıcısı
│   ├── metropt_data.py             # Veri yükleme, etiketleme, LOFO zaman blokları
│   ├── metropt_models.py           # IsolationForest, Dense Autoencoder, XGBoost LOFO
│   ├── cmapss.py                   # NASA C-MAPSS FD001 XGBoost, LSTM, 1D-CNN
│   └── services/
│       ├── sensor_sim.py           # Canlı MetroPT-3 MQTT simülatörü
│       ├── edge_gateway.py         # Kayan pencere Edge Gateway + bant istatistikleri
│       └── inference_service.py    # 3'lü ML çıkarım + InfluxDB yazıcı + MQTT alarm
├── infra/
│   ├── mosquitto/mosquitto.conf    # Eclipse Mosquitto 2.x yapılandırması
│   └── grafana/provisioning/       # Otomatik datasource, canlı pano ve Unified Alerting
├── scripts/
│   ├── download_data.py            # MetroPT-3 ve C-MAPSS indirme & doğrulama
│   ├── train_all.py                # Çevrimdışı tüm ML eğitim hattı
│   └── demo.sh                     # Tek komutla canlı demo başlatıcı
├── experiments/
│   ├── docker-compose.netbench.yml # Yalıtılmış ağ test düzeneği (NET_ADMIN)
│   ├── e1_qos_clean.py             # E1: Temiz ağ QoS 0/1/2
│   ├── e2_netem_degraded.py        # E2: tc netem kayıp/gecikme
│   ├── e3_loss_prediction.py       # E3 (Ana): Tünel/hücresel bağlantı kesintileri
│   ├── e3b_buffer_constrained.py   # E3-B (Ek): 32 mesaj tampon + hızlandırılmış oynatma
│   ├── e4_edge_vs_cloud.py         # E4: Bulut vs Uç vs Uç+ bant genişliği
│   ├── e5_tls_overhead.py          # E5: TLS 8883 ek yükü
│   ├── plot_network_results.py     # Ağ deney grafikleri
│   └── run_all.sh                  # Tek komutla E1–E5 (+ isteğe bağlı --with-e3b)
├── models/                         # Eğitilmiş MetroPT-3 ve C-MAPSS model dosyaları
├── results/
│   ├── metrics_metropt.json        # MetroPT-3 değerlendirme metrikleri
│   ├── metrics_cmapss.json         # C-MAPSS FD001 değerlendirme metrikleri
│   ├── network/                    # E1–E5 & E3-B CSV sonuçları ve SUMMARY.md
│   └── figures/                    # ML, ağ ve Grafana ekran görüntüsü PNG'leri
├── docs/references.bib             # Doğrulanmış DOI kaynakçası
├── demo/                           # Çevrimdışı gösterim sayfası (index.html) ve üreticisi
└── report/
    ├── IoT_Proje_Raporu.pdf        # Ders proje raporu
    └── sunum_notlari.md            # Sunum taslağı ve canlı demo akışı
```

---

## Kurulum

### Gereksinimler
- **Python 3.12** ve **[uv](https://docs.astral.sh/uv/)**
- **Docker** ve **Docker Compose v2**
- **Windows:** `.sh` betiklerini (`scripts/demo.sh`, `experiments/run_all.sh`) Git Bash veya WSL içinden çalıştırın. Depodaki `.gitattributes` bu betiklerin LF satır sonuyla kalmasını sağlar

### Ortam Hazırlığı
```bash
# 1. Python 3.12 sanal ortamını ve bağımlılıkları kur
uv sync

# 2. Ortam değişkenlerini oluştur
cp .env.example .env
# Gerekirse .env içindeki INFLUXDB_TOKEN ve parolaları güncelleyin
```

---

## Adım Adım Çalıştırma

### 1. Veri Setlerini İndirme
MetroPT-3 (UCI ID 791, DOI: `10.24432/C5VW3R`) ve NASA C-MAPSS FD001 dosyalarını indirir ve zaman damgası/satır doğrulaması yapar:
```bash
uv run python scripts/download_data.py
```

### 2. Çevrimdışı ML Modellerini Eğitme
MetroPT-3 (Isolation Forest, Dense Autoencoder, 3 sınıflı LOFO XGBoost) ve C-MAPSS FD001 (XGBoost, LSTM, 1D-CNN) modellerini eğitir; `models/`, `results/metrics_*.json` ve `results/figures/` çıktılarını üretir:
```bash
uv run python scripts/train_all.py
```

### 3. Canlı IoT Demosunu Çalıştırma
Çekirdek yığını ve Arıza #2 (`2020-05-29 23:30`) öncesinden başlayan simülatörü ayağa kaldırır:
```bash
# Varsayılan demo (2020-05-27 00:00'dan 1800x hızla)
./scripts/demo.sh

# Alternatif: Arıza #2 geçişini ~50 sn içinde gözlemlemek için
SIM_START="2020-05-29 18:00:00" SIM_END="2020-05-30 03:00:00" SIM_SPEED=600 \
  docker compose --profile demo up -d --force-recreate sim
```
- **Grafana Canlı Pano:** `http://localhost:3000/d/pdm-compressor-live?refresh=5s` (`admin` / `admin`)
- **InfluxDB Arayüzü:** `http://localhost:8086`
- **Canlı Loglar:** `docker compose --profile demo logs -f sim edge inference`
- **Simülatörü Durdurma:** `docker compose --profile demo stop sim`

### 4. Ağ ve İletişim Deneylerini Çalıştırma (E1–E5 ve E3-B)
Ana yığına dokunmadan yalıtılmış deney konteynerlerini ayağa kaldırır, deneyleri yürütür, CSV ve grafikleri üretip temizler:
```bash
# Ana deneyler (E1–E5; E3 tünel/bağlantı kesintisi dahil)
./experiments/run_all.sh

# Ek olarak E3-B (32 mesajlık tampon + hızlandırılmış oynatma) dahil
./experiments/run_all.sh --with-e3b
```

### 5. Çevrimdışı Gösterim Sayfası
`demo/index.html` dosyası tarayıcıda çift tıklanarak açılır; kurulum ve internet gerektirmez. Kaydedilmiş Isolation Forest ve Autoencoder skorlarını yeniden oynatır (canlı MQTT hattı değildir).

---

## Ana Sonuç Tabloları

Tüm sayılar doğrudan `results/` altındaki JSON ve CSV dosyalarından alınmıştır.

### MetroPT-3 Anomali ve Erken Uyarı (`results/metrics_metropt.json`)
*Kayan pencere: 600 sn genişlik, 60 sn adım, 43 öznitelik, ardışık k ≥ 3 alarm kuralı.*

| Model | Ön-Arıza Yakalama | Toplam Olay | F1 / F2 / F3 / F4 Ofseti (dk)* | Yanlış Alarm / Gün | Tüm-Arıza F1 / PR-AUC | Ön-Arıza PR-AUC |
|---|---:|---:|---|---:|---:|---:|
| Isolation Forest | **4 / 4** | **4 / 4** | +113 / +10 / +6 / +109 | 1,326 (142) | 0,4320 / 0,2103 | 0,0079 |
| Dense Autoencoder | 3 / 4 | **4 / 4** | +118 / +5 / +1 / -175 | 0,813 (87) | **0,5285 / 0,4452** | 0,0079 |
| XGBoost (3-Sınıf LOFO) | 1 / 4 | 3 / 4 | -31 / +2 / -2 / Kaçırdı | **0,693** (119) | 0,1957 / 0,1509 | 0,0020 |

> **Uyarı süreleri hakkında:** Arıza #1 öncesinde (2020-04-17 09:20 – 04-18 00:18) bütün analog sensör kayıtları sabittir; bu nedenle IF +113 ve AE +118 dk gerçek erken uyarı sayılmamalıdır. IF için güvenilir uyarılar Arıza #2 (10 dk) ve #3 (6 dk) içindir. Ayrıntı: `report/IoT_Proje_Raporu.pdf`.

*\*Pozitif değer arıza başlangıcından önceki erken uyarı süresini (lead time), negatif değer arıza başladıktan sonraki geç tespiti gösterir.*

### NASA C-MAPSS FD001 RUL Kestirimi (`results/metrics_cmapss.json`)
*80 eğitim / 20 doğrulama / 100 test motoru, 14 sensör, pencere = 30 döngü, RUL cap = 125.*

| Model | Doğrulama RMSE | Doğrulama MAE | Test RMSE | Test MAE | Test NASA Skoru |
|---|---:|---:|---:|---:|---:|
| **XGBoost (98 öznitelik)** | 12,75 | 9,37 | **13,58** | **10,31** | **265,12** |
| LSTM (2 katman, 64 birim) | **12,50** | **8,87** | 14,76 | 10,90 | 340,44 |
| 1D-CNN | 15,81 | 11,49 | 18,25 | 13,82 | 702,26 |

### Ağ Deneyleri Özeti (`results/network/*_summary.csv`)

#### E1 (Temiz Ağ, 100 msg/s Ham) ve E2 (200 ± 20 ms Gecikme, %20 Kayıp, 20 msg/s)
| Koşul | QoS | Medyan p50 (ms) | p99 (ms) | Uplink TX (B/msg) | ≤1 sn SLA |
|---|---:|---:|---:|---:|---:|
| E1 — Temiz 100 msg/s | 0 | 0,63 | 1,60 | 463,7 | %100,0 |
| E1 — Temiz 100 msg/s | 1 | 0,72 | 1,57 | 470,2 | %100,0 |
| E1 — Temiz 100 msg/s | 2 | 1,26 | 2,74 | 610,2 | %100,0 |
| E2 — 200 ms / %20 kayıp | 0 | 517,6 | 1.179,6 | 382,2 | %85,8 |
| E2 — 200 ms / %20 kayıp | **1** | **399,7** | **1.072,6** | 438,3 | **%92,5** |
| E2 — 200 ms / %20 kayıp | 2 | 2.079,6 | 3.037,7 | 461,7 | %9,2 |

#### E3 (Ana Deney — Bağlantı Kesintileri, Arıza #3, 60× Sıkıştırma, 4.359 Satır / 710 Pencere)
| QoS | Kesinti (%) | Kopma | Satır Teslimi | Geçerli Pencere | IF Ofset (Veri / Gerçek, dk) | AE Ofset (Veri / Gerçek, dk) | XGB† (Örn. İçi) F1 |
|---:|---:|---:|---:|---:|---|---|---:|
| 0 | 0 | 0 | %100,00 | 710 (%100,0) | +5,97 / +5,97 | +0,97 / +0,97 | 0,9016 |
| 0 | 1 | 1 | %98,97 | 703 (%99,0) | +5,97 / +5,97 | +0,97 / +0,97 | 0,9016 |
| 0 | 5 | 5 | %93,58 | 668 (%94,1) | +5,97 / +5,97 | +0,97 / +0,97 | 0,8838 |
| 0 | 10 | 15 | %87,54 | 649 (%91,4) | +1,97 / +1,97 | -0,03 / -1,19 | 0,8403 |
| 0 | 20 | 28 | %73,73 | 562 (%79,2) | +5,97 / +5,97 | -9,03 / -9,03 | 0,8163 |
| 1 | 10 | 16 | %100,00 | 710 (%100,0) | +5,97 / +3,98 | +0,97 / +0,97 | 0,9016 |
| 1 | 20 | 30 | %100,00 | 710 (%100,0) | +5,97 / +0,76 | +0,97 / +0,73 | 0,9016 |

*\*Not: AE'de %20 QoS 0 kesintisinde ofset -9,03 dk'dır (arıza başlangıcından 9,03 dk sonra; +0,97 dk referansına göre 10,0 dk gecikme). †E3'teki (ve canlı Arıza #2 demosundaki) XGBoost, `models/metropt/` içinde tüm arızalarla eğitilmiş final modeldir — örneklem içi (in-sample) olup yalnızca karşılaştırma/hat doğrulaması amaçlıdır, genelleme performansı değildir (dürüst LOFO sonucu Arıza #3 için -2 dk, katman F1 = 0,0067; Arıza #2 için +2 dk).*

#### E4 (Bant Genişliği, QoS 1) ve E5 (TLS 8883)
| Mimari (E4, QoS 1) | Mesaj / Gün | MQTT Trafiği / Gün | Tel Trafiği / Gün (Tasarruf) | 100 Tren Filosu / Ay |
|---|---:|---:|---|---:|
| Bulut (Ham Veri) | 8.640 | 2.953,7 KB | 4.069,0 KB (Referans) | 11,642 GB |
| Uç (Öznitelikler) | 1.440 | 1.746,1 KB (-%40,9) | 1.932,6 KB (**-%52,5**) | 5,529 GB |
| **Uç+ (Modellenmiş: Alarm + Saatlik Özet)** | **25,7\*** | **12,1 KB (-%99,59)** | **15,4 KB (-%99,62)** | **0,044 GB (~264×)** |

*\*Uç+ günlük mesaj sayısı (25,7 msg/gün) ölçülmüş değil, saatlik özet (24 msg/gün) + P1 Autoencoder gözlenen alarm oranından (1,7 msg/gün) modellenmiştir; mesaj başına tel baytı Docker `/proc/net/dev` üzerinden ölçülmüştür.*

- **E5 (RSA-2048 TLS 8883):** El sıkışma süresi 2,28 ms → **48,59 ms (21,4×)** ve trafiği 519,4 B → **6.452,2 B (12,4×)** artar; ancak **kalıcı oturumda** (100 msg/s) mesaj başına toplam tel ek yükü QoS 0'da **+%4,2** (941,3 → 981,2 B), QoS 1'de **+%8,8** (954,2 → 1.038,2 B) düzeyinde kalır (1000 msg/s QoS 1 medyan gecikme farkı: -0,016 ms).

---

## Bilinen Sınırlamalar

1. **İstatistiksel Örneklem Boyutu ve LOFO Sınırlılığı:** MetroPT-3 veri seti 7 ayda yalnızca **4 belgelenmiş hava kaçağı arızası** içerir; modeller arası farklarda geniş belirsizlik vardır. Ayrıca denetimsiz modeller (IF, AE) ileri-zamanlı kronolojik ayrımla değerlendirilirken, XGBoost LOFO katmanları erken bir arızayı test ederken sonraki bloklardaki (gelecekteki) arızaları eğitimde görebilmekte ve blok sınırlarında kayan pencere örtüşmesini temizleyen bir *purge* boşluğu uygulanmamaktadır.
2. **E3 ve Canlı Demoda Örneklem İçi XGBoost:** `models/metropt/xgboost_classifier.joblib` tüm arızalarla (#2 ve #3 dahil) eğitilmiş final model olduğundan, E3 ve canlı Arıza #2 demosundaki XGBoost çıktıları örneklem içi (in-sample) olup genelleme performansı olarak yorumlanmamalıdır (dürüst genelleme için `results/metrics_metropt.json` LOFO OOF sonuçları geçerlidir).
3. **Zaman Sıkıştırma ve Keepalive Ölçekleme (E3):** E3'te 60× zaman sıkıştırması kullanılırken Linux TCP RTO (~0,2–1,6 sn) ve Paho yeniden bağlanma beklemesi (~1–2 duvar-sn) ölçeklenmez; bu süre veri zamanında ~1–2 dk ek çevrimdışı pencereye dönüşür. Ayrıca 5–8 dk kesintilerde gerçek keepalive zaman aşımı gözlemek için `keepalive=2 sn` (120 sn veri zamanı eşdeğeri) seçilmiştir.
4. **E3-B Senaryosunun Yorumu:** E3-B'de gözlenen yüksek QoS 0 kaybı (%87,9'a kadar) MQTT QoS'un TCP üzerindeki doğal davranışı değil, 32 mesajlık sınırlı cihaz tampon politikası ile 1.400 satır/sn (~14.000× zaman sıkıştırma) hızlandırılmış oynatmanın birleşik etkisidir.
5. **E2 Hipotezi:** Yüksek paket kaybında QoS 1'in QoS 0'dan daha düşük medyan gecikme vermesi için önerilen PUBACK / TCP Fast Retransmit açıklaması paket düzeyinde `tcpdump` ile doğrulanmamış bir hipotezdir.
6. **Simülasyon Ortamı:** Tüm canlı akış ve ağ deneyleri fiziksel gömülü donanım (ESP32/PLC) yerine tek bir makinede Docker Desktop Linux VM üzerinde yürütülmüştür; yerel geliştirme broker'ında `allow_anonymous true` yalnızca demo amaçlı açıktır (üretimde TLS + kimlik doğrulama zorunludur).
