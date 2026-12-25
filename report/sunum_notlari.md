# IoT ile Kestirimci Bakım — Sunum Taslağı ve Canlı Demo Akışı

> **Not:** Arıza #1 öncesindeki analog sensör kaydı sabit olduğundan +113 dk gerçek erken uyarı sayılmamalıdır; güncel yorum `IoT_Proje_Raporu.pdf` içindedir.

**Süre Hedefi:** 12–15 dakika sunum + 3–4 dakika canlı demo + soru-cevap  
**Toplam Slayt:** 12 slayt  
**Hedef Kitle:** Akademik jüri / ders sunumu

---

## Slayt 1 — Başlık ve Problem Tanımı
- **Başlık:** Endüstriyel Nesnelerin İnterneti Tabanlı Kestirimci Bakım: Çoklu Makine Öğrenmesi Modelleri ve MQTT İletişim Katmanı Performans Analizi
- **Alt başlık:** MetroPT-3 Gerçek Zamanlı Kompresör İzleme, NASA C-MAPSS RUL Kıyaslaması ve Ağ Dayanıklılığı Deneyleri
- **Sunucu:** Ad Soyad
- **Konuşma notu:** Endüstriyel varlıklarda plansız duruşların maliyetini azaltmak için yalnızca makine öğrenmesi modeli eğitmek yetmez; sensörden buluta uzanan IoT iletişim hattı (MQTT QoS, bağlantı kesintisi, bant genişliği, TLS) tahmin kalitesini doğrudan etkiler. Bu projede iki katmanı tek bir uçtan uca sistemde birleştirdik.

---

## Slayt 2 — Motivasyon ve Proje Hedefleri
- **Ana noktalar:**
  1. Reaktif ve periyodik bakımdan kestirimci bakıma (PdM) geçiş.
  2. Gerçek endüstriyel zaman serisinde (MetroPT-3) etiket kıtlığı: 7 aylık veride yalnızca 4 belgelenmiş hava kaçağı arızası.
  3. IoT iletişim katmanı sorularının deneysel yanıtı:
     - Hangi MQTT QoS düzeyi (0/1/2) gecikme-güvenilirlik dengesini sağlar?
     - Tünel/hücresel bağlantı kesintileri erken uyarı süresini (lead time) nasıl etkiler?
     - Uçta (Edge/Edge+) işleme ne kadar bant genişliği tasarrufu sağlar?
- **Görsel:** 3 sütunlu hedef diyagramı (ML Doğruluğu | Canlı IoT Hattı | Ağ Dayanıklılığı).

---

## Slayt 3 — Uçtan Uca Sistem Mimarisi
- **Katmanlar (Docker Compose yığını):**
  1. **Sensör Simülatörü (`pdm-sim`):** MetroPT-3 CSV verisini parametrik hızda (`--speed`) JSON olarak `factory/metro/compressor1/raw` konusuna yayınlar.
  2. **MQTT Broker (`pdm-mosquitto`):** Eclipse Mosquitto 2.x (1883 / deneylerde 8883 TLS).
  3. **Edge Gateway (`pdm-edge`):** 10 dk genişlik / 1 dk adım (`min_samples=30`) kayan pencerelerden 43 öznitelik çıkarıp `.../features` ve 10 sn'de bir `.../stats` konularına yayınlar.
  4. **Çıkarım Servisi (`pdm-inference`):** Isolation Forest + PyTorch Dense Autoencoder + XGBoost modellerini paralel çalıştırır; ardışık k ≥ 3 pencere alarm kuralı uygular; sonuçları InfluxDB 2.x'e ve `.../alerts` konusuna yazar.
  5. **Depolama & Görselleştirme (`pdm-influxdb`, `pdm-grafana`):** Zaman serisi veritabanı ve otomatik provisioned Grafana canlı panosu + Unified Alerting kuralı.
- **Görsel:** Makaledeki Şekil 1 (Sistem Mimarisi diyagramı).

---

## Slayt 4 — Veri Setleri ve Metodoloji Kuralları
- **Ana Veri Seti — MetroPT-3 (UCI ID 791, DOI: 10.24432/C5VW3R):**
  - 1.516.948 satır, 15 sensör (7 analog + 8 dijital), 1 Şubat – 1 Eylül 2020, medyan 10 sn örnekleme (0,1 Hz).
  - 4 hava kaçağı arızası (Arıza #1–#4); toplam **252.709** kayan pencere (247.267 normal, 480 arıza öncesi [2 saat], 4.962 arıza içi).
  - 43 öznitelik: 7 analog × (ort., std, min, maks, fark) + 8 dijital aktiflik oranı.
- **İkincil Benchmark — NASA C-MAPSS FD001:**
  - 100 eğitim (80 eğitim / 20 doğrulama motoru) + 100 test motoru; 14 bilgilendirici sensör; 30 döngülük pencere; RUL üst sınırı (`cap=125`).
- **Doğrulama Kuralları:**
  - Karıştırma (shuffle) YOK.
  - Denetimsiz modeller (IF, AE) ileri-zamanlı, sızıntısız kronolojik ayrımla yalnızca Arıza #1 öncesi 93.086 normal pencereyle eğitilir (eşik = eğitim %99 yüzdeliği).
  - XGBoost: 3 sınıflı (normal / ön-arıza / arıza içi) **Leave-One-Failure-Out (LOFO)** zaman bloklu çapraz doğrulama (sınırlılık: erken arızayı test ederken sonraki blokları eğitimde görebilir, blok sınırlarında purge boşluğu yoktur).
  - Değerlendirme: Doğruluk (accuracy) yerine **olay bazlı metrikler** (arıza yakalama, erken uyarı süresi, günlük yanlış alarm).

---

## Slayt 5 — MetroPT-3 Anomali ve Erken Uyarı Sonuçları
- **Özet Tablo (`results/metrics_metropt.json`):**
  | Model | Ön-Arıza Yakalama | Toplam Olay | F1 / F2 / F3 / F4 Ön-Uyarı (dk) | Yanlış Alarm / Gün | Tüm-Arıza F1 |
  |---|---|---|---|---|---|
  | Isolation Forest | **4/4** | 4/4 | 113 / 10 / 6 / 109 | 1,326 (142 olay) | 0,4320 |
  | Dense Autoencoder | **3/4** | 4/4 | 118 / 5 / 1 / *(+175 dk geç)* | 0,813 (87 olay) | **0,5285** |
  | XGBoost (3-Sınıf LOFO) | 1/4 | 3/4 | *(+31)* / 2 / *(+2)* / **Kaçırdı** | **0,693** (119 olay) | 0,1957 |
- **Görsel:** `results/figures/metropt_anomaly_isolation_forest.png` ve `results/figures/metropt_anomaly_xgboost.png` (Arıza #4 karşılaştırması).
- **Konuşma notu:** Denetimsiz modeller tüm olayları yakalarken, denetimli XGBoost önceki 3 arızadan farklı imzaya sahip **Arıza #4'ü tamamen kaçırmıştır** (PR-AUC = 0,0072, F1 = 0,0). En önemli XGBoost öznitelikleri `DV_eletric_active_ratio` (gain: 9973,7) ve `Towers_active_ratio` (1214,0) olmuştur.

---

## Slayt 6 — NASA C-MAPSS FD001 RUL Kıyaslaması
- **Test Seti Sonuçları (`results/metrics_cmapss.json`, 100 test motoru):**
  | Model | Doğrulama RMSE | Test RMSE | Test MAE | Test NASA Skoru |
  |---|---|---|---|---|
  | **XGBoost (98 öznitelik)** | 12,75 | **13,58** | **10,31** | **265,12** |
  | LSTM (tek yönlü, 2 katman, 64 birim) | **12,50** | 14,76 | 10,90 | 340,44 |
  | 1D-CNN (3 evrişim katmanı) | 15,81 | 18,25 | 13,82 | 702,26 |
- **Görsel:** `results/figures/cmapss_pred_vs_true.png`.
- **Konuşma notu:** Özet pencere istatistikleri (ort., std, min, maks, son, fark, eğim) ile eğitilen XGBoost, hem RMSE (13,58) hem asimetrik NASA skorunda (265,12) LSTM ve 1D-CNN'i geride bırakmış; aynı zamanda uç cihazda dağıtım açısından hafif bir aday olduğunu göstermiştir.

---

## Slayt 7 — Ağ Deneyleri Tasarımı (E1–E5 ve E3-B)
- **Yalıtılmış Test Düzeneği:** İki Docker konteyneri (`pdm-exp-broker` + `NET_ADMIN` yetkili `pdm-exp-client`), tek monotonic saat (sıfır clock skew), `/proc/net/dev` gerçek tel baytı, `tc netem` + `htb`/`u32` kuyrukları.
- **Deney Matrisi:**
  - **E1 (Temiz Ağ):** QoS 0/1/2 × 10/100/1000 msg/s × ham/öznitelik (3 tekrar).
  - **E2 (Bozulmuş Ağ):** `tc netem` 0/50/200 ms gecikme × %0–%20 paket kaybı × QoS 0/1/2 (2 tekrar).
  - **E3 (Ana Deney — Bağlantı Kesintileri):** MetroPT-3 Arıza #3 12 saatlik dilim (4.359 satır, 710 pencere), **60× zaman sıkıştırma**, `keepalive=2 sn`, %0–%20 planlı tünel kesintisi (`30 sn–8 dk`), QoS 0 (`clean_session=True`) vs QoS 1 (`clean_session=False` + çevrimdışı kuyruk).
  - **E3-B (Ek Senaryo — Kaynak Kısıtlı Cihaz):** 32 mesajlık tail-drop tampon + 1.400 satır/sn (~14.000× zaman sıkıştırma) hızlandırılmış oynatma (QoS'un değil, cihaz tampon politikasının etkisi).
  - **E4 (Bant Genişliği):** Bulut (ham) vs Uç (öznitelik) vs Uç+ (alarm + saatlik özet).
  - **E5 (Güvenlik/TLS):** Port 1883 vs RSA-2048 TLS 8883 el sıkışma (20 tekrar) ve kararlı durum (3 tekrar).

---

## Slayt 8 — Ağ Performansı: E1 (Temiz) ve E2 (Bozulmuş Ağ)
- **E1 Bulguları (100 msg/s ham veri, ~304 B):**
  - Medyan gecikme (`p50`): QoS 0 = **0,63 ms**, QoS 1 = **0,72 ms**, QoS 2 = **1,26 ms** (~2×).
  - Uplink tel yükü (10 msg/s): QoS 0 = 461,9 B, QoS 1 = 534,7 B (+%15,8), QoS 2 = 740,7 B (+%60,4; 6 paket/mesaj).
- **E2 Bulguları (200 ms ± 20 ms gecikme, %20 kayıp, 20 msg/s):**
  - TCP nedeniyle tüm QoS düzeylerinde nihai teslim %100, ancak **≤1 sn SLA** çöker:
    - QoS 0: p50 = **517,6 ms**, p99 = 1.179,6 ms, SLA = **%85,8**
    - QoS 1: p50 = **399,7 ms**, p99 = 1.072,6 ms, SLA = **%92,5**
    - QoS 2: p50 = **2.079,6 ms**, p99 = 3.037,7 ms, SLA = **%9,2** (0% kayıpta bile %26,7!)
- **Görsel:** `results/figures/network/e2_netem_latency_delivery.png`.
- **Konuşma notu:** QoS 2, 4 adımlı el sıkışması nedeniyle yüksek gecikmeli ağlarda gerçek zamanlı izleme için uygun değildir; QoS 1 ise güvenilir teslimi ek gecikme cezası olmadan sunmaktadır.

---

## Slayt 9 — Bağlantı Kesintilerinin ML Tahminine Etkisi (E3 vs E3-B)
- **Ana Deney E3 (Tünel/Hücresel Kopma — 60× sıkıştırma, Arıza #3):**
  - **QoS 0:** %1 / %5 / %10 / %20 kesintide satır teslimi **%99,0 / %93,6 / %87,5 / %73,7** (1–28 kopma); geçerli pencere %79,2'ye düşer. %10 kesintide Autoencoder erken uyarıyı kaçırır (**-0,03 dk** veri zamanı, **-1,19 dk** gerçek zaman); %20'de referansa göre **10,0 dk gecikerek** arıza başlangıcından **9,03 dk sonra** (-9,03 dk ofset) alarm verir.
  - **QoS 1 (`clean_session=False`):** Tüm kesinti oranlarında **4.359/4.359 (%100)** satır ve **710/710 (%100)** pencere kurtarılır (veri-zamanında %0 bozulma).
  - **Veri-Zamanı vs Gerçek-Zamanlı İkilem:** Çevrimdışı kuyruk gerçek zamanlı alarmı kesinti süresi kadar geciktirir — Isolation Forest gerçek zamanlı erken uyarısı %10'da 5,97 → **3,98 dk**, %20'de **0,76 dk**'ya (5,20 dk gecikme) daralır.
  - **XGBoost Notu:** E3 grafiğindeki XGBoost tüm arızalarla (#3 dahil) eğitilmiş final modeldir (örneklem içi, yalnızca kayıp duyarlılığı karşılaştırması amaçlı); dürüst LOFO sonucu Arıza #3 için **-2 dk**'dır.
- **Ek Senaryo E3-B (32 Mesaj Tampon + 1.400 satır/sn [~14.000× Zaman Sıkıştırma]):**
  - QoS'un doğal özelliği değil, sınırlı bellekli cihaz tampon politikasının etkisidir: QoS 0 teslimi %20 kayıpta %12,1'e düşer, IF/AE erken uyarıyı 234,1 dk kaçırır; QoS 1 geri basınçla %100 teslim eder (aktarım 29,5 → 254,6 sn).
- **Görsel:** `results/figures/network/e3_loss_ml_impact.png`.

---

## Slayt 10 — Bant Genişliği (E4) ve TLS Güvenliği (E5)
- **E4 — Edge vs Cloud (QoS 1, sürekli 10 sn örnekleme):**
  | Mimari | Mesaj/Gün | Günlük Tel Trafiği | Tasarruf | 100 Tren / Ay |
  |---|---|---|---|---|
  | Bulut (Ham Veri) | 8.640 | 4.069,0 KB | Referans | 11,64 GB |
  | Uç (Öznitelikler) | 1.440 | 1.932,6 KB | **-%52,5** | 5,53 GB |
  | **Uç+ (Modellenmiş: Alarm + Saatlik Özet)** | **25,7\*** | **15,4 KB** | **-%99,62** | **0,044 GB (~264×)** |
  *(\*25,7 msg/gün: saatlik özet [24/gün] + P1 AE alarm oranından modellenmiştir.)*
- **E5 — TLS (Port 8883, RSA-2048):**
  - El sıkışma maliyeti yüksek: **2,28 → 48,59 ms (21,4×)** ve **519 → 6.452 B (12,4×)**.
  - Ancak **kalıcı oturumda** (100 msg/s) mesaj başına ek yük QoS 0'da **+%4,2**, QoS 1'de **+%8,8**; 1000 msg/s QoS 1 gecikme farkı **-0,016 ms**.
- **Görsel:** `results/figures/network/e4_edge_vs_cloud_bandwidth.png`.

---

## Slayt 11 — Canlı Sistem İzleme ve Grafana Panosu
- **Görsel:** `results/figures/grafana_dashboard.png` (Arıza #2 geçişi: `2020-05-29 23:30`).
- **Gösterilen paneller:**
  - Canlı Alarm Durumu (`NORMAL` → kırmızı `ANOMALİ ALARMI`) ve aktif model sayacı (`0 → 3/3`).
  - Ham kompresör sensörleri (`TP2`, `TP3`, `DV_pressure`, `Oil_temperature`, `Motor_current`).
  - 3 modelin anlık anomali skoru / eşik eğrileri (Isolation Forest, Autoencoder, XGBoost).
  - Uçtan uca gecikme (`e2e_ms`, `inference_compute_ms`) ve Edge vs Cloud bant genişliği tasarrufu (`%`).
- **Konuşma notu:** Arıza #2 başlangıcından önce denetimsiz IF (`23:20`) ve AE (`23:25`) örneklem dışı olarak ardışık k ≥ 3 alarmını üretir (canlı servisteki final XGBoost tüm arızalarla eğitildiği için örneklem içi olup yalnızca hat doğrulaması amaçlıdır; dürüst LOFO sonucu Arıza #2 için +2 dk'dır). InfluxDB `latency` ölçümünde (`n=530`, `results/live_latency.json`) `e2e_ms` p50/p95/p99 = **38,7 / 44,8 / 77,7 ms**, `edge_to_inference_ms` p50 = **18,4 ms** olarak doğrulanmıştır.

---

## Slayt 12 — Sonuç, Sınırlamalar ve Gelecek Çalışmalar
- **Önerilen Üretim Mimarisi:** Uçta öznitelik + hafif ML çıkarım (**Uç+**, modellenmiş %99,62 tasarruf), kritik alarmlarda **kalıcı oturumlu MQTT QoS 1**, **uzun ömürlü TLS (8883)** oturumu; QoS 1 kesintide kayıpsız geçmiş sağlasa da gerçek zamanlı alarmı **5,20 dk'ya kadar** geciktirebildiğinden yerel acil uyarının tren içi uçta üretilmesi.
- **Dürüst Sınırlamalar:**
  - MetroPT-3 yalnızca **4 arıza olayı** içerir (istatistiksel genelleme sınırı).
  - XGBoost LOFO katmanları erken arızayı test ederken sonraki blokları eğitimde görebilir ve blok sınırlarında *purge* boşluğu yoktur; canlı demo ve E3'teki final XGBoost örneklem içidir.
  - E3'te 60× zaman sıkıştırmada TCP RTO (~0,2–1,6 sn) ve yeniden bağlanma beklemesi ölçeklenmez; `keepalive=2 sn` seçilmiştir.
  - Fiziksel donanım yerine konteynerleştirilmiş simülasyon kullanılmıştır.
- **Gelecek Çalışmalar:**
  1. **TinyML / ESP32:** Niceleme (INT8) ile otokodlayıcı/ağaç modellerinin mikrodenetleyicide çalıştırılması.
  2. **Federe Öğrenme (Federated Learning):** Farklı tren filoları arasında ham veri paylaşmadan ortak anomali modeli eğitimi.
  3. **Zaman Serisi Temel Modelleri (TSFM):** Sıfır-atışlı (zero-shot) veya az-örnekli (few-shot) uyarlama ile etiket kıtlığının aşılması.

---

## Canlı Demo Akışı (3–4 Dakika)

### Hazırlık (Sunum Öncesi)
```bash
# Çekirdek stack'in ayakta ve sağlıklı olduğunu doğrula
docker compose ps
# Tarayıcıda Grafana sekmesini hazır tut:
# http://localhost:3000/d/pdm-compressor-live?refresh=5s  (admin / admin)
```

### Adım 1 — Simülatörü Arıza #2 Öncesinden Başlatma (0:00 – 0:30)
Sunum sırasında hızlı ve deterministik gösterim için Arıza #2 (`2020-05-29 23:30`) öncesinden 600× hızla oynatma başlatılır (~45–50 sn içinde arıza geçişi görünür):
```bash
SIM_START="2020-05-29 20:00:00" SIM_END="2020-05-30 02:00:00" SIM_SPEED=600 \
  docker compose --profile demo up -d --force-recreate sim
```
*(Alternatif: Varsayılan 3 günlük hızlı demo için `./scripts/demo.sh` çalıştırılabilir.)*

### Adım 2 — Terminalde Akış ve Alarm Günlüklerini İzleme (0:30 – 1:30)
```bash
docker compose --profile demo logs -f sim edge inference
```
- **Gösterilecekler:**
  - `pdm-sim`: 600× hızda ham satırların (`factory/metro/compressor1/raw`) yayınlanması.
  - `pdm-edge`: 10 sn'lik periyodik bant genişliği tasarruf logu (`tasarruf=%`).
  - `pdm-inference`: `2020-05-29T23:20` civarında `isolation_forest`, `23:25`'te `autoencoder` (örneklem dışı) ve örneklem içi final `xgboost` alarm tetiklemeleri (`aktif_model=3`, `e2e p50 = 38,7 ms`).

### Adım 3 — Grafana Canlı Panosunda İnceleme (1:30 – 3:00)
- `http://localhost:3000/d/pdm-compressor-live?refresh=5s` sekmesine geçilir.
- Zaman aralığı `Last 5 minutes` seçilir.
- **Vurgulanacak paneller:**
  1. Üst solda `Canlı Alarm Durumu` kartının yeşilden kırmızıya (`ANOMALİ ALARMI`) dönmesi ve `Aktif Alarm Veren Model Sayısı`nın `3`'e çıkması.
  2. Sensör grafiğinde `TP2` / `DV_pressure` düşüşü ve `Oil_temperature` yükselmesi (hava kaçağı imzası).
  3. Üç modelin skor eğrilerinin eşik çizgilerini eşzamanlı aşması.
  4. Alt panellerde uçtan uca gecikme ve Edge bant genişliği tasarruf oranı.

### Adım 4 — Temiz Kapanış (3:00 – 3:15)
```bash
docker compose --profile demo stop sim
```
*(Çekirdek servisler çalışır halde kalır; soru-cevap sırasında geçmiş InfluxDB verisi Grafana'da incelenmeye devam edilebilir.)*
