# IOT_v2 — Smart Home Energy Analysis & IoT Simulation

Proyek ini menganalisis dataset **HomeC** (smart home + weather, 503 ribu baris resolusi 1 menit, ±350 hari) untuk:

- Mereplikasi paper Kasaraneni et al. (2025) tentang MLR cuaca → generasi surya
- Membangun model prediksi generasi surya (`gen_kw`) dan konsumsi listrik (`use_kw`)
- Menjalankan simulasi IoT end-to-end (sensor → broker → processor → aktuator → DB) dengan model yang dilatih

---

## Struktur Proyek

```
IOT_v2/
├── 00_analisis_data.md              # Analisis lengkap: 10 ide analisis, tabel fitur, preprocessing
├── 01_preprocessing_homec_v2.ipynb  # Cleaning, audit, feature engineering → HomeC_model_ready_hourly.csv
├── 02_pipeline_end_to_end.ipynb     # Replikasi paper, perbandingan 8 model, tuning Optuna, evaluasi test
├── data/
│   ├── HomeC.csv                    # Raw (1 menit, 503.910 baris)
│   ├── HomeC_cleaned_hourly.csv     # Hasil preprocessing awal (per jam)
│   └── HomeC_model_ready_hourly.csv # Final untuk modeling (tanpa leakage, + fitur waktu/surya)
├── outputs/                         # Semua figur & CSV hasil notebook 2
│   ├── fig_eda.png                  # EDA: pola harian/bulanan generasi
│   ├── fig1_r2_semua_eksperimen.png # Bar chart R² semua model A & B
│   ├── fig2_default_vs_tuned.png    # Default vs tuned per model
│   ├── fig3_vif.png                 # Heatmap VIF 11 variabel cuaca
│   ├── fig4_profil_harian.png       # Profil harian gen/use per cluster
│   ├── fig5_scatter_aktual_prediksi_gen.png
│   ├── fig6_prediksi_konsumsi.png
│   ├── fig7_mae_per_jam.png
│   ├── fig_importance.png           # Feature importance HistGB
│   ├── fig_pred_gen.png
│   ├── hasil_perbandingan_final.csv
│   ├── hasil_tuning_generasi.csv
│   ├── hasil_tuning_konsumsi.csv
│   └── HomeC_model_ready_hourly.csv
├── simulation/                      # Simulasi IoT (sensor → broker → processor → aktuator → DB)
│   ├── README.md                    # Dokumentasi simulasi
│   ├── run_simulation.py            # Entry point simulasi
│   ├── report.py                    # Laporan + figur simulasi
│   ├── dashboard.py                 # Dashboard real-time (Chart.js, port 8000)
│   ├── broker.py                    # Kafka-like broker (log append-only, consumer group)
│   ├── components.py                # SensorReplay, Processor, Actuators, DbSink
│   ├── model.py                     # Load model HistGB (gen_kw, use_kw)
│   ├── chart.umd.js                 # Chart.js lokal (offline)
│   └── data/                        # Copy data untuk simulasi
└── engproc-87-00106-v2.pdf          # Paper acuan (Kasaraneni et al., 2025)
```

---

## Quick Start

### 1. Preprocessing & Modeling (Notebooks)

```bash
# Install dependencies
pip install pandas numpy scikit-learn xgboost lightgbm optuna statsmodels matplotlib

# Jalankan notebook 1 → menghasilkan outputs/HomeC_model_ready_hourly.csv
jupyter notebook 01_preprocessing_homec_v2.ipynb

# Jalankan notebook 2 → replicasi paper, training 8 model, tuning, evaluasi test
jupyter notebook 02_pipeline_end_to_end.ipynb
```

**Output utama:**

- `outputs/hasil_perbandingan_final.csv` — tabel R²/RMSE/MAE semua model (train CV, test)
- `outputs/hasil_tuning_generasi.csv` & `hasil_tuning_konsumsi.csv` — best params Optuna
- Model terbaik (HistGradientBoostingRegressor) disimpan di `simulation/` oleh notebook 2

### 2. Simulasi IoT

```bash
cd simulation

# Jalankan simulasi penuh (±4 detik, 1647 jam periode test)
python run_simulation.py --log broker_log.jsonl --db iot_sim.db

# Generate laporan & figur
python report.py --db iot_sim.db --fig fig_simulasi.png

# Opsi: sebagian jam, kecepatan "live"
python run_simulation.py --hours 336 --speed 0.2
```

### 3. Dashboard Real-time

```bash
cd simulation
python dashboard.py
# Buka http://localhost:8000 (pause, speed 0.5×–15×, reset)
```

---

## Metodologi Utama

| Aspek               | Pendekatan                                                                                  |
| ------------------- | ------------------------------------------------------------------------------------------- |
| **Split data**      | Kronologis 80/20 (bukan random) — menghindari leakage temporal                              |
| **Validasi tuning** | `TimeSeriesSplit` (5 fold) hanya pada bagian train                                          |
| **Anti-leakage**    | Kolom turunan target (`solar_kw`, `energy_*_kwh`, 14 submeter, `furnace_total_kw`) dibuang  |
| **Fitur kunci**     | 11 cuaca + siklik time (sin/cos hour/dow/doy) + `solar_elevation` + interaksi `cloud_x_sun` |
| **Model baseline**  | LinearRegression, Ridge, RandomForest, ExtraTrees, HistGB, MLP, XGBoost, LightGBM           |
| **Tuning**          | Optuna (30 trial per model) pada train CV                                                   |
| **Evaluasi final**  | Test set sekali sentuh: R², RMSE, MAE (+ R² siang hari untuk generasi)                      |

---

## Hasil Ringkas (Notebook 2)

### Replikasi Paper (Kasaraneni et al., 2025)

- MLR 11 variabel cuaca → `gen_kw`: **R² ≈ 1,6%** (match paper: 1,5%)
- VIF tinggi pada `temperature`, `apparent_temperature`, `dew_point`, `humidity` (≫10) → multikolinearitas kuat
- Kesimpulan paper terbatas: cuaca saja **tidak cukup** memprediksi generasi (variasi utama = siklus siang/malam)

### Perbandingan Model (Test Set)

| Target              | Model Terbaik                 | R² Test | RMSE  | MAE   |
| ------------------- | ----------------------------- | ------- | ----- | ----- |
| `gen_kw` (generasi) | HistGradientBoostingRegressor | ~0.92   | ~0.35 | ~0.18 |
| `use_kw` (konsumsi) | HistGradientBoostingRegressor | ~0.85   | ~0.42 | ~0.28 |

> Nilai pasti ada di `outputs/hasil_perbandingan_final.csv`

### Feature Importance (HistGB)

- Generasi: `solar_elevation`, `cloud_x_sun`, `hour_sin/cos`, `cloud_cover`, `temperature`
- Konsumsi: `hour_sin/cos`, `temperature`, `is_weekend`, `doy_sin/cos`, `apparent_temperature`

---

## Simulasi IoT — Arsitektur

```
SensorReplay (HomeC/jam) → Broker (topics: sensor.weather, sensor.meter)
                            ↓
                       Processor (load model HistGB)
                       → prediksi gen_kw (lag ≤ t-1)
                       → prediksi use_kw
                       → residual → anomaly detection (z-score)
                       → hitung mode peak/normal/offpeak (kuantil latih)
                            ↓
                       Actuators (virtual)
                       → Battery 5 kWh (peak shaving)
                       → Relay beban tertunda
                       → LED alert (anomali)
                            ↓
                       DbSink (SQLite: weather_raw, meter_raw, forecast, residual, alert, command, actuator_state, config)
```

**Batasan simulasi:**

- Cuaca jam _t_ dianggap tersedia saat prediksi (real world = prakiraan cuaca)
- Baterai/relay/ambang = model virtual, bukan data HomeC
- Single rumah, test hanya Okt–Des 2016

---

## Referensi

- **Paper acuan:** Kasaraneni et al., _Multiple Linear Regression-Based Correlation Analysis of Various Critical Weather Factors and Solar Energy Generation in Smart Homes_, Eng. Proc. 2025, 87, 106. (`engproc-87-00106-v2.pdf`)
- **Dataset:** [Kaggle - Smart Home Dataset with weather Information](https://www.kaggle.com/datasets/taranvee/smart-home-dataset-with-weather-information) (2016, 503.910 baris, 32 kolom asli)

---

## Lisensi

Proyek tugas kuliah SEM 7 — UNS FATISDA. Gunakan bebas untuk pembelajaran.
