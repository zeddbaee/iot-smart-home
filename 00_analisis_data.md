# Analisis Data — Dataset HomeC (Smart Home + Weather)

Paper acuan: Kasaraneni et al., *Multiple Linear Regression-Based Correlation Analysis of Various Critical Weather Factors and Solar Energy Generation in Smart Homes*, Eng. Proc. 2025, 87, 106.

Dataset: HomeC (Kaggle), 503.910 baris resolusi 1 menit (±350 hari, 2016), 32 kolom asli. Versi per jam hasil preprocessing: 8.399 baris.

---

## 1. Apa saja yang bisa diambil dari dataset (tujuan / analisis)

| # | Analisis | Tujuan | Jenis |
|---|---|---|---|
| A1 | **Replikasi paper**: MLR cuaca → generasi surya + VIF + regresi polinomial | Memeriksa klaim "faktor cuaca kritis" | Regresi / diagnostik |
| A2 | **Prediksi generasi surya** (`gen_kw`) | Prakiraan produksi PV dengan fitur cuaca + waktu + posisi matahari | Regresi (ML/DL), deret waktu |
| A3 | **Prediksi konsumsi listrik** (`use_kw`) | Prakiraan beban rumah | Regresi (ML/DL), deret waktu |
| A4 | **Analisis net load / prosumer** (`gen − use`) | Berapa jam rumah surplus vs defisit, potensi ekspor/baterai | Deskriptif |
| A5 | **Hubungan cuaca–HVAC** (furnace, AC/penghangat vs suhu) | Sensitivitas beban terhadap suhu | Korelasi / regresi |
| A6 | **Pola konsumsi per perangkat** (14 submeter) | Peringkat perangkat boros, kontribusi per perangkat | Deskriptif |
| A7 | **Pola harian/musiman & weekday–weekend** | Profil beban 24 jam, efek hari kerja | Deskriptif + uji statistik |
| A8 | **Clustering profil harian** | Mengelompokkan hari (cerah/mendung, hangat/dingin) | Unsupervised |
| A9 | **Deteksi anomali** | Lonjakan beban, generasi nol di siang hari (indikasi gangguan inverter) | Unsupervised / residual |
| A10 | **Prediksi beban perangkat** (mis. furnace) | Kontrol beban terjadwal | Regresi |

Catatan penting dari audit: sinyal cuaca saja **sangat lemah** terhadap generasi (korelasi tertinggi ≈ 0,10; R² paper = 1,5%) karena variasi terbesar generasi adalah **siklus siang–malam**. Karena itu A2 hanya bermakna bila fitur waktu/posisi matahari ikut dipakai.

---

## 2. Kolom yang dibutuhkan per analisis

Kelompok kolom: **Cuaca (11)** = temperature, humidity, visibility, apparent_temperature, pressure, wind_speed, wind_bearing, cloud_cover, precip_intensity, dew_point, precip_probability. **Waktu** = datetime (→ hour, day_of_week, month, day-of-year, is_weekend). **Surya** = solar_elevation (dihitung dari waktu + koordinat).

| Analisis | Target / output | Kolom fitur | Kolom yang HARUS dikeluarkan (leakage/duplikat) |
|---|---|---|---|
| A1 Replikasi paper | `gen_kw` | 11 kolom cuaca | `solar_kw`, `energy_generated_kwh`, `net_power_kw` |
| A2 Prediksi generasi | `gen_kw` | 11 cuaca + hour_sin/cos, doy_sin/cos, solar_elevation, is_daylight, clear_sky_proxy, cloud_x_sun, (opsional) lag `gen_kw` | `solar_kw`, `energy_generated_kwh`, `net_power_kw`, `other_appliances_kw` |
| A3 Prediksi konsumsi | `use_kw` | 11 cuaca + fitur waktu + is_weekend + (opsional) lag `use_kw` | 14 kolom perangkat, `furnace_total_kw`, `submeter_sum_kw`, `net_power_kw`, `energy_consumed_kwh` (semuanya penyusun/duplikat `use_kw`) |
| A4 Net load | `net_power_kw` | `gen_kw`, `use_kw`, datetime | – |
| A5 Cuaca–HVAC | `furnace_total_kw` (atau `ac`, jika ada) | temperature, apparent_temperature, humidity, wind_speed, hour | – |
| A6 Per perangkat | kontribusi kWh | 14 kolom perangkat, `other_appliances_kw` | `use_kw` (sebagai pembanding saja) |
| A7 Pola harian/musiman | `use_kw`, `gen_kw` | datetime, hour, month, is_weekend | – |
| A8 Clustering hari | label cluster | profil 24 jam `gen_kw` + `use_kw` + rata-rata suhu/cloud_cover per hari | – |
| A9 Anomali | skor anomali | `gen_kw`, `use_kw`, `solar_elevation`, `cloud_cover`, residual model A2/A3 | – |
| A10 Beban perangkat | `furnace_*` / perangkat tertentu | temperature, hour, is_weekend, lag perangkat | kolom furnace lain bila target salah satunya |

---

## 3. Preprocessing / cleaning

Dikerjakan di notebook **`01_preprocessing_homec_v2.ipynb`**. Ringkasan masalah yang ditangani:

1. Baris terakhir korup dibuang (503.911 → 503.910).
2. `cloud_cover` berisi string `'cloudCover'` pada 58 baris → `to_numeric(errors='coerce')` + interpolasi.
3. Indeks waktu direkonstruksi 1 menit dari epoch awal; **jam bertipe UTC** (puncak generasi jam 16 UTC).
4. Kolom duplikat identik dibuang: `house_overall_kw`, `solar_kw`, `energy_consumed_kwh`, `energy_generated_kwh`.
5. Nilai negatif pada kolom `_kw` di-clip ke 0; cuaca diinterpolasi.
6. Resample ke per jam dengan `'1h'` (alias `'H'` sudah deprecated); `day` dijadikan integer.
7. Fitur waktu siklik + elevasi matahari + fitur interaksi awan–matahari.
8. Penandaan kolom leakage per target (tabel di atas).
