# Simulasi IoT Smart Home (HomeC) — sensor → broker → proses → aktuator → DB

Cara jalan (butuh pandas, numpy, scikit-learn, matplotlib; tanpa Kafka sungguhan):
```
python run_simulation.py --log broker_log.jsonl --db iot_sim.db   # ±4 detik, 1647 jam periode test
python report.py --db iot_sim.db --fig fig_simulasi.png            # ringkasan + figur
# opsi: --hours 336 (sebagian), --speed 0.2 (jeda detik/tick, untuk demo "live")
```
## Arsitektur
| Komponen | File | Peran |
|---|---|---|
| Broker kafka-like | `broker.py` | topic = log append-only, consumer group dengan offset sendiri (`send/poll/commit`), log opsional ke JSONL |
| Sensor virtual | `components.py: SensorReplay` | replay data HomeC per jam → `sensor.weather`, `sensor.meter` |
| Proses | `Processor` | prediksi gen_kw (A3) & use_kw (B2) memakai model HistGB; residual → deteksi anomali; hitung mode peak/normal/offpeak |
| Aktuator virtual | `Actuators` | baterai 5 kWh (peak shaving), relay beban tertunda, LED alert |
| Database | `DbSink` | SQLite, 1 topik = 1 tabel (`weather_raw, meter_raw, forecast, residual, alert, command, actuator_state, config`) |

Alur per tick: cuaca jam t → prediksi (lag ≤ t-1) → perintah aktuator → meter aktual jam t → residual/anomali → simpan.
Model dilatih di 80% awal; simulasi memutar 20% akhir (periode test notebook 2). Ambang peak/offpeak dari kuantil 0,8/0,3 data latih.
Ganti ke Kafka asli: tukar `Broker/Producer/Consumer` dengan kafka-python; topik dan isi pesan sama.

## Batasan
- Cuaca jam t dianggap tersedia saat prediksi (sama dengan notebook; di dunia nyata = prakiraan cuaca).
- Baterai, relay, ambang = model virtual/asumsi, bukan data HomeC. Lonjakan beban tak terprediksi sehingga puncak maksimum hampir tidak turun.
- Satu rumah, test hanya Okt–Des 2016.

## Dashboard
`python dashboard.py` lalu buka http://localhost:8000 (opsi `--port`, `--speed` detik/tick). Pause, kecepatan 0.5×–15×, reset. Chart.js disertakan lokal (`chart.umd.js`), jadi jalan offline. Data juga tersimpan ke `iot_dashboard.db`.
