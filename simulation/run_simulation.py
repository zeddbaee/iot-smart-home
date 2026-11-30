"""Jalankan: python run_simulation.py [--hours 336] [--speed 0] [--db iot_sim.db] [--log broker_log.jsonl]
Alur per tick (1 tick = 1 jam data HomeC periode test): weather -> processor -> actuator -> meter -> processor -> db."""
import argparse, time, numpy as np, pandas as pd
from broker import Broker
from model import train_models, History
from components import SensorReplay, Processor, Actuators, DbSink

ap = argparse.ArgumentParser()
ap.add_argument('--data', default='data/HomeC_model_ready_hourly.csv'); ap.add_argument('--db', default='iot_sim.db')
ap.add_argument('--hours', type=int, default=0, help='0 = seluruh periode test (~1.6 bulan)')
ap.add_argument('--speed', type=float, default=0, help='detik jeda per tick (0 = secepatnya)')
ap.add_argument('--log', default=None, help='simpan log broker ke JSONL'); a = ap.parse_args()

D = pd.read_csv(a.data, parse_dates=['datetime'], index_col='datetime')
print('[1/4] melatih model (80% data awal)...'); models, t0 = train_models(D)
i0 = D.index.get_loc(t0); n = len(D) - i0 if a.hours == 0 else min(a.hours, len(D) - i0)
dev = D.iloc[:i0]; netl = dev.use_kw - dev.gen_kw
peak, low = float(netl.quantile(0.80)), float(netl.quantile(0.30))     # ambang dari data latih saja
print(f'      simulasi mulai {t0} | {n} jam | ambang peak={peak:.2f} kW, offpeak={low:.2f} kW')

br = Broker(a.log); sensor = SensorReplay(br, D)
proc = Processor(br, models, History(dev.gen_kw.values, dev.use_kw.values), peak, low)
act = Actuators(br); sink = DbSink(br, a.db)
sink.db.execute('DROP TABLE IF EXISTS config'); sink.db.execute('CREATE TABLE config(k,v)')
sink.db.executemany('INSERT INTO config VALUES (?,?)', [('peak_thr_kw', peak), ('offpeak_thr_kw', low), ('t_start', str(t0))]); sink.db.commit()
print('[2/4] streaming...')
for k in range(n):
    i = i0 + k
    sensor.weather(i); proc.step(); act.step()      # prediksi + perintah aktuator SEBELUM nilai aktual tiba
    sensor.meter(i);   proc.step(); act.step(); sink.step()
    if a.speed: time.sleep(a.speed)
    if k % 168 == 0 or k == n - 1:
        s = br.logs['actuator.state'][-1].value
        print(f"      {D.index[i]} | bat={s['battery_soc_kwh']:.2f} kWh ({s['battery_kw']:+.2f} kW) relay={s['relay_deferrable']} led={s['alert_led']}")
print('[3/4] selesai. isi broker:', br.stats()); print('      lag consumer db-sink:', br.lag('db-sink'))
print(f'[4/4] database: {a.db}  -> jalankan: python report.py --db {a.db}')
