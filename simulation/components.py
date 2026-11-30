"""Komponen simulasi: Sensor -> (broker) -> Processor -> Actuator -> DbSink.
Topik: sensor.weather, sensor.meter, processed.forecast, processed.alert, control.command, actuator.state"""
import json, sqlite3, numpy as np, pandas as pd
from broker import Producer, Consumer
from model import (WEATHER, FEAT_GEN, FEAT_USE, time_features, History)

class SensorReplay:
    """Sensor virtual: memutar ulang data HomeC per jam. Per tick: cuaca jam t dulu, lalu meter (aktual) jam t."""
    def __init__(self, broker, df): self.p, self.df = Producer(broker), df
    def weather(self, i):
        ts = self.df.index[i]; r = self.df.iloc[i]
        self.p.send('sensor.weather', {'ts': str(ts), **{c: float(r[c]) for c in WEATHER}}, key='home-1')
    def meter(self, i):
        ts = self.df.index[i]; r = self.df.iloc[i]
        self.p.send('sensor.meter', {'ts': str(ts), 'use_kw': float(r.use_kw), 'gen_kw': float(r.gen_kw)}, key='home-1')

class Processor:
    """Consumer group 'processor': cuaca masuk -> prediksi gen/use jam itu (pakai lag <= t-1) -> kirim forecast + command.
    Meter aktual masuk -> hitung residual -> deteksi anomali -> update buffer lag."""
    def __init__(self, broker, models, history, peak_thr, low_thr, k_sigma=3.0):
        self.c = Consumer(broker, 'processor', ['sensor.weather', 'sensor.meter']); self.p = Producer(broker)
        self.m, self.h, self.peak, self.low, self.k = models, history, peak_thr, low_thr, k_sigma
        self.pred = {}
    def step(self):
        msgs = self.c.poll()
        for m in msgs:
            v = m.value; ts = pd.Timestamp(v['ts'])
            if m.topic == 'sensor.weather':
                tf = time_features(ts, v['cloud_cover']); lg, lu = self.h.lags()
                row = {**{c: v[c] for c in WEATHER}, **tf}
                xg = pd.DataFrame([{**row, **lg}])[FEAT_GEN]; xu = pd.DataFrame([{**row, **lu}])[FEAT_USE]
                pg = max(0.0, float(self.m['gen_kw']['model'].predict(xg)[0])); pu = max(0.0, float(self.m['use_kw']['model'].predict(xu)[0]))
                net = pu - pg; self.pred[v['ts']] = (pg, pu, tf['solar_elevation'])
                self.p.send('processed.forecast', {'ts': v['ts'], 'pred_gen_kw': pg, 'pred_use_kw': pu, 'pred_net_load_kw': net}, key='home-1')
                mode = 'peak' if net >= self.peak else ('offpeak' if net <= self.low else 'normal')
                self.p.send('control.command', {'ts': v['ts'], 'mode': mode, 'pred_net_load_kw': net, 'peak_thr': self.peak, 'mid_thr': (self.peak + self.low) / 2}, key='home-1')
            else:
                pg, pu, el = self.pred.pop(v['ts'], (np.nan, np.nan, 0))
                eg, eu = v['gen_kw'] - pg, v['use_kw'] - pu
                flags = []
                if abs(eu) > self.k * self.m['use_kw']['sigma']: flags.append(('use_spike' if eu > 0 else 'use_drop', eu))
                if abs(eg) > self.k * self.m['gen_kw']['sigma']: flags.append(('gen_deviation', eg))
                if el > 10 and pg > 0.05 and v['gen_kw'] < 0.01: flags.append(('gen_zero_daylight', eg))
                for typ, val in flags:
                    self.p.send('processed.alert', {'ts': v['ts'], 'type': typ, 'residual': float(val)}, key='home-1')
                self.p.send('processed.residual', {'ts': v['ts'], 'err_gen': float(eg), 'err_use': float(eu)}, key='home-1')
                self.h.push(v['gen_kw'], v['use_kw'])
        self.c.commit(msgs); return len(msgs)

class Actuators:
    """Aktuator virtual: baterai 5 kWh (peak shaving), relay beban tertunda (mis. mesin cuci/EV), indikator alert."""
    def __init__(self, broker, cap_kwh=5.0, max_kw=2.0, eff=0.92, soc0=0.5):
        self.c = Consumer(broker, 'actuator', ['control.command', 'processed.alert']); self.p = Producer(broker)
        self.cap, self.max_kw, self.eff, self.soc = cap_kwh, max_kw, eff, soc0 * cap_kwh
        self.relay, self.alert, self.alert_ts = 'ON', 'OK', None
    def step(self):
        msgs = self.c.poll()
        for m in msgs:
            v = m.value
            if m.topic == 'processed.alert': self.alert = 'WARN'; self.alert_ts = v['ts']; continue
            mode, bat_kw, net = v['mode'], 0.0, max(v['pred_net_load_kw'], 0)   # + = mengisi, - = menyuplai rumah
            if mode == 'peak':      # peak shaving: pangkas kelebihan di atas ambang peak
                bat_kw = -min(self.max_kw, self.soc, net - v['peak_thr']); self.relay = 'OFF'
            else:                   # isi baterai hanya selama beban grid + pengisian tetap di bawah ambang tengah
                self.relay = 'ON'; room = max(0.0, v['mid_thr'] - net)
                bat_kw = min(self.max_kw, (self.cap - self.soc) / self.eff, room)
            self.soc += bat_kw * self.eff if bat_kw > 0 else bat_kw   # rugi efisiensi saat charge
            if self.alert == 'WARN' and v['ts'] != self.alert_ts: self.alert = 'OK'   # alert dilepas jam berikutnya
            self.p.send('actuator.state', {'ts': v['ts'], 'battery_kw': bat_kw, 'battery_soc_kwh': self.soc,
                                           'relay_deferrable': self.relay, 'alert_led': self.alert}, key='home-1')
        self.c.commit(msgs); return len(msgs)

SCHEMA = {
 'sensor.weather':   ('weather_raw',  ['ts'] + WEATHER),
 'sensor.meter':     ('meter_raw',    ['ts', 'use_kw', 'gen_kw']),
 'processed.forecast': ('forecast',   ['ts', 'pred_gen_kw', 'pred_use_kw', 'pred_net_load_kw']),
 'processed.residual': ('residual',   ['ts', 'err_gen', 'err_use']),
 'processed.alert':  ('alert',        ['ts', 'type', 'residual']),
 'control.command':  ('command',      ['ts', 'mode', 'pred_net_load_kw']),
 'actuator.state':   ('actuator_state', ['ts', 'battery_kw', 'battery_soc_kwh', 'relay_deferrable', 'alert_led']),
}
class DbSink:
    """Consumer group 'db-sink': menyimpan semua topik ke SQLite (1 topik = 1 tabel)."""
    def __init__(self, broker, path):
        self.db = sqlite3.connect(path, check_same_thread=False); self.c = Consumer(broker, 'db-sink', list(SCHEMA))
        for _, (tbl, cols) in SCHEMA.items():
            self.db.execute(f'DROP TABLE IF EXISTS {tbl}'); self.db.execute(f'CREATE TABLE {tbl} ({", ".join(cols)})')
    def step(self):
        msgs = self.c.poll(5000)
        for m in msgs:
            tbl, cols = SCHEMA[m.topic]
            self.db.execute(f'INSERT INTO {tbl} VALUES ({",".join("?"*len(cols))})', [m.value[c] for c in cols])
        self.db.commit(); self.c.commit(msgs); return len(msgs)
