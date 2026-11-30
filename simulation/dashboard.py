"""Dashboard web sederhana (tanpa dependensi tambahan): python dashboard.py  -> buka http://localhost:8000
Simulasi berjalan di thread; browser polling /api/state tiap 1 detik. Tombol: pause/lanjut, kecepatan, reset."""
import json, threading, time, argparse, pandas as pd
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from broker import Broker
from model import train_models, History
from components import SensorReplay, Processor, Actuators, DbSink

ap = argparse.ArgumentParser(); ap.add_argument('--data', default='data/HomeC_model_ready_hourly.csv'); ap.add_argument('--db', default='iot_dashboard.db')
ap.add_argument('--port', type=int, default=8000); ap.add_argument('--speed', type=float, default=0.5); a = ap.parse_args()
D = pd.read_csv(a.data, parse_dates=['datetime'], index_col='datetime')
print('melatih model...'); MODELS, T0 = train_models(D); I0 = D.index.get_loc(T0); DEV = D.iloc[:I0]
NETL = DEV.use_kw - DEV.gen_kw; PEAK, LOW = float(NETL.quantile(.8)), float(NETL.quantile(.3))
CTRL = {'paused': False, 'speed': a.speed}; S = {}; LOCK = threading.Lock()

def build():
    br = Broker(); sink = DbSink(br, a.db)
    S.update(br=br, sink=sink, sensor=SensorReplay(br, D), act=Actuators(br), k=0, hist=[], alerts=[],
             proc=Processor(br, MODELS, History(DEV.gen_kw.values, DEV.use_kw.values), PEAK, LOW))
build()

def loop():
    while True:
        time.sleep(max(CTRL['speed'], 0.02))
        if CTRL['paused']: continue
        with LOCK:
            i = I0 + S['k']
            if i >= len(D): CTRL['paused'] = True; continue
            S['sensor'].weather(i); S['proc'].step(); S['act'].step(); S['sensor'].meter(i); S['proc'].step(); S['act'].step(); S['sink'].step()
            L = S['br'].logs; f, m, s, c = L['processed.forecast'][-1].value, L['sensor.meter'][-1].value, L['actuator.state'][-1].value, L['control.command'][-1].value
            net = m['use_kw'] - m['gen_kw']
            S['hist'].append({'ts': m['ts'], 'use': m['use_kw'], 'gen': m['gen_kw'], 'pred_use': f['pred_use_kw'], 'pred_gen': f['pred_gen_kw'],
                              'grid_raw': max(net, 0), 'grid': max(net + s['battery_kw'], 0), 'soc': s['battery_soc_kwh'], 'mode': c['mode']})
            S['hist'] = S['hist'][-240:]; S['state'] = s; S['k'] += 1
            S['alerts'] = [x.value for x in L['processed.alert']][::-1]   # semua alert, terbaru di atas
threading.Thread(target=loop, daemon=True).start()

class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def _j(self, o): b = json.dumps(o).encode(); self.send_response(200); self.send_header('Content-Type', 'application/json'); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        if u.path == '/api/state':
            with LOCK:
                br = S['br']; return self._j({'k': S['k'], 'total': len(D) - I0, 'hist': S['hist'], 'state': S.get('state'), 'alerts': S['alerts'], 'ctrl': CTRL,
                    'topics': br.stats(), 'lag': br.lag('db-sink'), 'thr': {'peak': PEAK, 'low': LOW}})
        if u.path == '/api/ctrl':
            if 'paused' in q: CTRL['paused'] = q['paused'][0] == '1'
            if 'speed' in q: CTRL['speed'] = float(q['speed'][0])
            if 'reset' in q:
                with LOCK: build()
            return self._j(CTRL)
        if u.path == '/chart.umd.js':
            b = open('chart.umd.js','rb').read(); self.send_response(200); self.send_header('Content-Type','application/javascript'); self.end_headers(); return self.wfile.write(b)
        b = open('dashboard.html', encoding='utf-8').read().encode()   # dibaca ulang tiap request: edit HTML cukup refresh
        self.send_response(200); self.send_header('Content-Type', 'text/html; charset=utf-8'); self.send_header('Cache-Control', 'no-store'); self.end_headers(); self.wfile.write(b)
print(f'dashboard: http://localhost:{a.port}'); ThreadingHTTPServer(('0.0.0.0', a.port), H).serve_forever()
