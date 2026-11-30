"""Fitur + pelatihan model. Fitur identik dengan Notebook 1/2 (anti-leakage: lag memakai nilai <= t-1)."""
import numpy as np, pandas as pd
from collections import deque
from sklearn.ensemble import HistGradientBoostingRegressor

WEATHER = ['temperature','humidity','visibility','apparent_temperature','pressure','wind_speed',
           'wind_bearing','cloud_cover','precip_intensity','dew_point','precip_probability']
TIME = ['hour_sin','hour_cos','doy_sin','doy_cos','dow_sin','dow_cos','is_weekend',
        'solar_elevation','is_daylight','clear_sky_proxy','cloud_x_sun']
LAG_GEN = ['gen_lag1','gen_lag2','gen_lag24','gen_roll3','gen_roll24']
LAG_USE = ['use_lag1','use_lag24','use_lag168','use_roll24']
FEAT_GEN = WEATHER + TIME + LAG_GEN      # skenario A3
FEAT_USE = WEATHER + TIME + LAG_USE      # skenario B2

def solar_elevation(ts, lat=42.36, lon=-71.06):  # rumus NOAA, sama dgn Notebook 1 (lokasi = asumsi)
    doy = ts.dayofyear; hr = ts.hour + ts.minute / 60
    g = 2*np.pi/365*(doy-1+(hr-12)/24)
    eot = 229.18*(0.000075+0.001868*np.cos(g)-0.032077*np.sin(g)-0.014615*np.cos(2*g)-0.040849*np.sin(2*g))
    decl = (0.006918-0.399912*np.cos(g)+0.070257*np.sin(g)-0.006758*np.cos(2*g)
            +0.000907*np.sin(2*g)-0.002697*np.cos(3*g)+0.00148*np.sin(3*g))
    ha = np.deg2rad((hr*60+eot+4*lon)/4-180); la = np.deg2rad(lat)
    return float(np.rad2deg(np.arcsin(np.sin(la)*np.sin(decl)+np.cos(la)*np.cos(decl)*np.cos(ha))))

def time_features(ts, cloud_cover):
    doy = ts.dayofyear; dow = ts.dayofweek; el = solar_elevation(ts)
    cs = np.sin(np.deg2rad(max(el, 0)))
    return {'hour_sin': np.sin(2*np.pi*ts.hour/24), 'hour_cos': np.cos(2*np.pi*ts.hour/24),
            'doy_sin': np.sin(2*np.pi*doy/365.25), 'doy_cos': np.cos(2*np.pi*doy/365.25),
            'dow_sin': np.sin(2*np.pi*dow/7), 'dow_cos': np.cos(2*np.pi*dow/7),
            'is_weekend': int(dow >= 5), 'solar_elevation': el, 'is_daylight': int(el > 0),
            'clear_sky_proxy': cs, 'cloud_x_sun': cs*(1-cloud_cover)}

class History:
    """Buffer ukuran 168 jam berisi pengukuran gen/use terakhir -> menghasilkan fitur lag untuk jam berikutnya."""
    def __init__(self, gen, use):
        self.g = deque(gen[-168:], maxlen=168); self.u = deque(use[-168:], maxlen=168)
    def push(self, gen, use): self.g.append(gen); self.u.append(use)
    def lags(self):
        g, u = list(self.g), list(self.u)
        return ({'gen_lag1': g[-1], 'gen_lag2': g[-2], 'gen_lag24': g[-24], 'gen_roll3': np.mean(g[-3:]), 'gen_roll24': np.mean(g[-24:])},
                {'use_lag1': u[-1], 'use_lag24': u[-24], 'use_lag168': u[-168], 'use_roll24': np.mean(u[-24:])})

def _lagged(D):
    G = D.copy()
    for n, l in [('gen_lag1',1),('gen_lag2',2),('gen_lag24',24)]: G[n] = G.gen_kw.shift(l)
    G['gen_roll3'] = G.gen_kw.shift(1).rolling(3).mean(); G['gen_roll24'] = G.gen_kw.shift(1).rolling(24).mean()
    for n, l in [('use_lag1',1),('use_lag24',24),('use_lag168',168)]: G[n] = G.use_kw.shift(l)
    G['use_roll24'] = G.use_kw.shift(1).rolling(24).mean()
    return G.dropna()

def _mk(): return HistGradientBoostingRegressor(random_state=42)

def train_models(D, dev_frac=0.8):
    """Latih di 80% awal (kronologis). Sigma residual diambil dari validasi 60->80% (model sementara), lalu refit penuh."""
    G = _lagged(D); n = int(len(G)*dev_frac); dev = G.iloc[:n]; k = int(len(dev)*0.75)
    out = {}
    for tgt, feats in [('gen_kw', FEAT_GEN), ('use_kw', FEAT_USE)]:
        tmp = _mk().fit(dev.iloc[:k][feats], dev.iloc[:k][tgt])
        res = dev.iloc[k:][tgt].values - tmp.predict(dev.iloc[k:][feats])
        out[tgt] = {'model': _mk().fit(dev[feats], dev[tgt]), 'sigma': float(res.std())}
    return out, G.index[n]      # index awal periode simulasi (data test)
