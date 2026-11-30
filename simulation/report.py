"""Ringkasan hasil simulasi dari SQLite + figur untuk paper."""
import argparse, sqlite3, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error
ap = argparse.ArgumentParser(); ap.add_argument('--db', default='iot_sim.db'); ap.add_argument('--fig', default='fig_simulasi.png'); a = ap.parse_args()
q = lambda s: pd.read_sql(s, sqlite3.connect(a.db), parse_dates=['ts'])
df = q('''SELECT m.ts, m.use_kw, m.gen_kw, f.pred_use_kw, f.pred_gen_kw, f.pred_net_load_kw, c.mode,
                 s.battery_kw, s.battery_soc_kwh, s.relay_deferrable, s.alert_led
          FROM meter_raw m JOIN forecast f USING(ts) JOIN command c USING(ts) JOIN actuator_state s USING(ts) ORDER BY m.ts''').set_index('ts')
al = q('SELECT * FROM alert')
cfg = dict(pd.read_sql('SELECT * FROM config', sqlite3.connect(a.db)).values); PK = float(cfg['peak_thr_kw'])
df['net'] = df.use_kw - df.gen_kw; df['grid'] = (df.net + df.battery_kw).clip(lower=0); df['export'] = (-(df.net + df.battery_kw)).clip(lower=0)
S = {'jam_simulasi': len(df), 'R2_gen (streaming)': r2_score(df.gen_kw, df.pred_gen_kw), 'MAE_gen_kW': mean_absolute_error(df.gen_kw, df.pred_gen_kw),
     'R2_use (streaming)': r2_score(df.use_kw, df.pred_use_kw), 'MAE_use_kW': mean_absolute_error(df.use_kw, df.pred_use_kw),
     'jam_mode_peak': int((df['mode']=='peak').sum()), 'jam_mode_offpeak': int((df['mode']=='offpeak').sum()),
     'jam_relay_OFF': int((df.relay_deferrable=='OFF').sum()), 'jumlah_alert': len(al),
     'puncak_beban_grid_tanpa_baterai_kW': df.net.clip(lower=0).max(), 'puncak_beban_grid_dengan_baterai_kW': df.grid.max(),
     'P95_beban_grid_tanpa_baterai_kW': df.net.clip(lower=0).quantile(.95), 'P95_beban_grid_dengan_baterai_kW': df.grid.quantile(.95),
     'jam_beban_grid_di_atas_ambang_peak_tanpa_baterai': int((df.net >= PK).sum()), 'jam_beban_grid_di_atas_ambang_peak_dengan_baterai': int((df.grid >= PK).sum()),
     'energi_grid_tanpa_baterai_kWh': df.net.clip(lower=0).sum(), 'energi_grid_dengan_baterai_kWh': df.grid.sum(),
     'energi_ekspor_akibat_baterai_kWh': df['export'].sum()}
for k, v in S.items(): print(f'{k:42s}', round(v, 4) if isinstance(v, float) else v)
print('alert per tipe:', al.type.value_counts().to_dict() if len(al) else {})
df['grid'].describe().to_frame('grid_kw').T.to_csv(a.db.replace('.db', '_ringkasan_grid.csv'))
pd.Series(S).to_csv(a.db.replace('.db', '_ringkasan.csv'), header=['nilai'])

w = df.iloc[:24*10]
fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
ax[0].plot(w.index, w.use_kw, color='#444', lw=1.2, label='konsumsi aktual'); ax[0].plot(w.index, w.pred_use_kw, color='#7b5ea7', lw=1, label='prediksi (streaming)')
ax[0].plot(w.index, w.gen_kw, color='#1b9e77', lw=1.2, label='generasi aktual'); ax[0].plot(w.index, w.pred_gen_kw, color='#d98c3f', lw=1, label='prediksi gen'); ax[0].set_ylabel('kW'); ax[0].legend(ncol=4, fontsize=8)
ax[1].plot(w.index, w.net.clip(lower=0), color='#999', lw=1.2, label='beban grid tanpa baterai'); ax[1].plot(w.index, w.grid, color='#2a7ab0', lw=1.3, label='beban grid dengan baterai'); ax[1].set_ylabel('kW'); ax[1].legend(fontsize=8)
ax[2].fill_between(w.index, w.battery_soc_kwh, color='#1b9e77', alpha=.3, label='SoC baterai (kWh)'); ax[2].set_ylabel('kWh')
off = w[w.relay_deferrable == 'OFF']; ax[2].scatter(off.index, np.zeros(len(off)), marker='|', color='crimson', s=80, label='relay beban tertunda OFF')
wa = al[al.ts.isin(w.index)]; ax[2].scatter(wa.ts, np.full(len(wa), w.battery_soc_kwh.max()), marker='v', color='k', s=25, label='alert'); ax[2].legend(fontsize=8, ncol=3)
ax[0].set_title('Simulasi IoT streaming: sensor → broker → prediksi → aktuator (10 hari pertama periode test)'); plt.tight_layout(); plt.savefig(a.fig, dpi=200)
print('figur:', a.fig)
