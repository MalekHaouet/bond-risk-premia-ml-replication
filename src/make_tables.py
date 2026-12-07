"""Manuscript tables 3 and 4 from results_econ.json. Writes tables/*.md and *.csv."""
import json, os
from paths import RES, FIG as _F, TAB as _T
W = RES + '/'

R = json.load(open(W + 'results_econ.json'))
T2 = json.load(open(W + 'results_table2.json'))
RR = json.load(open(W + 'results_restricted.json'))

KEY = ['PCA as in Ludvigson-Ng', 'Ridge', 'Gradient Boosted Tree', 'Extreme Tree',
       'NN 3 Layer (32,16,8), fwd direct', 'NN 1L Group Ensem, fwd net',
       'NN 2L Group Ensem, fwd net']
SETUPS = [('US_clean', 'US 1990-2018'), ('EA_AAA', 'Euro AAA 2016-2025'),
          ('EA_ALL', 'Euro all ratings'), ('EA_ALL_sp', 'Euro all + credit spread')]
RSET = {'US_clean': 'R_US_paper', 'EA_AAA': 'R_EA_AAA', 'EA_ALL': 'R_EA_ALL'}
RR_TAG = {'R_US_paper': 'US_paper', 'R_EA_AAA': 'EA_AAA', 'R_EA_ALL': 'EA_ALL'}

def star(p): return '***' if p < .01 else '**' if p < .05 else '*' if p < .10 else ''

def r2_of(tag, tn, m):
    if m.startswith('Cash'):
        return float('nan')
    if tag.startswith('R_'):
        j = ['xr2', 'xr3', 'xr4', 'xr5', 'xr7', 'xr10', 'xrEW'].index(tn)
        return RR[RR_TAG[tag]]['rows']['Slope only (f10 - y1)']['r2'][j] * 100
    return T2[tag][tn][m]['r2'] * 100

hdr = ['Sample', 'Target', 'Model', 'R2 oos %', 'CER mv %', 'DM p', 'CER power %',
       'CER net %', 'Sharpe', 'Sharpe EH', 'Sharpe net', 'MaxDD %', 'MaxDD EH %',
       'Turnover', 'Break-even bps']
rows = []
for tag, lab in SETUPS:
    for tn in ('xr10', 'xrEW'):
        models = [(tag, m) for m in KEY]
        if tag in RSET: models.append((RSET[tag], 'Slope only'))
        models.append((tag, 'Cash (1-year bill only)'))
        for t, m in models:
            o = R[t][tn][m]; a, b = o['mv'], o['power']
            be = a['breakeven_bps']
            rows.append([lab, '10y' if tn == 'xr10' else 'EW', m,
                         ('n.a.' if m.startswith('Cash') else f"{r2_of(t, tn, m):.1f}"), f"{a['cer']:.2f}{star(a['dm_p'])}",
                         f"{a['dm_p']:.2f}", f"{b['cer']:.2f}", f"{a['cer_net']:.2f}",
                         f"{a['sharpe']:.2f}", f"{a['sharpe_bench']:.2f}", f"{a['sharpe_net']:.2f}",
                         f"{a['maxdd']:.1f}", f"{a['maxdd_bench']:.1f}", f"{a['turnover']:.2f}",
                         ('n.a.' if be != be else ('inf' if be == float('inf') else f"{be:.0f}"))])

def write(name, hdr, rows):
    rows = [['n.a.' if c in ('nan', 'nan*', '') and i > 0 and name != 'table1_yields_only' else c
             for i, c in enumerate(r)] for r in rows]
    with open(_T + f'/{name}.csv', 'w') as f:
        f.write(','.join(hdr) + '\n')
        for r in rows: f.write(','.join('"%s"' % c for c in r) + '\n')
    with open(_T + f'/{name}.md', 'w') as f:
        f.write('| ' + ' | '.join(hdr) + ' |\n|' + '---|' * len(hdr) + '\n')
        for r in rows: f.write('| ' + ' | '.join(r) + ' |\n')

write('table3_economic_value', hdr, rows)

# Table 4: robustness by subperiod and business cycle (R2 oos, %)
hdr4 = ['Sample', 'Target', 'Model', 'Subperiod / state', 'R2 oos %', 'Months']
rows4 = []
for tag, lab in SETUPS + [('R_US_ext', 'US 1990-2025')]:
    for tn in ('xr10', 'xrEW'):
        ms = [(tag, m) for m in KEY] if not tag.startswith('R_') else []
        if tag in RSET: ms.append((RSET[tag], 'Slope only'))
        if tag == 'R_US_ext': ms = [('R_US_ext', 'Slope only')]
        for t, m in ms:
            o = R[t][tn][m]
            for k, v in list(o['sub'].items()) + list(o.get('cycle', {}).items()):
                rows4.append([lab, '10y' if tn == 'xr10' else 'EW', m, k,
                              f"{v['r2']*100:.1f}", str(v['n'])])
write('table4_robustness', hdr4, rows4)
print(len(rows), 'rows in table 3;', len(rows4), 'rows in table 4')


# ---------------------------------------------------------------- Table 1
T1 = json.load(open(W + 'results_table1.json'))['paper']
PAPER = {'PCR (3 PC)': [-17.6, -10.2, -5.3, 1.0, 2.9, 10.2],
         'Elastic Net': [-10.7, -8.4, -5.1, 0.4, 0.3, 7.0],
         'Gradient Boosted Tree': [4.9, 4.9, 7.0, 10.8, 7.1, 11.2],
         'Random Forest': [12.2, 13.1, 15.2, 17.4, 14.9, 16.0],
         'Extreme Tree': [3.9, 10.1, 14.3, 16.9, 19.7, 24.6],
         'NN 1 Layer (3 nodes)': [12.7, 16.4, 19.5, 21.6, 23.1, 26.4]}
TT = ['xr2', 'xr3', 'xr4', 'xr5', 'xr7', 'xr10', 'xrEW']
hdr1 = ['Model'] + [f'{t[2:]}y' if t != 'xrEW' else 'EW' for t in TT] + ['Paper 2y', 'Paper 5y', 'Paper 10y']
rows1 = []
for m in T1['xr2']:
    p = PAPER.get(m)
    rows1.append([m] + [f"{T1[t][m]['r2']*100:.1f}{star(T1[t][m]['p'])}" for t in TT] +
                 ([f'{p[0]:.1f}', f'{p[3]:.1f}', f'{p[5]:.1f}'] if p else ['', '', '']))
write('table1_yields_only', hdr1, rows1)

# ---------------------------------------------------------------- Table 2
COLS = [('US_clean', 'xr10', 'US 10y'), ('US_clean', 'xrEW', 'US EW'),
        ('US_leak', 'xrEW', 'US EW leaked'),
        ('EA_AAA', 'xr10', 'EA AAA 10y'), ('EA_AAA', 'xrEW', 'EA AAA EW'),
        ('EA_ALL', 'xr10', 'EA ALL 10y'), ('EA_ALL', 'xrEW', 'EA ALL EW'),
        ('EA_ALL_sp', 'xr10', 'EA ALL+spread 10y'), ('EA_ALL_sp', 'xrEW', 'EA ALL+spread EW')]
hdr2 = ['Model'] + [c[2] for c in COLS]
rows2 = []
for m in T2['US_clean']['_predorder']:
    rows2.append([m] + [f"{T2[a][b][m]['r2']*100:.1f}{star(T2[a][b][m]['p'])}" for a, b, _ in COLS])
write('table2_macro', hdr2, rows2)

# ---------------------------------------------------------------- Table 5
hdr5 = ['Diagnostic', 'Sample', 'Target', 'Model', 'Baseline R2 %', 'Alternative R2 %', 'Change']
rows5 = []
if os.path.exists(W + 'results_spreads.json'):
    S = json.load(open(W + 'results_spreads.json'))
    for tn in S['levels']:
        for m in S['levels'][tn]:
            a, b = S['levels'][tn][m]['r2'] * 100, S['spreads'][tn][m]['r2'] * 100
            rows5.append(['Stationary inputs (forward spreads instead of levels)', 'US 1990-2018',
                          tn[2:] + ('y' if tn != 'xrEW' else ''), m, f'{a:.1f}',
                          f"{b:.1f}{star(S['spreads'][tn][m]['p'])}", f'{b - a:+.1f}'])
if os.path.exists(W + 'results_lag.json'):
    G = json.load(open(W + 'results_lag.json'))
    for tag in G:
        for tn in G[tag]:
            for m in G[tag][tn]:
                a, b = T2[tag][tn][m]['r2'] * 100, G[tag][tn][m]['r2'] * 100
                rows5.append(['Macro data lagged one month', tag, tn[2:] + ('y' if tn != 'xrEW' else ''),
                              m, f'{a:.1f}', f"{b:.1f}{star(G[tag][tn][m]['p'])}", f'{b - a:+.1f}'])
write('table5_diagnostics', hdr5, rows5)
print('tables 1, 2, 5 written')


# ---------------------------------------------------------------- reference rows
import numpy as np, backtest as _B
def _load(tag, tn):
    A = np.load(W + f'pred_{tag}_{tn}.npy'); y, b = A[0], A[1]
    m = np.isfinite(A[2]) & np.isfinite(b) & np.isfinite(y)
    return y, b, m

zero_row = ['Zero premium (naive reference)']
for a, b_, _ in COLS:
    y, b, m = _load(a, b_)
    zero_row.append(f"{_B.r2_oos(y[m], b[m], np.zeros(m.sum())) * 100:.1f}")
rows2.append(zero_row)
write('table2_macro', hdr2, rows2)

# ---------------------------------------------------------------- Table 6
hdr6 = ['Sample', 'Target', 'Historical mean at first forecast %', 'Average benchmark forecast %',
        'Average realised excess return %', 'R2 of zero-premium forecast %']
rows6 = []
for tag, lab in [('US_clean', 'US 1990-2017'), ('EA_AAA', 'Euro AAA 2016-2025'),
                 ('EA_ALL', 'Euro all ratings 2016-2025')]:
    for tn in ('xr2', 'xr5', 'xr10', 'xrEW'):
        y, b, m = _load(tag, tn); f0 = np.where(m)[0][0]
        rows6.append([lab, tn[2:] + ('y' if tn != 'xrEW' else ''), f'{b[f0]:.2f}', f'{b[m].mean():.2f}',
                      f'{y[m].mean():.2f}', f"{_B.r2_oos(y[m], b[m], np.zeros(m.sum())) * 100:.1f}"])
write('table6_premium_shift', hdr6, rows6)
print('reference rows and table 6 written')
