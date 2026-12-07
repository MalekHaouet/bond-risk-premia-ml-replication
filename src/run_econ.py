"""Economic value, subperiod robustness and business-cycle split for every
saved forecast. Writes results_econ.json and econ_series.npz."""
import sys, os, json, glob, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, portfolio as P, backtest as B

from paths import RES, FIG as _F, TAB as _T
W = RES + '/'
T2 = json.load(open(W + 'results_table2.json'))
TARGETS = ['xr2', 'xr3', 'xr4', 'xr5', 'xr7', 'xr10', 'xrEW']
START = {'US_clean': (1971, 8), 'US_leak': (1971, 8), 'EA_AAA': (2004, 9),
         'EA_ALL': (2004, 9), 'EA_ALL_sp': (2004, 9),
         'R_US_paper': (1971, 8), 'R_US_ext': (1971, 8),
         'R_EA_AAA': (2004, 9), 'R_EA_ALL': (2004, 9)}

# NBER US business-cycle reference dates (peak month to trough month)
NBER = [((1990, 7), (1991, 3)), ((2001, 3), (2001, 11)), ((2007, 12), (2009, 6)),
        ((2020, 2), (2020, 4))]

def months(start, n):
    y, m = start; out = []
    for _ in range(n):
        out.append((y, m)); m += 1
        if m == 13: y, m = y + 1, 1
    return out

def in_rec(ym):
    return any(a <= ym <= b for a, b in NBER)

def subperiods(tag):
    if tag.startswith('EA') or tag.startswith('R_EA'):
        return {'2016-2021 negative rates': ((2016, 1), (2021, 12)),
                '2022-2025 hiking cycle': ((2022, 1), (2026, 12))}
    p = {'1990-1999': ((1990, 1), (1999, 12)), '2000-2009': ((2000, 1), (2009, 12)),
         '2010-2018': ((2010, 1), (2018, 12))}
    if tag == 'R_US_ext':
        p['2019-2025 post-sample'] = ((2019, 1), (2026, 12))
    return p

def r2(y, b, f):
    return float(1 - np.sum((y - f) ** 2) / np.sum((y - b) ** 2))

def analyse(tag, target, y, bench, fc, mask, mo):
    mask = mask & np.isfinite(y) & np.isfinite(fc) & np.isfinite(bench)
    out = {}
    for kind in ('mv', 'power'):
        e = P.evaluate(y, fc, bench, mask, kind=kind)
        out[kind] = {k: v for k, v in e.items() if not isinstance(v, np.ndarray)}
        if kind == 'mv':
            ser = e
    # subperiod R2 and CER (CER restricted to decision months in the window)
    sp = {}
    for name, (a, b_) in subperiods(tag).items():
        m = mask & np.array([a <= x <= b_ for x in mo])
        if m.sum() < 24: continue
        cw = np.isin(ser['idx'], np.where(m)[0])
        sp[name] = dict(r2=r2(y[m], bench[m], fc[m]), n=int(m.sum()))
    out['sub'] = sp
    # business cycle (US only): classified by the decision month
    if not (tag.startswith('EA') or tag.startswith('R_EA')):
        rec = np.array([in_rec(x) for x in mo])
        cyc = {}
        for nm, mm in (('recession', mask & rec), ('expansion', mask & ~rec)):
            if mm.sum() >= 12:
                cyc[nm] = dict(r2=r2(y[mm], bench[mm], fc[mm]), n=int(mm.sum()))
        out['cycle'] = cyc
    return out, ser

res, series = {}, {}
# Table 2 setups
for tag in ['US_clean', 'US_leak', 'EA_AAA', 'EA_ALL', 'EA_ALL_sp']:
    names = T2[tag]['_predorder']; res[tag] = {}
    for tn in TARGETS:
        f = W + f'pred_{tag}_{tn}.npy'
        try: A = np.load(f)
        except FileNotFoundError: continue
        y, bench = A[0], A[1]
        mo = months(START[tag], len(y))
        mask = np.isfinite(A[2])
        res[tag][tn] = {}
        for k, nm in enumerate(names):
            o, s = analyse(tag, tn, y, bench, A[2 + k], mask, mo)
            res[tag][tn][nm] = o
            if tn in ('xrEW', 'xr10'):
                series[f'{tag}|{tn}|{nm}'] = (s['idx'], s['r_f'], s['r_b'])
        # Reference strategy: hold only the 1-year bill (zero bond weight). Its
        # CER shows how much of any gain comes from simply avoiding bonds.
        cash = np.where(mask, 0.0, np.nan)
        o, s = analyse(tag, tn, y, bench, cash, mask, mo)
        res[tag][tn]['Cash (1-year bill only)'] = o
        if tn in ('xrEW', 'xr10'):
            series[f'{tag}|{tn}|Cash (1-year bill only)'] = (s['idx'], s['r_f'], s['r_b'])
        print(tag, tn, 'done', flush=True)

# Restricted specs
for tag in ['US_paper', 'US_ext', 'EA_AAA', 'EA_ALL']:
    rt = 'R_' + tag; res[rt] = {}
    for f in sorted(glob.glob(W + f'predR_{tag}_*.npy')):
        stem = f.split(f'predR_{tag}_')[1][:-4]
        spec, tn = stem.rsplit('_', 1)
        tn = 'xr' + tn
        spec = {'Slope_only_(': 'Slope only', 'Slope_only_+': 'Slope only + shrinkage',
                'Fama-Bliss_(': 'Fama-Bliss', 'Fama-Bliss_+': 'Fama-Bliss + shrinkage'}[spec]
        A = np.load(f); y, bench, fc = A
        mo = months(START[rt], len(y))
        o, s = analyse(rt, tn, y, bench, fc, np.isfinite(fc), mo)
        res[rt].setdefault(tn, {})[spec] = o
        if tn in ('xrEW', 'xr10'):
            series[f'{rt}|{tn}|{spec}'] = (s['idx'], s['r_f'], s['r_b'])
    print(rt, 'done', flush=True)

json.dump(res, open(W + 'results_econ.json', 'w'), indent=1, default=float)
np.save(W + 'econ_series.npy', series, allow_pickle=True)
print('saved')
