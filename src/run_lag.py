"""Robustness to the macro publication lag. Macro data for month t are released
during month t+1 (and are later revised), but the baseline pairs them with yields
at the end of month t, as the paper does. Here the macro panel is shifted by one
month, so the forecast at t only uses macro values dated t-1 or earlier.
Writes results_lag.json."""
import sys, os, json, time, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, data as D, ladder as L, backtest as B

from paths import RES, FIG as _F, TAB as _T
W = RES + '/'
KEEP = ['Ridge', 'Gradient Boosted Tree', 'Extreme Tree',
        'NN 1L Group Ensem, fwd net', 'NN 2L Group Ensem, fwd net']
TG = ['xr10', 'xrEW']

def do(tag, curve, macro, oos, end, extra=None, lag=1):
    a = D.align(curve, macro); mo = a['months']
    T = mo.index(end) + 1 if end in mo else len(mo)
    cols = [a['Y'][:T, 0]] + [a['F'][:T, j] for j in range(9)]
    nc = len(cols)
    if extra is not None:
        cols += [extra[:T, j] for j in range(extra.shape[1])]; nc += extra.shape[1]
    M = a['M'][:T].copy()
    if lag:
        M = np.vstack([np.full((lag, M.shape[1]), np.nan), M[:-lag]])
    X = np.column_stack(cols + [M])
    full = L.ladder_macro(nc, a['mgroups'])
    models = {k: full[k] for k in KEEP if k in full}
    out = {}
    for tn in TG:
        y = a['XR'][:T, D.MATS.index(10)] if tn == 'xr10' else a['XREW'][:T]
        o = B.run(X, y, mo.index(oos), models, refit_every=12, n_fwd=nc)
        m = o['mask']
        out[tn] = {k: dict(r2=float(B.r2_oos(y[m], o['bench'][m], o['preds'][k][m])),
                           p=float(B.clark_west(y[m], o['bench'][m], o['preds'][k][m])[1]))
                   for k in models}
        print(tag, tn, {k[:10]: round(v['r2'] * 100, 1) for k, v in out[tn].items()}, flush=True)
    return out

t0 = time.time()
res = {}
us = D.load_us_curve(); fm = D.load_fredmd()
res['US_clean'] = do('US_clean', us, fm, (1990, 1), (2018, 12))
eaA = D.load_ea_curve('AAA'); eaC = D.load_ea_curve('ALL'); em = D.load_eamacro()
res['EA_AAA'] = do('EA_AAA', eaA, em, (2016, 1), (2026, 3))
res['EA_ALL_sp'] = do('EA_ALL_sp', eaC, em, (2016, 1), (2026, 3), extra=eaC['Y'] - eaA['Y'])
json.dump(res, open(W + 'results_lag.json', 'w'), indent=1)
print('done in %.0fs' % (time.time() - t0))
