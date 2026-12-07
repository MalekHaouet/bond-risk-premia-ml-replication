"""Diagnostic for Table 1. Same yields-only models, same clean timing, but the
inputs are made stationary: the short rate is dropped from the regressors and
each forward rate enters as its spread over the 1-year yield, f(n) - y(1).
If the failure in levels comes from non-stationary inputs (trees and nets cannot
extrapolate to rate levels never seen in training), these should do much better.
Writes results_spreads.json."""
import sys, os, json, time, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, data as D, ladder as L, backtest as B

from paths import RES, FIG as _F, TAB as _T
W = RES + '/'
KEEP = ['PCR (3 PC)', 'Ridge', 'Gradient Boosted Tree', 'Random Forest',
        'Extreme Tree', 'NN 1 Layer (3 nodes)', 'NN 2 Layer (3 nodes)']
us = D.load_us_curve(); mo = us['months']; T = mo.index((2018, 12)) + 1
res = {}
for label, X in [('levels', np.column_stack([us['Y'][:T, 0], us['F'][:T]])),
                 ('spreads', us['F'][:T] - us['Y'][:T, [0]])]:
    full = L.ladder_yields(X.shape[1]); models = {k: full[k] for k in KEEP if k in full}
    res[label] = {}
    for tn in ('xr2', 'xr5', 'xr10', 'xrEW'):
        y = us['XREW'][:T] if tn == 'xrEW' else us['XR'][:T, D.MATS.index(int(tn[2:]))]
        o = B.run(X, y, mo.index((1990, 1)), models)
        m = o['mask']
        res[label][tn] = {k: dict(r2=float(B.r2_oos(y[m], o['bench'][m], o['preds'][k][m])),
                                  p=float(B.clark_west(y[m], o['bench'][m], o['preds'][k][m])[1]))
                          for k in models}
        print(label, tn, {k[:12]: round(v['r2'] * 100, 1) for k, v in res[label][tn].items()}, flush=True)
json.dump(res, open(W + 'results_spreads.json', 'w'), indent=1)
print('done')
