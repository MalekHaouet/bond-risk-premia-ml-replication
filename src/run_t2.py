import sys, json, time, warnings, os
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RES, FIG, TAB, res as rpath
import numpy as np, data as D, ladder as L, backtest as B

MATS = D.MATS
OUT = rpath('results_table2.json')
# Start from scratch. Set RESUME=1 to continue an interrupted run.
res = json.load(open(OUT)) if (os.environ.get('RESUME') == '1' and os.path.exists(OUT)) else {}

def save(): json.dump(res, open(OUT, 'w'), indent=1)

def do(tag, curve, macro, oos_ym, end_ym, models_fn, targets_only=None,
       leak=False, extra_cols=None, refit=12):
    a = D.align(curve, macro)
    months = a['months']
    T = months.index(end_ym) + 1 if end_ym in months else len(months)
    cols = [a['Y'][:T, 0]] + [a['F'][:T, j] for j in range(9)]
    ncurve = len(cols)
    if extra_cols is not None:
        cols += [extra_cols[:T, j] for j in range(extra_cols.shape[1])]
        ncurve += extra_cols.shape[1]
    X = np.column_stack(cols + [a['M'][:T]])
    t0 = months.index(oos_ym)
    models = models_fn(ncurve, a['mgroups'])
    tg = {('xr%d' % n): a['XR'][:T, j] for j, n in enumerate(MATS)}
    tg['xrEW'] = a['XREW'][:T]
    if targets_only: tg = {k: v for k, v in tg.items() if k in targets_only}
    if os.environ.get('SMOKE') == '1': tg = {k: v for k, v in tg.items() if k == 'xr10'}
    res.setdefault(tag, {})
    res[tag]['_meta'] = dict(n_feat=int(X.shape[1]), n_curve=int(ncurve),
                             n_macro=int(a['M'].shape[1]), oos=str(oos_ym),
                             end=str(months[T-1]), leak=leak, refit=refit,
                             sample_start=str(months[0]))
    t00 = time.time()
    for tn, y in tg.items():
        if tn in res[tag]: continue
        o = B.run(X, y, t0, models, refit_every=refit, leak=leak)
        m = o['mask']
        row = {}
        for k, p in o['preds'].items():
            r2 = B.r2_oos(y[m], o['bench'][m], p[m])
            _, pv = B.clark_west(y[m], o['bench'][m], p[m])
            row[k] = dict(r2=float(r2), p=float(pv))
        res[tag][tn] = row
        res[tag]['_meta']['n_oos'] = int(m.sum())
        res[tag]['_meta']['n_origins'] = int(o['n_origins'])
        res[tag]['_meta']['imputed_share'] = float(o['imputed_share'])
        imp = {k: (v.tolist() if v is not None else None)
               for k, v in o['importance'].items()}
        res[tag].setdefault('_importance', {})[tn] = imp
        # store the forecast series for the portfolio stage
        np.save(rpath(f'pred_{tag}_{tn}.npy'),
                np.vstack([y, o['bench']] + [o['preds'][k] for k in o['preds']]))
        res[tag]['_predorder'] = list(o['preds'].keys())
        save()
        print(f'  [{tag}] {tn}  n_oos={int(m.sum())}  {time.time()-t00:.0f}s', flush=True)

us = D.load_us_curve(); fm = D.load_fredmd()
eaA = D.load_ea_curve('AAA'); eaC = D.load_ea_curve('ALL'); em = D.load_eamacro()

print('=== US Table 2, paper window, clean timing ===', flush=True)
do('US_clean', us, fm, (1990, 1), (2018, 12), L.ladder_macro)

print('=== Euro AAA ===', flush=True)
do('EA_AAA', eaA, em, (2016, 1), (2026, 3), L.ladder_macro)

print('=== Euro all ratings ===', flush=True)
do('EA_ALL', eaC, em, (2016, 1), (2026, 3), L.ladder_macro)

print('=== Euro all ratings + credit spread feature ===', flush=True)
spread = eaC['Y'] - eaA['Y']          # 10 maturities of all-minus-AAA spread
do('EA_ALL_sp', eaC, em, (2016, 1), (2026, 3), L.ladder_macro, extra_cols=spread)

print('=== US Table 2, LEAKED, key targets only (decomposition) ===', flush=True)
do('US_leak', us, fm, (1990, 1), (2018, 12), L.ladder_macro,
   targets_only=['xr10', 'xrEW'], leak=True)
print('ALL DONE', flush=True)
