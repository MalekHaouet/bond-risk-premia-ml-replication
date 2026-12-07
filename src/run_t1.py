import sys, os, json, time, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RES, FIG, TAB, res as rpath
import numpy as np, data as D, ladder as L, backtest as B

MATS = D.MATS
def midx(months, ym): return months.index(ym)

def run_window(curve, t0_ym, end_ym, tag, refit=12):
    months = curve['months']
    T = midx(months, end_ym) + 1
    X = np.column_stack([curve['Y'][:T, 0], curve['F'][:T]])
    t_start = midx(months, t0_ym)
    targets = {('xr%d' % n): curve['XR'][:T, j] for j, n in enumerate(MATS)}
    targets['xrEW'] = curve['XREW'][:T]
    models = L.ladder_yields(X.shape[1])
    if os.environ.get('SMOKE') == '1': targets = {'xr10': targets['xr10']}
    res, t0 = {}, time.time()
    for tname, y in targets.items():
        out = B.run(X, y, t_start, models, refit_every=refit)
        m = out['mask']
        row = {}
        for k, p in out['preds'].items():
            r2 = B.r2_oos(y[m], out['bench'][m], p[m])
            _, pv = B.clark_west(y[m], out['bench'][m], p[m])
            row[k] = dict(r2=float(r2), p=float(pv))
        res[tname] = row
        res.setdefault('_meta', {})[tname] = dict(n_oos=int(m.sum()),
                                                  n_origins=out['n_origins'])
        print(f'  [{tag}] {tname} done  n_oos={int(m.sum())}  {time.time()-t0:.0f}s')
    res['_meta']['window'] = dict(start=str(months[0]), oos_start=str(t0_ym),
                                  end=str(end_ym), refit_every=refit)
    return res

us = D.load_us_curve()
print('US curve:', us['months'][0], '->', us['months'][-1])
out = {}
print('\n=== Table 1a, paper window 1971:08-2018:12, OOS from 1990:01 ===')
out['paper'] = run_window(us, (1990, 1), (2018, 12), 'paper')
print('\n=== Table 1b, extended to 2026:11 ===')
out['extended'] = run_window(us, (1990, 1), (2026, 11), 'ext')
json.dump(out, open(rpath('results_table1.json'), 'w'), indent=1)

PAPER = {  # Table 1 Panel C of Bianchi, Buchner and Tamoni (2021), percent
 'PCR (3 PC)':            [-17.6,-10.2,-5.3,1.0,2.9,10.2],
 'Elastic Net':           [-10.7,-8.4,-5.1,0.4,0.3,7.0],
 'Gradient Boosted Tree': [4.9,4.9,7.0,10.8,7.1,11.2],
 'Random Forest':         [12.2,13.1,15.2,17.4,14.9,16.0],
 'Extreme Tree':          [3.9,10.1,14.3,16.9,19.7,24.6],
 'NN 1 Layer (3 nodes)':  [12.7,16.4,19.5,21.6,23.1,26.4],
}
cols = ['xr%d' % n for n in MATS]
if os.environ.get('SMOKE') == '1':
    print('smoke run finished'); sys.exit(0)
for tag in ('paper', 'extended'):
    print(f'\n################ OUT-OF-SAMPLE R2 (%), {tag} window ################')
    print(f'{"model":30s}' + ''.join(f'{c:>9s}' for c in cols) + f'{"xrEW":>9s}')
    for k in L.ladder_yields(10):
        r = [out[tag][c][k]['r2'] * 100 for c in cols] + [out[tag]['xrEW'][k]['r2'] * 100]
        print(f'{k:30s}' + ''.join(f'{v:9.1f}' for v in r))
print('\n################ FIDELITY CHECK vs the published Table 1 ################')
print(f'{"model":26s}{"source":>8s}' + ''.join(f'{c:>8s}' for c in cols))
for k, pv in PAPER.items():
    ours = [out['paper'][c][k]['r2'] * 100 for c in cols]
    print(f'{k:26s}{"paper":>8s}' + ''.join(f'{v:8.1f}' for v in pv))
    print(f'{"":26s}{"ours":>8s}' + ''.join(f'{v:8.1f}' for v in ours))
