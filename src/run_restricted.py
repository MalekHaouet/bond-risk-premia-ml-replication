"""The 'what survives' table. Low-dimensional, stationary, spread-based
specifications under clean real-time timing, on all three curves."""
import sys, os, json, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RES, FIG, TAB, res as rpath
import numpy as np, data as D, backtest as B
from sklearn.linear_model import LinearRegression

MATS = D.MATS

class Slope:
    """Single regressor, the long-minus-short forward spread."""
    def fit(s, a, b, c, d): s.m = LinearRegression().fit(a[:, [9]] - a[:, [0]], b); return s
    def predict(s, A): return s.m.predict(A[:, [9]] - A[:, [0]])

class FamaBliss:
    """Single regressor, the bond's own forward spread f(n) - y(1)."""
    def __init__(s, n): s.j = n - 1
    def fit(s, a, b, c, d): s.m = LinearRegression().fit(a[:, [s.j]] - a[:, [0]], b); return s
    def predict(s, A): return s.m.predict(A[:, [s.j]] - A[:, [0]])

class CPFactor:
    """Cochrane-Piazzesi: one tent factor fitted on the AVERAGE excess return
    across maturities, then a single-regressor projection per maturity. The
    tent is estimated on the training block only."""
    def __init__(s, avg): s.avg = avg
    def fit(s, a, b, c, d, **k):
        # the average return aligned to the training rows is passed in via avg
        s.t = LinearRegression().fit(a, s.avg['tr'])
        s.m = LinearRegression().fit(s.t.predict(a).reshape(-1, 1), b); return s
    def predict(s, A): return s.m.predict(s.t.predict(A).reshape(-1, 1))

def shrunk(maker):
    return lambda: B.Shrink(maker)

def table(curve, oos_ym, end_ym, label, out):
    months = curve['months']
    T = months.index(end_ym) + 1 if end_ym in months else len(months)
    X = np.column_stack([curve['Y'][:T, 0], curve['F'][:T]])
    t0 = months.index(oos_ym)
    rows = {}
    specs = {
        'Slope only (f10 - y1)':            lambda n: (lambda: Slope()),
        'Fama-Bliss (own fwd spread)':      lambda n: (lambda: FamaBliss(n)),
        'Slope only + shrinkage':           lambda n: shrunk(lambda: Slope()),
        'Fama-Bliss + shrinkage':           lambda n: shrunk(lambda: FamaBliss(n)),
    }
    for sname, mk in specs.items():
        r2s, pvs = [], []
        for j, n in enumerate(MATS + ['EW']):
            y = curve['XREW'][:T] if n == 'EW' else curve['XR'][:T, j]
            nn = 10 if n == 'EW' else n
            o = B.run(X, y, t0, {'m': mk(nn)}, refit_every=12)
            m = o['mask']
            r2s.append(float(B.r2_oos(y[m], o['bench'][m], o['preds']['m'][m])))
            pvs.append(float(B.clark_west(y[m], o['bench'][m], o['preds']['m'][m])[1]))
            np.save(rpath(f'predR_{label}_{sname[:12].replace(" ","_")}_{n}.npy'),
                    np.vstack([y, o['bench'], o['preds']['m']]))
        rows[sname] = dict(r2=r2s, p=pvs)
        print(f'  [{label}] {sname:32s} ' + ' '.join(f'{v*100:6.1f}' for v in r2s), flush=True)
    out[label] = dict(rows=rows, n_oos=int(m.sum()), oos=str(oos_ym), end=str(months[T-1]))
    json.dump(out, open(rpath('results_restricted.json'), 'w'), indent=1)

out = {}
us = D.load_us_curve()
print('maturities: ' + ' '.join(f'{x:>6}' for x in MATS + ['EW']), flush=True)
print('=== US, paper window 1990-2018 ===', flush=True)
table(us, (1990, 1), (2018, 12), 'US_paper', out)
print('=== US, extended to 2026 ===', flush=True)
table(us, (1990, 1), (2026, 11), 'US_ext', out)
print('=== Euro AAA, 2016-2025 ===', flush=True)
table(D.load_ea_curve('AAA'), (2016, 1), (2026, 12), 'EA_AAA', out)
print('=== Euro all ratings, 2016-2025 ===', flush=True)
table(D.load_ea_curve('ALL'), (2016, 1), (2026, 12), 'EA_ALL', out)
print('DONE', flush=True)
