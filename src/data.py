"""Data layer. Loads the four raw sources, applies the published stationarity
codes, and returns aligned monthly panels.

Sources, all public, all stored in data/ (see data/README.md).
  US curve    Federal Reserve Board, Gurkaynak-Sack-Wright zero-coupon yields
              (feds200628.csv, columns SVENY01-SVENY10 kept unchanged)
  US macro    St Louis Fed FRED-MD, current.csv vintage (126 series, codes on
              row 2) and the FRED-MD appendix for the 8 groups
  EA curve    ECB Data Portal, dataflow YC, Svensson spot rates, AAA curve
              (G_N_A) and all-ratings curve (G_N_C), maturities 1-10 years
  EA macro    EA-MD-QD 2026-03 (Barigozzi and Lissona), euro-area workbook
              EAdata.xlsx, the 47 monthly series (extract_ea_macro below)
"""
import csv, datetime, numpy as np
from paths import data as _p

MATS = [2, 3, 4, 5, 7, 10]

# FRED-MD transformation codes, McCracken and Ng (2016)
#  1 level | 2 dx | 3 d2x | 4 log x | 5 dlog x | 6 d2log x | 7 d(x_t/x_{t-1} - 1)
def tcode_fredmd(x, code):
    x = np.asarray(x, float); out = np.full_like(x, np.nan)
    if code == 1: out = x.copy()
    elif code == 2: out[1:] = np.diff(x)
    elif code == 3: out[2:] = np.diff(x, 2)
    elif code == 4:
        with np.errstate(invalid='ignore'): out = np.log(x)
    elif code == 5:
        with np.errstate(invalid='ignore'): out[1:] = np.diff(np.log(x))
    elif code == 6:
        with np.errstate(invalid='ignore'): out[2:] = np.diff(np.log(x), 2)
    elif code == 7: out[2:] = np.diff(x[1:] / x[:-1] - 1.0)
    return out

# EA-MD-QD codes (routine_data.py, EA_transform)
#  1 log x | 2 dlog x | 3 d2log x | 4 x | 5 dx | 6 d2x
def tcode_eamdqd(x, code):
    x = np.asarray(x, float); out = np.full_like(x, np.nan)
    with np.errstate(invalid='ignore', divide='ignore'):
        if code == 1: out = np.log(x)
        elif code == 2: out[1:] = np.diff(np.log(x))
        elif code == 3: out[2:] = np.diff(np.log(x), 2)
        elif code == 4: out = x.copy()
        elif code == 5: out[1:] = np.diff(x)
        elif code == 6: out[2:] = np.diff(x, 2)
    return out


def _month_end(daily):
    """Last available trading day of each month. A final month whose last
    observation falls before the 25th is incomplete (the download date cuts it)
    and is dropped, so every month-end really is a month-end."""
    me = {}
    for d in sorted(daily): me[(d.year, d.month)] = (d, daily[d])
    last = max(me)
    if me[last][0].day < 25:
        del me[last]
    return me


def load_us_curve():
    """Month-end GSW zero yields 1-10y, forwards, and annual excess returns."""
    need = ['SVENY%02d' % i for i in range(1, 11)]
    f = open(_p('us_gsw_zero_yields_daily.csv'), newline=''); r = csv.reader(f)
    for row in r:
        if row and row[0] == 'Date': hdr = row; break
    ix = {c: hdr.index(c) for c in need}
    daily = {}
    for row in r:
        v = [row[ix[c]] for c in need]
        if any(x in ('NA', '') for x in v): continue
        daily[datetime.date.fromisoformat(row[0])] = [float(x) for x in v]
    return _assemble(_month_end(daily))


def load_ea_curve(rating='AAA'):
    tag = '.G_N_A.' if rating == 'AAA' else '.G_N_C.'
    f = open(_p('ecb_yc_spot_rates_daily.csv'), newline=''); r = csv.reader(f); hdr = next(r)
    ik, it, iv = hdr.index('KEY'), hdr.index('TIME_PERIOD'), hdr.index('OBS_VALUE')
    daily = {}
    for row in r:
        if row[iv] == '' or tag not in row[ik]: continue
        n = int(row[ik].split('.')[-1].replace('SR_', '').replace('Y', ''))
        d = datetime.date.fromisoformat(row[it])
        daily.setdefault(d, {})[n] = float(row[iv])
    daily = {d: [v[n] for n in range(1, 11)] for d, v in daily.items() if len(v) == 10}
    return _assemble(_month_end(daily))


def _assemble(me):
    months = sorted(me)
    Y = np.array([me[m][1] for m in months])                       # (T,10)
    T = len(months)
    F = np.column_stack([n * Y[:, n - 1] - (n - 1) * Y[:, n - 2] for n in range(2, 11)])
    XR = np.full((T, len(MATS)), np.nan)
    for j, n in enumerate(MATS):
        XR[:T - 12, j] = (n * Y[:T - 12, n - 1]
                          - (n - 1) * Y[12:, n - 2]
                          - Y[:T - 12, 0])
    return dict(months=months, eom=[me[m][0] for m in months], Y=Y, F=F, XR=XR,
                XREW=XR.mean(axis=1))


def load_fredmd(drop=()):
    """Transformed FRED-MD panel plus names, groups and transformation codes."""
    rows = list(csv.reader(open(_p('fredmd_current.csv'), newline='')))
    names = ['IPB51222S' if n == 'IPB51222s' else n for n in rows[0][1:]]
    codes = [int(c) for c in rows[1][1:]]
    dates, vals = [], []
    for r in rows[2:]:
        if not r or not r[0]: continue
        m, d, y = r[0].split('/'); dates.append((int(y), int(m)))
        vals.append([np.nan if v == '' else float(v) for v in r[1:]])
    X = np.array(vals)
    app = list(csv.reader(open(_p('fredmd_appendix.csv'),
                               newline='', encoding='latin-1')))
    gmap = {('IPB51222S' if r[2] == 'IPB51222s' else r[2]): int(r[6])
            for r in app[1:] if r and r[0] and len(r) > 6 and r[6]}
    Xt = np.column_stack([tcode_fredmd(X[:, j], codes[j]) for j in range(X.shape[1])])
    keep = [j for j, n in enumerate(names) if n not in drop]
    return dict(months=dates, X=Xt[:, keep], names=[names[j] for j in keep],
                groups=np.array([gmap.get(names[j], 0) for j in keep]),
                codes=[codes[j] for j in keep])


GROUP_NAMES = {1: 'Output and income', 2: 'Labor market', 3: 'Housing',
               4: 'Orders and inventories', 5: 'Money and credit',
               6: 'Interest rates and FX', 7: 'Prices', 8: 'Stock market'}
EA_CLASS_NAMES = {'R': 'Real activity', 'N': 'Prices and money',
                  'F': 'Financial', 'C': 'Confidence'}


def load_eamacro():
    hdr, rows = _read(_p('ea_macro_monthly.csv'))
    ihdr, irows = _read(_p('ea_macro_info.csv'))
    meta = {r[ihdr.index('Name')]: r for r in irows}
    names = hdr[1:]
    dates = [(int(r[0][:4]), int(r[0][5:7])) for r in rows]
    X = np.array([[np.nan if v == '' else float(v) for v in r[1:]] for r in rows])
    tr = [int(meta[n][ihdr.index('TR1')]) for n in names]       # "light" codes
    cls = [meta[n][ihdr.index('Class')] for n in names]
    Xt = np.column_stack([tcode_eamdqd(X[:, j], tr[j]) for j in range(X.shape[1])])
    return dict(months=dates, X=Xt, names=names, codes=tr,
                classes=np.array(cls), groups=np.array(cls))


def _read(p):
    with open(p, newline='') as f:
        r = csv.reader(f); return next(r), list(r)


def align(curve, macro):
    """Restrict both panels to their common months, in order."""
    cm = {m: i for i, m in enumerate(curve['months'])}
    mm = {m: i for i, m in enumerate(macro['months'])}
    common = [m for m in curve['months'] if m in mm]
    ci = [cm[m] for m in common]; mi = [mm[m] for m in common]
    out = {k: (v[ci] if isinstance(v, np.ndarray) else [v[i] for i in ci])
           for k, v in curve.items() if k in ('months', 'eom', 'Y', 'F', 'XR', 'XREW')}
    out['M'] = macro['X'][mi]
    out['mnames'] = macro['names']; out['mgroups'] = macro['groups']
    return out


def extract_ea_macro(xlsx='EA-MD-QD_2026-03_EAdata.xlsx', out_prefix='ea_macro'):
    """Rebuild data/ea_macro_monthly.csv and data/ea_macro_info.csv from the
    original EA-MD-QD workbook: every series whose Frequency is M, in levels,
    with its transformation codes and class from the 'info' sheet."""
    import openpyxl
    wb = openpyxl.load_workbook(_p(xlsx), read_only=True, data_only=True)
    info = list(wb['info'].iter_rows(values_only=True)); ih = info[0]
    meta = {r[0]: dict(zip(ih, r)) for r in info[1:] if r[0]}
    mon = [n for n, m in meta.items() if m['Frequency'] == 'M']
    dat = list(wb['data'].iter_rows(values_only=True)); dh = list(dat[0])
    keep = [n for n in mon if n in dh]
    with open(_p(out_prefix + '_monthly.csv'), 'w', newline='') as g:
        w = csv.writer(g); w.writerow(['date'] + keep)
        for r in dat[1:]:
            if r[0] is None: continue
            vals = [r[dh.index(n)] for n in keep]
            if all(v in (None, '') for v in vals): continue
            w.writerow(['%04d-%02d' % (r[0].year, r[0].month)] +
                       ['' if v in (None, '') else v for v in vals])
    with open(_p(out_prefix + '_info.csv'), 'w', newline='') as g:
        w = csv.writer(g); w.writerow(list(ih))
        for n in keep: w.writerow([meta[n][c] for c in ih])
    return keep
