"""All manuscript figures. Reads results_*.json, pred_*.npy and econ_series.npy.
Writes figures/fig*.png (300 dpi) and group_importance.json."""
import sys, json, os, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.ticker
from matplotlib.colors import LinearSegmentedColormap
import data as D

from paths import RES, FIG as _F, TAB as _T
W = RES + '/'
FIG = _F + '/'
T2 = json.load(open(W + 'results_table2.json'))
RR = json.load(open(W + 'results_restricted.json'))

# Reference palette (dataviz skill, light mode)
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
GRAY, TXT, TXT2, GRID = '#9c9c9c', '#191919', '#666666', '#e6e6e6'
SEQ = ['#ffffff', '#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0f4a96']
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': GRAY,
    'axes.labelcolor': TXT2, 'xtick.color': TXT2, 'ytick.color': TXT2,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
    'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.titlecolor': TXT,
    'legend.frameon': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})
MATS = ['2', '3', '4', '5', '7', '10']
TG = ['xr2', 'xr3', 'xr4', 'xr5', 'xr7', 'xr10']

def months(start, n):
    y, m = start; out = []
    for _ in range(n):
        out.append(y + (m - 1) / 12); m += 1
        if m == 13: y, m = y + 1, 1
    return np.array(out)

# ---------------------------------------------------------------- Figure 1
us = D.load_us_curve()
mo = np.array(us['months']); xr10 = us['XR'][:, MATS.index('10')]
dec = [(1971, 1979), (1980, 1989), (1990, 1999), (2000, 2009), (2010, 2018)]
means = [np.nanmean(xr10[(mo[:, 0] >= a) & (mo[:, 0] <= b)]) for a, b in dec]
fig, ax = plt.subplots(figsize=(6, 2.8))
lab = ['1971-79', '1980s', '1990s', '2000s', '2010-18']
cols = [ORANGE] + [BLUE] * 4
ax.bar(lab, means, color=cols, width=0.6, edgecolor='white', linewidth=2)
for i, v in enumerate(means):
    ax.text(i, v / 2, f'{v:+.1f}', ha='center', va='center', color='white', fontsize=8, fontweight='bold')
ax.axhline(0, color=GRAY, lw=0.8)
ax.axvline(1.5, color=TXT2, lw=0.8, ls='--')
ax.text(1.45, -3.2, 'first training\nwindow 1971-88', fontsize=7, color=TXT2, ha='right')
ax.text(1.55, -3.2, 'out-of-sample\nfrom 1990', fontsize=7, color=TXT2, ha='left')
ax.set_ylim(-5.6, 6.2)
ax.set_ylabel('Mean 1-year excess return, %')
ax.set_title('US 10-year bond: average excess return by decade')
fig.savefig(FIG + 'fig2_us_premium_by_decade.png'); plt.close(fig)

# ---------------------------------------------------------------- Figure 2
order = T2['US_clean']['_predorder']
gap = []
for m in order:
    c = T2['US_clean']['xrEW'][m]['r2']; l = T2['US_leak']['xrEW'][m]['r2']
    gap.append((m, (l - c) * 100))
gap.sort(key=lambda z: z[1])
fig, ax = plt.subplots(figsize=(6.5, 4))
names = [g[0].replace(', fwd', '\nfwd') if len(g[0]) > 24 else g[0] for g, _ in [(g, 0) for g in gap]]
ax.barh(range(len(gap)), [g[1] for g in gap], color=BLUE, height=0.65, edgecolor='white')
ax.set_yticks(range(len(gap))); ax.set_yticklabels([g[0] for g in gap], fontsize=7.5)
for i, (_, v) in enumerate(gap):
    ax.text(v + (3 if v >= 0 else -3), i, f'{v:+.0f}', va='center',
            ha='left' if v >= 0 else 'right', fontsize=7, color=TXT)
ax.axvline(0, color=GRAY, lw=0.8)
ax.set_xlabel('R² with look-ahead timing minus R² with clean timing (percentage points)')
ax.set_title('US, equal-weighted bond portfolio: R² inflation from look-ahead bias')
ax.grid(axis='y', visible=False)
fig.savefig(FIG + 'fig1_leak_by_model.png'); plt.close(fig)

# ---------------------------------------------------------------- Figure 3
fig, axes = plt.subplots(1, 3, figsize=(9, 2.9), sharey=True)
panels = [('NN 1L Group Ensem, fwd net', 'Group-ensemble network', 'T2'),
          ('Extreme Tree', 'Extreme Trees', 'T2'),
          ('Slope only (f10 - y1)', 'Slope only (one regressor)', 'R')]
curves = [('US', 'US_clean', 'US_paper', BLUE), ('Euro AAA', 'EA_AAA', 'EA_AAA', ORANGE),
          ('Euro all ratings', 'EA_ALL', 'EA_ALL', AQUA)]
for ax, (m, title, src) in zip(axes, panels):
    for lab_, t2tag, rtag, col in curves:
        if src == 'T2':
            v = [T2[t2tag][t][m]['r2'] * 100 for t in TG]
        else:
            v = [x * 100 for x in RR[rtag]['rows'][m]['r2'][:6]]
        v = np.clip(v, -60, None)
        ax.plot(MATS, v, color=col, lw=2, marker='o', ms=4.5,
                markeredgecolor='white', markeredgewidth=1, label=lab_)
    ax.axhline(0, color=TXT2, lw=0.8)
    ax.set_title(title); ax.set_xlabel('Maturity (years)')
axes[0].set_ylabel('Out-of-sample R², % (floored at -60)')
axes[0].text(0.5, -52, 'US below -60 at 2-5y', fontsize=7, color=TXT2)
fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3, fontsize=8,
           bbox_to_anchor=(0.5, -0.16))
fig.suptitle('Clean real-time timing: R² against the historical mean, by maturity',
             fontsize=10, fontweight='bold', color=TXT, y=1.03)
fig.savefig(FIG + 'fig3_r2_by_maturity.png'); plt.close(fig)

# ---------------------------------------------------------------- Figure 4
def group_labels(tag):
    if tag.startswith('US'):
        a = D.align(D.load_us_curve(), D.load_fredmd())
        names = D.GROUP_NAMES
    else:
        a = D.align(D.load_ea_curve('AAA' if tag == 'EA_AAA' else 'ALL'), D.load_eamacro())
        names = D.EA_CLASS_NAMES
    lab_ = ['Forward rates'] * 10
    if tag == 'EA_ALL_sp': lab_ += ['Credit spread'] * 10
    for g in a['mgroups']:
        key = int(g) if tag.startswith('US') else str(g)
        lab_.append(names.get(key, str(g)))
    return lab_

GI = {}
heat_specs = [('US_clean', 'US (FRED-MD groups)'), ('EA_AAA', 'Euro AAA (EA-MD-QD classes)'),
              ('EA_ALL_sp', 'Euro all ratings + credit spread')]
cmap = LinearSegmentedColormap.from_list('seq', SEQ)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), gridspec_kw={'width_ratios': [1.25, 1, 1], 'wspace': 0.75})
for ax, (tag, title) in zip(axes, heat_specs):
    labs = np.array(group_labels(tag))
    groups = list(dict.fromkeys(labs))
    M = np.zeros((len(groups), 6))
    for j, t in enumerate(TG):
        imp = np.zeros(len(labs))
        for mname in ('NN 1L Group Ensem, fwd net', 'NN 2L Group Ensem, fwd net'):
            v = np.array(T2[tag]['_importance'][t][mname], float)
            imp += v / v.sum()
        for i, g in enumerate(groups):
            M[i, j] = imp[labs == g].sum() / imp.sum()
    GI[tag] = {'groups': groups, 'share': M.tolist(),
               'n_series': [int((labs == g).sum()) for g in groups]}
    ordr = np.argsort(-M.mean(1)); M = M[ordr]; groups = [groups[i] for i in ordr]
    ax.imshow(M, cmap=cmap, vmin=0, vmax=max(0.45, M.max()), aspect='auto')
    ax.set_xticks(range(6)); ax.set_xticklabels(MATS)
    n_s = [GI[tag]['n_series'][GI[tag]['groups'].index(g)] for g in groups]
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([f'{g} ({n})' for g, n in zip(groups, n_s)], fontsize=7.5)
    for i in range(M.shape[0]):
        for j in range(6):
            ax.text(j, i, f'{M[i, j]*100:.0f}', ha='center', va='center', fontsize=6.5,
                    color='white' if M[i, j] > 0.25 else TXT)
    ax.set_title(title, fontsize=9); ax.set_xlabel('Maturity (years)'); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
fig.suptitle('Share of total gradient importance by input group, group-ensemble networks (%)',
             fontsize=10, fontweight='bold', color=TXT, y=1.02)
fig.text(0.01, -0.04, 'Number of series per group in brackets. Average of the 1-layer and 2-layer '
         'group ensembles, each normalised to sum to one, averaged over annual refits.',
         fontsize=7, color=TXT2)
fig.savefig(FIG + 'fig4_group_importance.png'); plt.close(fig)
json.dump(GI, open(W + 'group_importance.json', 'w'), indent=1)

# ---------------------------------------------------------------- Figure 5
S = np.load(W + 'econ_series.npy', allow_pickle=True).item()
specs = [('US_clean|xr10|NN 2L Group Ensem, fwd net', (1971, 8), 569, 'US 10y\n2-layer group-ensemble network'),
         ('EA_AAA|xr10|NN 1L Group Ensem, fwd net', (2004, 9), 259, 'Euro AAA 10y\n1-layer group-ensemble network'),
         ('EA_ALL_sp|xr10|Gradient Boosted Tree', (2004, 9), 259, 'Euro all ratings 10y\nGBRT with credit spread')]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.1), gridspec_kw={'wspace': 0.3})
for ax, (k, st, n, title) in zip(axes, specs):
    idx, rf, rb = S[k]
    t = months(st, n)[idx]
    ax.plot(t, np.cumsum(rf / 12) * 100, color=BLUE, lw=2, label='Model forecast')
    ax.plot(t, np.cumsum(rb / 12) * 100, color=GRAY, lw=2, label='Historical mean (EH)')
    ax.axhline(0, color=TXT2, lw=0.6)
    ax.set_title(title, fontsize=8.5)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=5))
axes[0].set_ylabel('Cumulative excess return, %\n(1/12 tranche, mean-variance, γ=5)')
axes[0].legend(fontsize=7.5, loc='upper left')
fig.suptitle('Out-of-sample portfolio of a mean-variance investor', fontsize=10,
             fontweight='bold', color=TXT, y=1.08)
fig.savefig(FIG + 'fig5_cumulative_returns.png'); plt.close(fig)
print('figures written:', sorted(os.listdir(FIG)))
