"""All manuscript figures, drawn at print size (6.3 inch wide, 300 dpi) in one visual style.
Reads results_*.json, econ_series.npy and the raw curves. Writes figures/fig1-6 and group_importance.json."""
import sys, json, os, glob, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.ticker as mt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
import data as D
from labels import name, NAVY, US, EA_AAA, EA_ALL, GRAY, LIGHT, TXT, TXT2, SEQ
from paths import RES, FIG as _F

W = RES + '/'
FIG = _F + '/'
os.makedirs(FIG, exist_ok=True)
for f in glob.glob(FIG + 'fig*.png'):
    os.remove(f)
T2 = json.load(open(W + 'results_table2.json'))
RR = json.load(open(W + 'results_restricted.json'))

from matplotlib import font_manager
FONT = 'Carlito' if any('Carlito' in f.name for f in font_manager.fontManager.ttflist) else 'DejaVu Sans'
plt.rcParams.update({
    'font.family': FONT, 'font.size': 8.5, 'axes.edgecolor': GRAY, 'axes.linewidth': 0.6,
    'axes.labelcolor': TXT2, 'axes.labelsize': 8.5, 'xtick.color': TXT2, 'ytick.color': TXT2,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'xtick.major.size': 0, 'ytick.major.size': 0,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
    'grid.color': LIGHT, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'axes.titlesize': 9, 'axes.titleweight': 'bold', 'axes.titlecolor': NAVY, 'axes.titlelocation': 'left',
    'axes.titlepad': 6, 'legend.frameon': False, 'legend.fontsize': 8,
    'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.04})
WIDTH = 6.3
MATS = ['2', '3', '4', '5', '7', '10']
TG = ['xr2', 'xr3', 'xr4', 'xr5', 'xr7', 'xr10']


def months(start, n):
    y, m = start; out = []
    for _ in range(n):
        out.append(y + (m - 1) / 12); m += 1
        if m == 13: y, m = y + 1, 1
    return np.array(out)


def save(fig, f):
    fig.savefig(FIG + f, facecolor='white'); plt.close(fig)


# ------------------------------------------------- Figure 1. Real-time forecasting protocol (schematic)
fig, ax = plt.subplots(figsize=(WIDTH, 2.25))
ax.set_xlim(0, 100); ax.set_ylim(0, 10); ax.axis('off')
t0, tv, tgap, tf, tend = 2, 35, 45, 70, 93   # positions on the time axis


def box(x0, x1, y, h, fc, ec, label, tc='white', hatch=None, fs=8):
    ax.add_patch(FancyBboxPatch((x0, y), x1 - x0, h, boxstyle='round,pad=0,rounding_size=0.6',
                                fc=fc, ec=ec, lw=0.8, hatch=hatch))
    bb = dict(boxstyle='round,pad=0.3', fc=fc, ec='none') if hatch else None
    ax.text((x0 + x1) / 2, y + h / 2, label, ha='center', va='center', color=tc, fontsize=fs, bbox=bb)


# row 1: clean timing
ax.text(0, 8.85, 'Clean real-time rule (this study)', fontsize=8.5, color=NAVY, fontweight='bold')
box(t0, tv, 6.6, 1.6, US, US, 'Training data, outcome known')
box(tv, tgap, 6.6, 1.6, '#7FA6D1', '#7FA6D1', 'Validation', fs=7.5)
box(tgap, tf, 6.6, 1.6, 'white', GRAY, 'Return still running,\nleft out', tc=TXT2, fs=7.5)
box(tf, tend, 6.6, 1.6, '#F3E3D1', EA_AAA, 'Bond held 12 months', tc=TXT, fs=7.5)
# row 2: original timing
ax.text(0, 4.85, 'Original timing in the paper', fontsize=8.5, color=TXT2, fontweight='bold')
box(t0, tgap, 2.6, 1.6, '#AFC7E3', '#AFC7E3', 'Training data', tc=NAVY)
box(tgap, tf, 2.6, 1.6, '#FBEAE5', '#D98C84', 'Uses future returns', tc='#8B2E2B', hatch='///', fs=7.8)
box(tf, tend, 2.6, 1.6, '#F3E3D1', EA_AAA, 'Bond held 12 months', tc=TXT, fs=7.5)
# time axis
ax.annotate('', xy=(99, 1.2), xytext=(0, 1.2), arrowprops=dict(arrowstyle='->', color=TXT2, lw=0.8))
for x, lab in [(tgap, 't − 12'), (tf, 't  forecast date'), (tend, 't + 12  outcome known')]:
    ax.plot([x, x], [1.0, 8.4], color=TXT2, lw=0.6, ls=(0, (2, 2)))
    ax.text(x, 0.25, lab, ha='center', fontsize=7.5, color=TXT, fontweight='bold' if x == tf else 'normal')
ax.text(t0, 0.25, 'sample start', ha='left', fontsize=7.5, color=TXT2)
save(fig, 'fig1_realtime_protocol.png')

# ------------------------------------------------- Figure 2. Look-ahead inflation by model
order = T2['US_clean']['_predorder']
gap = sorted(((name(m), (T2['US_leak']['xrEW'][m]['r2'] - T2['US_clean']['xrEW'][m]['r2']) * 100)
              for m in order), key=lambda z: z[1])
fig, ax = plt.subplots(figsize=(WIDTH, 3.5))
vals = [g[1] for g in gap]
cols = [US if ('Network' in g[0] or 'ensemble' in g[0]) else '#9DB4CF' for g in gap]
ax.barh(range(len(gap)), vals, color=cols, height=0.68)
ax.set_yticks(range(len(gap))); ax.set_yticklabels([g[0] for g in gap])
for i, v in enumerate(vals):
    ax.text(v + (4 if v >= 0 else -4), i, f'{v:+.0f}'.replace('-', '−'), va='center', ha='left' if v >= 0 else 'right',
            fontsize=7.5, color=TXT)
ax.axvline(0, color=TXT2, lw=0.7)
ax.set_xlim(min(vals) - 25, max(vals) + 30)
ax.set_xlabel('Gain in out-of-sample R² from the original timing (percentage points)')
ax.grid(axis='y', visible=False)
ax.spines['left'].set_visible(False)
ax.text(0.99, 0.04, 'Dark bars: neural networks\nLight bars: linear models and trees',
        transform=ax.transAxes, ha='right', va='bottom', fontsize=7.5, color=TXT2)
save(fig, 'fig2_leak_by_model.png')

# ------------------------------------------------- Figure 3. The average premium moved
fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDTH, 2.7), gridspec_kw={'width_ratios': [1, 1.35], 'wspace': 0.28})
us = D.load_us_curve()
mo = np.array(us['months']); xr10 = us['XR'][:, MATS.index('10')]
dec = [(1971, 1979), (1980, 1989), (1990, 1999), (2000, 2009), (2010, 2018)]
means = [np.nanmean(xr10[(mo[:, 0] >= a) & (mo[:, 0] <= b)]) for a, b in dec]
lab = ['1971-79', '1980s', '1990s', '2000s', '2010-18']
a1.bar(lab, means, color=[EA_AAA] + [US] * 4, width=0.62)
for i, v in enumerate(means):
    a1.text(i, v + (0.25 if v > 0 else -0.25), f'{v:+.1f}'.replace('-', '−'), ha='center', va='bottom' if v > 0 else 'top',
            fontsize=7.5, color=TXT)
a1.axhline(0, color=TXT2, lw=0.7)
a1.set_ylim(-6.5, 7.5); a1.set_ylabel('Average excess return, % per year')
a1.set_title('A. US 10-year bond, by decade')
a1.grid(axis='x', visible=False)
a1.tick_params(axis='x', labelsize=7.5)
a1.text(0, 2.0, 'first\ntraining\nyears', ha='center', fontsize=7, color=EA_AAA)

ea = D.load_ea_curve('AAA')
em = [tuple(x) for x in ea['months']]; x = ea['XR'][:, -1]
s = em.index((2016, 1)); e = em.index((2025, 3)) + 1
bench = np.array([np.nanmean(x[:i - 11]) for i in range(s, e)])
tt = months((2016, 1), e - s)
a2.fill_between(tt, x[s:e], 0, where=x[s:e] < 0, color=EA_AAA, alpha=0.18, lw=0)
a2.plot(tt, x[s:e], color=EA_AAA, lw=1.4, label='Realised excess return over the next 12 months')
a2.plot(tt, bench, color=US, lw=1.8, ls='--', label='Benchmark forecast (historical average)')
a2.axhline(0, color=TXT2, lw=0.7)
a2.set_title('B. Euro AAA 10-year bond, 2016-2025')
a2.set_ylabel('% per year')
a2.xaxis.set_major_locator(mt.MultipleLocator(2))
a2.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, p: f'{int(v)}'))
a2.text(2020.3, 8.2, f'average forecast {np.mean(bench):+.1f}%', color=US, fontsize=7.5, fontweight='bold')
a2.text(2022.65, -13, f'average outcome\n{np.nanmean(x[s:e]):+.1f}%'.replace('-', '−'), color=EA_AAA, fontsize=7.5, fontweight='bold')
fig.legend(*a2.get_legend_handles_labels(), loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.1))
save(fig, 'fig3_premium_shift.png')

# ------------------------------------------------- Figure 4. R² by maturity on the three curves
fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.55), sharey=True, gridspec_kw={'wspace': 0.12})
panels = [('NN 1L Group Ensem, fwd net', 'Group-ensemble network', 'T2'),
          ('Extreme Tree', 'Extremely randomised trees', 'T2'),
          ('Slope only (f10 - y1)', 'Slope only (no machine learning)', 'R')]
curves = [('US Treasury', 'US_clean', 'US_paper', US, 'o'), ('Euro AAA', 'EA_AAA', 'EA_AAA', EA_AAA, 's'),
          ('Euro all ratings', 'EA_ALL', 'EA_ALL', EA_ALL, '^')]
for ax, (m, title, src) in zip(axes, panels):
    for lab_, t2tag, rtag, col, mk in curves:
        v = [T2[t2tag][t][m]['r2'] * 100 for t in TG] if src == 'T2' else \
            [z * 100 for z in RR[rtag]['rows'][m]['r2'][:6]]
        ax.plot(MATS, np.clip(v, -60, None), color=col, lw=1.6, marker=mk, ms=4,
                markeredgecolor='white', markeredgewidth=0.7, label=lab_)
    ax.axhline(0, color=TXT2, lw=0.7)
    ax.set_title(title, fontsize=8.5); ax.set_xlabel('Maturity (years)')
axes[0].set_ylabel('Out-of-sample R², %')
axes[0].set_ylim(-63, 42)
axes[0].text(0.15, -57, 'US values below −60\nat 2 to 5 years', fontsize=7, color=TXT2)
fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.16))
save(fig, 'fig4_r2_by_maturity.png')


# ------------------------------------------------- Figure 5. Input importance heatmap
def group_labels(tag):
    if tag.startswith('US'):
        a = D.align(D.load_us_curve(), D.load_fredmd()); names = D.GROUP_NAMES
    else:
        a = D.align(D.load_ea_curve('AAA' if tag == 'EA_AAA' else 'ALL'), D.load_eamacro()); names = D.EA_CLASS_NAMES
    lab_ = ['Yield curve'] * 10
    if tag == 'EA_ALL_sp': lab_ += ['Credit spread'] * 10
    for g in a['mgroups']:
        lab_.append(names.get(int(g) if tag.startswith('US') else str(g), str(g)))
    return lab_


GI = {}
heat_specs = [('US_clean', 'US (8 macro groups)'), ('EA_AAA', 'Euro AAA (4 macro classes)'),
              ('EA_ALL_sp', 'Euro all ratings + spread')]
cmap = LinearSegmentedColormap.from_list('seq', SEQ)
fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.75), gridspec_kw={'width_ratios': [1, 1, 1], 'wspace': 1.05})
for ax, (tag, title) in zip(axes, heat_specs):
    labs = np.array(group_labels(tag)); groups = list(dict.fromkeys(labs))
    M = np.zeros((len(groups), 6))
    for j, t in enumerate(TG):
        imp = np.zeros(len(labs))
        for mname in ('NN 1L Group Ensem, fwd net', 'NN 2L Group Ensem, fwd net'):
            v = np.array(T2[tag]['_importance'][t][mname], float); imp += v / v.sum()
        for i, g in enumerate(groups):
            M[i, j] = imp[labs == g].sum() / imp.sum()
    GI[tag] = {'groups': groups, 'share': M.tolist(), 'n_series': [int((labs == g).sum()) for g in groups]}
    ordr = np.argsort(-M.mean(1)); M = M[ordr]; groups = [groups[i] for i in ordr]
    ax.imshow(M, cmap=cmap, vmin=0, vmax=0.5, aspect='auto')
    ax.set_xticks(range(6)); ax.set_xticklabels(MATS)
    ax.set_yticks(range(len(groups))); ax.set_yticklabels(groups, fontsize=7.3)
    for i in range(M.shape[0]):
        for j in range(6):
            ax.text(j, i, f'{M[i, j] * 100:.0f}', ha='center', va='center', fontsize=6.5,
                    color='white' if M[i, j] > 0.27 else TXT)
    ax.set_title(title, fontsize=8.3); ax.set_xlabel('Maturity (years)', fontsize=7.8); ax.grid(False)
    for sp in ax.spines.values(): sp.set_visible(False)
save(fig, 'fig5_group_importance.png')
json.dump(GI, open(W + 'group_importance.json', 'w'), indent=1)

# ------------------------------------------------- Figure 6. Cumulative returns
S = np.load(W + 'econ_series.npy', allow_pickle=True).item()
specs = [('US_clean|xr10|NN 2L Group Ensem, fwd net', (1971, 8), 569, 'US 10-year', 'Group ensemble, 2 layers'),
         ('EA_AAA|xr10|NN 1L Group Ensem, fwd net', (2004, 9), 259, 'Euro AAA 10-year', 'Group ensemble, 1 layer'),
         ('EA_ALL_sp|xr10|Gradient Boosted Tree', (2004, 9), 259, 'Euro all ratings 10-year', 'Gradient boosting + spread')]
fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.45), gridspec_kw={'wspace': 0.32})
for ax, (k, st, n, title, model) in zip(axes, specs):
    idx, rf, rb = S[k]
    t = months(st, n)[idx]
    ax.plot(t, np.cumsum(rf / 12) * 100, color=US, lw=1.6, label='Investor using the model')
    ax.plot(t, np.cumsum(rb / 12) * 100, color=GRAY, lw=1.6, label='Investor using the historical average')
    ax.axhline(0, color=TXT2, lw=0.7)
    ax.set_title(title, fontsize=8.5, pad=15)
    ax.text(0, 1.025, model, transform=ax.transAxes, fontsize=7.3, color=TXT2, va='bottom')
    ax.xaxis.set_major_locator(mt.MaxNLocator(integer=True, nbins=4))
axes[0].set_ylabel('Cumulative excess return over cash, %')
fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.1))
save(fig, 'fig6_cumulative_returns.png')
print('figures written:', sorted(os.listdir(FIG)))
