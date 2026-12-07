"""Builds BRP_replication.ipynb. Run: python tools/build_notebook.py"""
import nbformat as nbf, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = 'bond-risk-premia-ml-replication'
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C = []

C.append(md(f"""# Bond Risk Premia with Machine Learning: replication and euro-area extension

**Malek Haouet**, AI for Finance, MiF AG-1, IE University. Capstone, Type B (replication).

Replication of Bianchi, Büchner and Tamoni (2021), *Bond Risk Premia with Machine Learning*,
Review of Financial Studies 34(2), 1046-1089, extended to euro-area sovereign yield curves
(AAA-rated and all-ratings) with a credit-spread test.

**What the project asks, in plain words.** Holding a long-term government bond for a year
earns a return above the one-year rate, the *bond risk premium*. The paper claims machine
learning can forecast this premium from the yield curve and from macroeconomic data much
better than the textbook assumption that the premium is constant. We rebuild the study,
check whether it survives a strict real-time forecasting rule, test it on euro-area
government bonds, and measure whether the forecasts would have helped an investor.

**How to run.** `Runtime > Run all`. Quick mode (default) takes about one minute and rebuilds
every table and figure of the manuscript from the saved forecasts in `results/`. Setting
`FULL_RUN = True` below re-estimates every model from the raw data (about 1.5 to 2 hours on
Colab's 2 CPU cores). All data are inside the repository in `data/`; no download from
other websites is needed."""))

C.append(md("## 1. Setup\nGets the repository (code and data) and installs the libraries."))
C.append(code(f"""import os, sys, subprocess
REPO_URL = 'https://github.com/MalekHaouet/{REPO}.git'   # set once after creating the repo

if not os.path.exists('src/run_all.py'):                 # not already inside the project
    if not os.path.exists('{REPO}/src/run_all.py'):
        subprocess.run(['git', 'clone', '--depth', '1', REPO_URL], check=True)
    os.chdir('{REPO}')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], check=True)
sys.path.insert(0, 'src')
print('Working folder:', os.getcwd())"""))

C.append(md("""## 2. The data
Four public sources, stored unchanged in `data/` (details and links in `data/README.md`).
Yields are sampled at each month-end. The target is the one-year excess return of an
n-year bond, `xr(n) = n*y(n)_t - (n-1)*y(n-1)_{t+12} - y(1)_t`, known only 12 months later."""))
C.append(code("""import numpy as np, pandas as pd, data as D
us, eaA, eaC = D.load_us_curve(), D.load_ea_curve('AAA'), D.load_ea_curve('ALL')
fm, em = D.load_fredmd(), D.load_eamacro()
def summary(name, c):
    ok = np.isfinite(c['XREW'])
    row = {'curve': name, 'first month': '%d-%02d' % c['months'][0], 'last month': '%d-%02d' % c['months'][-1],
           'months': len(c['months'])}
    for j, n in enumerate(D.MATS):
        row[f'mean xr({n}) %'] = round(float(np.nanmean(c['XR'][:, j])), 2)
    row['sd xr(10) %'] = round(float(np.nanstd(c['XR'][:, -1])), 2)
    return row
display(pd.DataFrame([summary('US Treasury (GSW)', us), summary('Euro AAA (ECB)', eaA),
                      summary('Euro all ratings (ECB)', eaC)]).set_index('curve'))
print(f"US macro panel FRED-MD: {len(fm['names'])} series, 8 groups, {fm['months'][0]} to {fm['months'][-1]}")
print(f"Euro macro panel EA-MD-QD: {len(em['names'])} series, 4 classes, {em['months'][0]} to {em['months'][-1]}")"""))

C.append(md("""## 3. Self-checks
Before trusting any result we test the machinery on data where the right answer is known:
the network recovers known relationships, the importance measure ranks inputs correctly,
the backtest never trains on returns that end after the forecast date, and the portfolio
code ranks good, neutral and random forecasts in the right order."""))
C.append(code("!python src/tests.py"))

C.append(md("""## 4. Run the pipeline
Quick mode rebuilds the economic-value analysis, every figure and every table from the
saved forecasts. Full mode first re-estimates all models (Table 1, Table 2 for the US and the
euro curves, the leaked-timing version, slope regressions and the two diagnostics)."""))
C.append(code("""FULL_RUN = False
cmd = 'python src/run_all.py' + (' --full' if FULL_RUN else '')
!{cmd}"""))

C.append(md("## 5. Results\nEvery number below is read from the files the pipeline just wrote."))
C.append(code("""from IPython.display import Image, Markdown
pd.set_option('display.max_columns', 30); pd.set_option('display.width', 250)
show = lambda f: display(pd.read_csv('tables/' + f))"""))

items = [
 ('Figure 1. How much the look-ahead error inflates each model',
  'Difference between R² with the original timing (training on returns up to the forecast date) and clean timing, US equal-weighted portfolio.',
  'img', 'fig1_leak_by_model.png'),
 ('Figure 2. The US bond premium changed regime',
  'Average one-year excess return of the 10-year bond by decade. The first training window (1971-88) holds the 1970s, when bondholders lost money.',
  'img', 'fig2_us_premium_by_decade.png'),
 ('Table 2 and Annex Table A2. Yields-only models, US, clean timing (out-of-sample R², %)',
  'R² above zero means the model beats the historical-mean forecast. Stars give Clark-West significance (* 10%, ** 5%, *** 1%). The last columns show the figures reported in the paper.',
  'tab', 'table1_yields_only.csv'),
 ('Table 3 and Annex Table A3. Yield curve plus macro data (out-of-sample R², %)',
  'US 1990-2017 and euro area 2016-2025. "US EW leaked" uses the original timing. The last row is a naive forecast of zero premium.',
  'tab', 'table2_macro.csv'),
 ('Figure 3. Accuracy by maturity on the three curves', '', 'img', 'fig3_r2_by_maturity.png'),
 ('Table 4. The average premium moved between training and test years', '', 'tab', 'table6_premium_shift.csv'),
 ('Figure 4. Which inputs the networks rely on', 'Share of gradient importance by input group and maturity.', 'img', 'fig4_group_importance.png'),
 ('Table 5 (full version). Economic value for a mean-variance investor',
  'CER: certainty-equivalent gain over the historical-mean investor, % per year (risk aversion 5). DM p: Diebold-Mariano p-value. Net figures charge 5 bps per unit traded. Break-even: trading cost that would erase the gain. "Cash" holds only the 1-year bill.',
  'tab', 'table3_economic_value.csv'),
 ('Figure 5. Cumulative returns of the strategies', '', 'img', 'fig5_cumulative_returns.png'),
 ('Annex Table A4 (full version). Robustness across subperiods and the business cycle', '', 'tab', 'table4_robustness.csv'),
 ('Table 2 last column and Annex Table A5. Diagnostics: stationary inputs and the macro publication lag', '', 'tab', 'table5_diagnostics.csv'),
]
for title, text, kind, f in items:
    C.append(md(f'### {title}\n{text}'))
    C.append(code(f"Image('figures/{f}', width=900)" if kind == 'img' else f"show('{f}')"))

C.append(md("""## 6. Where each result is produced
| Output | Script |
|---|---|
| Table 1 | `src/run_t1.py` |
| Table 2, Figures 2-4 inputs | `src/run_t2.py` |
| Slope and Fama-Bliss regressions | `src/run_restricted.py` |
| Table 3, Table 4, Figure 5 inputs | `src/run_econ.py` |
| Table 5 | `src/run_spreads.py`, `src/run_lag.py` |
| All figures / all tables | `src/make_figs.py` / `src/make_tables.py` |

Core code: `src/data.py` (data), `src/backtest.py` (real-time forecasting loop and tests),
`src/engine.py` (neural networks in plain numpy), `src/ladder.py` (model lists),
`src/portfolio.py` (investor exercise)."""))

nb['cells'] = C
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                  'language_info': {'name': 'python'}, 'colab': {'provenance': []}}
nbf.write(nb, os.path.join(ROOT, 'BRP_replication.ipynb'))
print('notebook written')
