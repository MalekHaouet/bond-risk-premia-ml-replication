# Bond Risk Premia with Machine Learning: replication and euro-area extension

Capstone project, AI for Finance, MiF AG-1, IE University (Type B, replication).
Author: Malek Haouet.

Replication of Bianchi, D., Büchner, M. and Tamoni, A. (2021), "Bond Risk Premia with
Machine Learning", *Review of Financial Studies* 34(2), 1046-1089, under a strict
real-time forecasting rule, extended to euro-area government bond curves (AAA and
all ratings) with a test of whether sovereign credit risk adds predictability.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MalekHaouet/bond-risk-premia-ml-replication/blob/main/BRP_replication.ipynb)

## Run it

**Google Colab.** Click the badge, then `Runtime > Run all`. The first cell clones this
repository and installs the libraries; Colab shows a standard warning for notebooks loaded
from GitHub, click "Run anyway".

**Locally.**
```bash
pip install -r requirements.txt
python src/run_all.py           # quick mode, under 1 minute
python src/run_all.py --full    # re-estimate every model, about 1.5-2 hours on 2 cores
```

Quick mode runs the self-tests, then rebuilds every table and figure of the manuscript
from the saved out-of-sample forecasts in `results/`, which reproduces the reported
numbers exactly. Full mode first re-estimates every model from the raw data in `data/`.
All randomness is seeded, so full mode is deterministic on a given machine; with other
library versions tree and network forecasts can differ in the decimals.
`SMOKE=1 python src/run_all.py --full` runs a miniature version of the full pipeline in a
few minutes to check that everything executes.

No internet access is needed apart from installing the libraries: all data are in `data/`
(sources and processing in `data/README.md`).

## Structure

```
BRP_replication.ipynb   Colab notebook: runs the pipeline and shows every table and figure
src/
  data.py               loads the raw files, builds yields, forwards, excess returns, macro panels
  backtest.py           real-time expanding-window forecasting loop, R2_oos, Clark-West test
  engine.py             neural networks (plain numpy): standard, "fwd net", group ensembles
  ladder.py             the model lists of Table 1 and Table 2 of the paper
  portfolio.py          investor exercise: mean-variance and power utility, CER, Sharpe, costs
  run_t1.py             Table 1: yields-only models, US
  run_t2.py             Table 2: macro models, US, euro AAA, euro all ratings, + credit spread,
                        and the US with the paper's original (look-ahead) timing
  run_restricted.py     slope-only and Fama-Bliss regressions on every curve
  run_spreads.py        diagnostic: Table 1 models with stationary inputs
  run_lag.py            diagnostic: macro data lagged one month
  run_econ.py           economic value, subperiods, business cycle
  make_figs.py, make_tables.py   all figures and tables
  labels.py             plain-language model names and the figure palette
  tests.py              self-checks (known-answer tests of the engine, timing and portfolio)
  run_all.py            single entry point
data/                   every input file, unchanged from the public sources
results/                saved forecasts (.npy) and model results (.json)
figures/, tables/       outputs used in the manuscript
docs/results_log.md     running log of every result and decision during the project
tools/build_notebook.py regenerates the notebook
```

## The timing rule

The target, the one-year excess return of a bond bought at month t, is only known at
t+12. A forecast made at t is therefore trained only on pairs whose return ended by t,
meaning observations dated t-12 or earlier. The historical-mean benchmark follows the
same rule. Standardisation, imputation and validation use the training window only.
`run_t2.py` also re-runs the US models with the paper's original timing (training up to t),
the look-ahead error corrected in the paper's corrigendum, to measure its effect.

## Deviations from the paper (compute and data)

| Paper | Here | Reason |
|---|---|---|
| Liu-Wu style US zero curve | Fed GSW zero curve | public, standard |
| Monthly re-estimation | Annual re-estimation | single machine; months between refits use older information, which is conservative |
| 100 networks per origin, best 10 averaged | 10 networks, best 5 averaged | compute |
| Full hyperparameter grids | Reduced grids, chosen on the validation block | compute |
| Gradient importance at the mean of the inputs | Mean absolute gradient over training rows | the point version is degenerate with one-node ReLU groups |

## Use of generative AI

Claude (Anthropic) was used as a coding and analysis assistant: writing and debugging
code, checking the methodology against the paper, and drafting text. All design choices,
results and interpretations were reviewed by the author, who is responsible for them.
