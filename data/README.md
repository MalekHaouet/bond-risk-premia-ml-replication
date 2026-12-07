# Data

Every input used in the project is stored in this folder, so the code never
needs an internet connection. All sources are public. Values are copied
unchanged from the original downloads (December 2026); the only edits are
dropping columns or series the project does not use, to keep the files small.

| File | Source | What it holds |
|---|---|---|
| `us_gsw_zero_yields_daily.csv` | Federal Reserve Board, Gurkaynak, Sack and Wright (2007) nominal yield curve, file `feds200628.csv` (federalreserve.gov/data/nominal-yield-curve.htm) | Daily continuously compounded zero-coupon yields, 1 to 10 years (`SVENY01` to `SVENY10`), in percent, 1961 onwards. The other columns of the original file are dropped. |
| `fredmd_current.csv` | Federal Reserve Bank of St Louis, FRED-MD (McCracken and Ng 2016), `current.csv` vintage, data to 2025:09 | 126 monthly US macro and financial series. Row 2 holds the official transformation codes. Unchanged original file. |
| `fredmd_appendix.csv` | FRED-MD appendix, `FRED-MD_updated_appendix.csv` | Series descriptions and the 8 economic groups used by the group-ensemble networks. Unchanged original file. |
| `ecb_yc_spot_rates_daily.csv` | European Central Bank Data Portal, dataset YC, series `YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_{1..10}Y` (AAA-rated euro area central government bonds) and `...G_N_C...` (all ratings) | Daily Svensson spot rates (continuously compounded), 1 to 10 years, in percent, from 6 September 2004. Only the columns KEY, TIME_PERIOD and OBS_VALUE are kept. |
| `EA-MD-QD_2026-03_EAdata.xlsx` | EA-MD-QD (Barigozzi and Lissona), release 2026-03, Zenodo, euro-area workbook `EAdata.xlsx` | Original workbook, sheets `data` and `info`. |
| `ea_macro_monthly.csv`, `ea_macro_info.csv` | Extracted from the workbook above by `src/data.py::extract_ea_macro()` | The 47 monthly euro-area series in levels, with transformation codes (`TR1`) and economic class (R real activity, N prices and money, F financial, C confidence). Re-running the extraction gives byte-identical files. |

## How the raw data become model inputs (`src/data.py`)

1. Daily yields are sampled on the last trading day of each month. An
   incomplete final month (last observation before the 25th) is dropped.
2. Forward rates: f(n) = n y(n) - (n-1) y(n-1).
3. Target: the one-year log excess return of an n-year bond bought at month t,
   xr(n) = n y(n)_t - (n-1) y(n-1)_{t+12} - y(1)_t, for n = 2, 3, 4, 5, 7, 10,
   and their equal-weighted average (EW). It is known only at t+12.
4. Macro series are made stationary with the official codes (FRED-MD row 2,
   EA-MD-QD `TR1`). The transformations use past values only.
5. Standardisation and filling of missing values happen inside each training
   window only (see `src/backtest.py`), never on the full sample.

## Known limitations of the data

- FRED-MD and EA-MD-QD are revised vintages, not the data available in real
  time, and macro values for month t are published during month t+1. The paper
  makes the same choice. `src/run_lag.py` re-runs the key models with the macro
  panel lagged by one month to measure the effect.
- The paper uses a different US zero curve. GSW is the standard public
  alternative; its very short maturities are less reliable before the 1980s.
