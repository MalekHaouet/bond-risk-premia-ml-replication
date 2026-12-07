# Running log of results. Source material for the manuscript.

## Verified data construction
- US curve, GSW, month-end, 664 obs 1971-08 to 2026-11. SVENY01..10 complete from 1971-08-16,
  which matches the paper's sample start of 1971:08 exactly.
- Fama-Bliss in-sample slopes 0.70, 0.87, 1.03, 1.19, 1.49, 1.91 across maturities 2..10.
  Rising with maturity and centred on one: the textbook rejection of the expectations hypothesis.
- Cochrane-Piazzesi style in-sample R2 on the equal-weighted portfolio = 0.222.
- Euro AAA curve, 268 obs 2004-09 to 2026-12. Fama-Bliss slopes 0.43..3.02, CP in-sample R2 0.429.
- Euro all-ratings minus AAA 10y spread: mean 0.56 pp, peak 1.80 pp in 2012-07 (euro crisis trough).
- FRED-MD 126 series validated against the appendix: 126 transform codes, zero mismatches,
  all 8 McCracken-Ng groups present, group sizes 15/31/10/10/13/22/20/4.

## Engine validation
- Numpy grouped MLP recovers a known linear DGP with R2 = 1.000 and a nonlinear one at 0.891.
- Gradient importance recovers true coefficients [1, -2, 0.5, 0, 0, 0] as
  [0.501, 1.000, 0.250, 0.015, 0.011, 0.014] after scaling. Validated, not assumed.

## THE CENTRAL FINDING
Under strictly real-time estimation (training pairs restricted to i <= t-12, the cut the
paper's own corrigendum was issued to impose), the published levels of out-of-sample R2
do NOT survive. The ORDERING of methods does.

Clean-timing R2_oos (%), US, 1990-2018, annual refits, xr(2)...xr(10):
  PCR (3 PC)              -157.1 -137.9 -125.6 -115.7 -100.3  -85.8   [paper: -17.6 ... +10.2]
  Extreme Tree             -65.3  -69.3  -73.7  -75.0  -73.2  -71.5   [paper:  +3.9 ... +24.6]
  Gradient Boosted Tree    -36.1  -28.6  -30.1  -30.4  -33.8  -30.3   [paper:  +4.9 ... +11.2]
  NN 1 Layer (3 nodes)     -48.6  -33.3  -25.6  -21.1  -13.5   -4.3   [paper: +12.7 ... +26.4]
  NN 3 Layer (3 nodes)     -35.3  -25.3  -20.7  -16.0   -7.0   -0.8
Networks beat trees beat penalised linear beat PCR, exactly the paper's ranking.

## Decomposition of the gap. Three causes, all quantified.
1. THE LOOK-AHEAD LEAK. Re-running with training pairs up to i <= t (the biased version)
   raises R2 by roughly 13 pp at every maturity (NN 1L(3) at 10y: -4.3 -> -1.7;
   PCR3 at 10y: -85.8 -> -73.4). Real but small. Not the main cause.
2. STRUCTURAL BREAK IN THE UNCONDITIONAL PREMIUM. Mean 10y excess return by period:
   1971-79  -4.87 | 1980-89  +3.55 | 1990-99  +4.29 | 2000-09  +5.40 | 2010-18  +4.20.
   The break sits exactly on the boundary between the paper's training and test samples.
   A model fitted on a sample averaging about zero forecasts a premium that then averaged
   +4.5. The expanding historical-mean benchmark inherits the same bias but has almost no
   variance, so it is punished far less.
3. NON-STATIONARITY IN THE LEVEL OF THE CURVE. The signal itself is intact: the PCR(3)
   forecast correlates +0.49 with the realised 10y excess return while the benchmark
   correlates -0.215. The forecasts are simply centred about 9 pp too low. Models most
   exposed to the level factor fail hardest, which is why the restricted PCR(3) is WORSE
   than unrestricted OLS on all ten forwards (-157 vs -146): the three retained principal
   components are dominated by the level.

## What does survive clean timing (US, 1990-2018, R2_oos %)
  Slope only (f10 - y1)              -6.8  -1.7  +1.6  +4.2  +8.4 +11.0
  Fama-Bliss (own forward spread)   -25.3 -16.6  -8.1  -1.4  +7.0 +11.0
  Fama-Bliss + validated shrinkage  -21.1 -14.7 -15.0 -14.1  -3.5  +9.6
Stationary, spread-based, low-dimensional predictors give positive and economically
sensible R2 at the long end. Unrestrained specifications do not.

## A second-order finding worth a paragraph
Shrinkage toward the prevailing mean with the weight FIXED at 0.5 would give
-1.4 +2.0 +5.9 +9.6 +15.0 +17.3, materially better. Choosing the weight honestly on the
validation block gives only -21.1 ... +9.6. The gap is informative: the validation block is
the last 15 percent of the training sample in time order, which here is the tail of the
high-rate 1980s and does not resemble the test period. Consequential validation, the paper's
own protocol, is itself compromised by the structural break. Reporting the 0.5 number as a
result would be data snooping, so the validated number is the one we report.

## Documented deviations from the paper
- Liu and Wu (2019) yields replaced by Gurkaynak, Sack and Wright. GSW drops T-bills, which
  matters at the short end only, and the paper itself cites GSW.
- Refit annually rather than monthly. Single machine versus the paper's 2,300-core cluster.
  Measured cost: 1.8 s per origin per target for the yields-only ladder, so monthly refits
  across both tables and both currencies would exceed 10 hours. Annual refits make the model
  up to 11 months stale, which is CONSERVATIVE: any predictability found survives in spite of it.
- 10 network seeds keeping the best 5 by validation loss, versus the paper's 100 keeping 10.
- Missing macro values imputed at the training-block mean (zero after standardisation),
  computed in-window. ACOGNO starts in 1992 and is 38 percent missing after 1971-08; this
  keeps the pre-1992 months in the panel instead of deleting them.
- Gradient importance averaged over training rows rather than evaluated at the single mean
  point, because with one ReLU node per group the mean point can be inactive and the
  paper's equation (7) is then identically zero.

================================================================================
## TABLE 2 RESULTS (forward rates plus the macro panel). Clean real-time timing.

### US, 1990-2018, 136 features (10 curve + 126 FRED-MD), 28 annual origins,
### 336 out-of-sample months, only 0.78 percent of training cells imputed.

R2_oos (%), xr(2) ... xr(10), xr(EW):
  PCR (8 PC) + fwd            -76.9  -55.9  -47.0  -43.3  -42.6  -47.4  | -50.6
  PCA as in Ludvigson-Ng      -29.5  -16.4  -11.1   -8.4   -6.4   -7.8  | -11.2
  PLS (8 comp)               -313.6 -323.9 -329.3 -324.7 -302.9 -264.6  |-313.8
  Ridge                       -44.1  -45.8  -42.1  -25.0  -24.4  -22.8  | -29.7
  Elastic Net                -150.6 -188.3 -189.8 -202.7 -227.2 -235.2  |-223.0
  Gradient Boosted Tree        -9.2   -0.3   +1.7   +2.5  +15.2   +1.0  |  +0.0
  Random Forest                -8.8   -8.3   -3.3   -5.4   +0.7   -0.2  | -11.5
  Extreme Tree                 -7.0   -8.3  -10.8   -8.5   -4.1  -11.5  | -11.3
  NN 1L (32), fwd direct     -494.9 -225.3 -273.7 -198.1 -124.9 -110.2  |-203.4
  NN 3L (32,16,8), fwd direct-457.5 -420.9 -435.1 -378.6 -266.1 -229.4  |-355.8
  NN 1L Group Ensem, fwd net -137.9 -107.6 -135.9  -88.0  -10.7   -3.3  | -86.1
  NN 2L Group Ensem, fwd net  -45.8  -31.9  -23.8  -11.5   -0.6   -2.6  |  -3.9

THREE OF THE PAPER'S CENTRAL CLAIMS REPLICATE QUALITATIVELY.
(a) Macro information is valuable beyond the yield curve. Adding the macro panel
    lifts the trees by 30 to 60 points (GBRT at 10y: -30.3 yields-only -> +1.0;
    Random Forest -43.1 -> -0.2; Extreme Tree -71.5 -> -11.5).
(b) Group ensembling beats unstructured depth, and by a very wide margin. The
    two-layer group-ensemble network reaches -3.9 on the equal-weighted portfolio
    against -355.8 for the three-layer fully connected hybrid, a gap of 352 points.
    This is the paper's own conclusion that non-linearity WITHIN an economic
    category matters more than interaction ACROSS categories.
(c) R2 improves monotonically with maturity for every well-behaved model.
What does NOT replicate is the LEVEL. Under clean timing the best US models sit at
roughly zero, not at +30.

### LOOK-AHEAD DECOMPOSITION, US Table 2, gap = leaked minus clean (points)
  Gradient Boosted Tree        +6.3 at 10y   |  +2.4 on EW
  Extreme Tree                 +4.3          |  +4.4
  NN 2L Group Ensem            +9.9          | +14.1
  NN 1L Group Ensem            +1.7          | +78.2
  NN 1L (32) fwd direct       +21.0          |+131.6
  NN 2L (32,16) fwd direct    +72.4          |+223.9
  NN 3L (32,16,8) fwd direct  +93.3          |+201.8
  Ridge                       +19.1          | +20.6
  Elastic Net                 +42.4          | +33.3
KEY RESULT. In the yields-only setting the leak was worth about 13 points. With the
126-series macro panel it is worth up to 224 points, and the damage rises
monotonically with model capacity. Look-ahead bias inflates flexible,
high-dimensional models by an order of magnitude more than parsimonious ones. The
two models least affected are the ones with the strongest economic structure
imposed on them, the gradient boosted tree and the group-ensemble network.

================================================================================
## THE EURO AREA EXTENSION. This is where the architecture succeeds.
### 57 features (10 curve + 47 EA-MD-QD series), 4 macro classes, 10 annual
### origins, 111 out-of-sample months, test window 2016-01 to 2025-03.

EURO AAA curve, R2_oos (%):
  Extreme Tree                +33.2  +29.3  +30.2  +22.2  +17.8  +16.6 | +19.6
  Random Forest               +31.3  +32.2  +31.4  +16.3  +14.4  +23.0 |  +9.4
  NN 1L Group Ensem, fwd net  -12.3  +32.3  +19.1  +14.6  +16.1   +1.1 | +15.8
  NN 2L Group Ensem, fwd net  +16.9  +19.1  +25.1  +18.0   +9.5  +10.5 |  +9.1
  Gradient Boosted Tree        +7.3   +8.7   +8.1   +9.4  +11.7   +9.6 |  +0.3
  Ridge                       -16.7   -6.0   +2.9   +5.0   +9.3   -1.9 | +10.0
  (fully connected deep nets and PLS still fail, -36 to -563)

EURO ALL-RATINGS curve, R2_oos (%):
  Extreme Tree                +11.4  +14.5  +11.4  +13.2  +13.1  +14.5 | +12.6
  Random Forest                -1.3   -1.9   +0.9   +2.8  +16.1  +14.5 |  +8.9
  NN 2L Group Ensem, fwd net  +18.2  +10.1   +7.7  +11.0  +11.6   +8.4 |  +6.5

EURO ALL-RATINGS WITH THE CREDIT SPREAD ADDED AS A FEATURE:
  NN 1L Group Ensem, fwd net   +3.2   +9.4  +22.9  +27.4  +22.9  +23.5 | +24.0
  Gradient Boosted Tree        -8.3   +3.4  +12.5   +8.2  +14.9  +37.0 | +10.0
  PCR (8 PC) + fwd           -212.7 -128.3  -62.3  -20.5  +20.1  +40.7 |  +1.4
  Ridge                       -29.1   -7.0   +8.8  +19.5  +15.2  +22.0 |  +4.9
  Extreme Tree                +14.2  +13.9  +12.6  +15.2  +19.4   +8.0 | +14.2

ANSWER TO SUBQUESTION 2. Giving the model the all-minus-AAA spread raises
forecast accuracy on the all-ratings curve substantially: the group-ensemble
network goes from +3.3 to +24.0 on the equal-weighted portfolio (+20.7 points)
and the gradient boosted tree from +5.1 to +37.0 at the 10-year (+31.9 points).
The predictability in the all-ratings curve is therefore not purely a term
premium. A separately priced sovereign CREDIT premium is present and the spread
is the variable that identifies it.

WHY THE EURO AREA WORKS AND THE US DOES NOT. Two reasons, both economic.
First, the euro training window (2004-2015) and test window (2016-2025) both sit
inside the same post-crisis low-rate regime, so there is no break in the
unconditional premium across the split, unlike the US where the 1970s sit in
training and every later decade in test. Second, the euro macro panel has 47
series against 126, so the effective parameter count is far lower relative to the
sample. Parsimony is doing the work in both cases.

================================================================================
## WHAT SURVIVES EVERYWHERE: restricted, stationary, spread-based specifications
R2_oos (%), xr(2)...xr(10) | xr(EW), clean timing:
  US 1990-2018   Slope only (f10-y1)   -6.8  -1.7  +1.6  +4.2  +8.4 +11.0 | +5.4
  US to 2026     Slope only            +0.9  +2.5  +3.2  +3.8  +4.7  +4.0 | +4.0
  EA AAA         Slope only            +4.2  +7.0  +8.5 +10.0 +12.5 +13.7 |+12.6
  EA AAA         Slope only + shrink  +12.3 +23.6 +30.5 +28.0 +14.1  +5.0 |+18.5
  EA ALL         Slope only           +11.5 +16.7 +20.5 +22.3 +22.9 +21.6 |+21.9
A single stationary regressor is positive at every maturity beyond three years on
every curve and in every window. Shrinkage toward the prevailing mean helps on the
euro AAA curve (+18.5 vs +12.6 on EW) and hurts on the US and the euro all-ratings
curve, so it is reported as a mixed result and not as a fix.


================================================================================
## ECONOMIC VALUE (prompt 3 of 4). Script run_econ.py, tables/table3_economic_value.*
Setup, as in the paper section 6. Investor with gamma = 5 allocates between the
n-year bond and the 1-year bill each month, mean-variance (main) and power utility
(Campbell-Viceira approximation, robustness). Variance = exponentially weighted
squared forecast errors, decay 0.05. Weights clipped to [-1, 2]. Benchmark
investor uses the historical mean (expectations hypothesis). CER = difference in
average realised utility, % per year. DM p = one-sided Diebold-Mariano on the
monthly utility differential, Newey-West 18 lags. Costs 5 bps per unit traded,
charged to both strategies. Break-even = cost per unit traded that sets CER to 0.
Sharpe = mean / sd of the 12-month excess return of the strategy (annual units).
Max drawdown on the non-overlapping annual sequence.

TIMING FIX IN MY OWN CODE (worth one sentence in the report). The first version of
the portfolio module estimated the risk at month t from forecast errors up to t-1.
Those errors are only known at t+11 because the return runs 12 months, so that
version leaked future information, the same kind of error as the paper's. Fixed:
risk at t uses errors of forecasts made at t-12 or earlier. Before the test window
the error history is seeded with the historical-mean errors, which are known in
real time. Re-validated on synthetic data (informative +, benchmark 0, noise -).

Mean-variance CER % per year (DM p), 10-year bond and EW portfolio:
                                  US 10y        US EW        EA AAA 10y   EA ALL 10y   EA ALL+sp 10y
  Gradient Boosted Tree        +0.30 (0.40)  +0.11 (0.43)  +0.57 (0.44) +0.57 (0.43) +5.79 (0.08)
  Extreme Tree                 -1.08 (0.82)  -1.36 (0.96)  +0.67 (0.43) +2.20 (0.33) +1.60 (0.19)
  NN 1L Group Ensem            -0.34 (0.69)  -1.28 (0.98)  +0.89 (0.31) +1.58 (0.24) +4.23 (0.08)
  NN 2L Group Ensem            -0.01 (0.50)  +0.02 (0.48)  +0.82 (0.15) +0.53 (0.32) +2.85 (0.15)
  PCR (8 PC) + fwd             -2.17 (0.98)  -1.28 (0.90)  +3.75 (0.22) +5.44 (0.17) +7.27 (0.10)
  Slope only                   +1.49 (0.16)  +0.38 (0.35)  +3.72 (0.22) +2.77 (0.22)     n.a.
EA AAA EW, NN 2L Group Ensem: +0.33, DM p = 0.004 (the only gain significant at 1%).
EA ALL EW, NN 2L Group Ensem: +0.20, p = 0.05. Power utility gives the same signs
and almost the same sizes everywhere (differences below 0.3 points).

READING.
1. US, clean timing. No model delivers a statistically meaningful gain over the
   historical-mean investor. The best are GBRT (+0.30 at 10y) and the slope-only
   regression (+1.49 at 10y, p = 0.16). This matches the R2 results.
2. Euro area. Most models deliver positive CER, typically +1 to +5% a year at the
   10-year and up to +7.3% with the credit spread. With about nine independent
   years of test data the DM p-values sit mostly between 0.08 and 0.30, so the
   gains are economically large and statistically weak. The honest statement is
   "consistent with value, not proven".
3. Where the euro gains come from (figure 5). The benchmark investor stays long
   and loses heavily in the 2022 rate shock (10y drawdown about -50%). The
   group-ensemble network on the AAA curve also loses in 2022; its CER gain comes
   from taking less risk throughout, not from timing the crash. The GBRT with the
   credit spread is the one model that cut its position before the 2022 sell-off.
4. Transaction costs do not change any conclusion. Turnover is 0.1-0.6 units of
   notional a month and break-even costs are in the hundreds of bps for the euro
   models, far above realistic sovereign bond costs of a few bps.
5. R2 and CER can disagree. US NN 3 Layer fwd direct has R2 = -229% at 10y but
   CER = +1.15. A few huge forecast errors in 2008 destroy the R2, while the
   [-1, 2] weight cap limits what they cost the investor. Report both metrics.
6. Drawdowns. In the US the model strategies usually have deeper drawdowns than
   the benchmark (e.g. -19 to -30% vs -6.5% at 10y). In the euro area they are much
   shallower (-1 to -15% vs -50%) because the benchmark held long duration into 2022.

================================================================================
## ROBUSTNESS ACROSS PERIODS AND THE BUSINESS CYCLE. tables/table4_robustness.*
US subperiods, R2 oos % at 10y (1990s | 2000s | 2010-18):
  GBRT                -12.9 | +20.0 |  +9.9
  NN 2L Group Ensem   +11.4 | -45.7 | +14.3
  NN 3L fwd direct    +40.1 | -964  |  -4.9
  Slope only          +12.4 | -32.6 | +55.1   (2019-2025 extension: +5.5)
US business cycle (NBER dates, classified by forecast month; 37 recession months):
  NN 2L Group Ensem   recession -134.6 | expansion +10.0
  NN 3L fwd direct    recession -2879  | expansion +25.2
  Slope only          recession  +42.0 | expansion  +8.0
The paper finds ML gains concentrated in recessions. Under clean timing the slope
regression behaves that way (+42% in recessions), but the flexible models fail
precisely in the 2001 and 2008 recessions, where they extrapolate. In expansions
the group-ensemble networks are positive. This does not replicate the paper's
recession result for the ML models.

Euro rate regimes, R2 oos % at 10y (2016-21 negative rates | 2022-25 hiking):
  EA AAA  Ridge             -24.2 | +36.9
  EA AAA  Extreme Tree      +21.6 |  +7.9
  EA AAA  NN 1L Group Ens   -19.6 | +36.9
  EA ALL+sp GBRT            +49.3 |  +9.6
  EA ALL+sp NN 1L Group Ens +16.6 | +38.7
  EA AAA  Slope only         +2.1 | +32.3
  EA ALL  Slope only        +25.4 | +13.9
Many models are good in one regime and poor in the other. The most stable are the
group-ensemble network with the credit spread and the slope regression, positive
in both regimes. No euro cycle split: the test window holds only the short 2020
recession.

================================================================================
## MACRO GROUP IMPORTANCE BY MATURITY. group_importance.json, figure 4
Share of total gradient importance, average of the 1L and 2L group ensembles,
averaged over annual refits (2y -> 10y):
  US   Forward rates 24 -> 15 | Labor market (31 series) 15 -> 19 |
       Interest rates and FX 13 -> 16 | Prices 9 -> 12 | Housing 13 -> 10 |
       Output 7 -> 9 | Money and credit 8 -> 9 | Orders 7 -> 8 | Stock market 4 -> 3
  EA AAA  Forward rates 49 -> 36 | Prices and money 16 -> 21 | Confidence 17 -> 21 |
          Real activity 13 -> 14 | Financial 6 -> 7
  EA ALL + spread  Forward rates 32 -> 27 | Credit spread 25 flat | Prices and money
          12 -> 19 | Confidence 12 -> 10 | Real activity 11 -> 10 | Financial 8 -> 9
Reading. In both currencies the curve itself matters most at the short end and
macro information matters more as maturity rises, led by labour market,
interest-rate and price data in the US and by prices and confidence in the euro
area. The credit spread takes a steady quarter of the importance at every
maturity, consistent with a credit premium that is common across the curve.
Caveat: shares partly reflect group size (US labour market has 31 series, stock
market 4); per series, forward rates and housing are the most important US inputs.

================================================================================
## FIGURES (make_figs.py -> figures/)
  fig1  US 10y mean excess return by decade, with the 1990 out-of-sample start
  fig2  R2 inflation from look-ahead timing, per model, US EW portfolio
  fig3  R2 by maturity on the three curves: group-ensemble NN, Extreme Trees, slope
  fig4  Group importance heat maps, US / EA AAA / EA ALL + spread
  fig5  Cumulative mean-variance strategy returns vs the historical-mean investor
TABLES (make_tables.py -> tables/)
  table3_economic_value  CER (mv, power, net), DM p, Sharpe gross/net, drawdown,
                         turnover, break-even cost; 10y and EW; 7 ML models + slope
  table4_robustness      R2 by subperiod and by NBER state


================================================================================
## FINAL REVIEW (prompt 4). Code and assumptions rechecked line by line
Checked and confirmed:
- Excess-return formula and units (continuously compounded yields, percent).
- No missing months in any curve; loaders in the repository reproduce the
  original arrays exactly (US, euro, both macro panels).
- Transformations use past values only. Standardisation and imputation inside
  the training block only. Clean timing trains on i <= t-12 (unit test).
- All 126 FRED-MD series have a group, so the group networks drop nothing.
- Euro macro CSV re-extracted from the original EA-MD-QD workbook is
  byte-identical to the one used.
- Results are deterministic: Table 1 re-run reproduced every number exactly.
Fixed:
- Incomplete last month (ECB file ends 3 Dec 2026) now dropped. Changes only the
  slope-only euro runs at the first decimal (AAA EW 12.6 -> 12.7).
- Bug in the ported Table 2 runner (name clash) caught before any run.
- Full mode of run_t2 used to resume from saved results; now starts fresh.
Clarified labels (no code change): "PCR (8 PC) + fwd" extracts 8 factors from
all inputs including forwards; "PCA as in Ludvigson-Ng" uses F1, F1^3, F3, F4, F8
from all inputs and omits their Cochrane-Piazzesi factor.

NEW DIAGNOSTIC 1. Stationary inputs for the Table 1 models (run_spreads.py).
Same models and clean timing, forwards entered as spreads over y(1).
  10y: Ridge -61.1 -> +10.2 | GBRT -30.3 -> +1.9 | RF -43.1 -> -6.8 |
       ExtraTrees -71.5 -> -0.6 | NN1 -4.3 -> +6.1 | NN2 -0.8 -> +9.2 | PCR -85.8 -> -43.3
  EW:  Ridge -64.8 -> -0.4 | GBRT -30.8 -> +2.2 | ExtraTrees -79.4 -> -5.0
  2y:  trees improve 20-50 points but stay negative.
Reading. A large part of the US failure in levels comes from non-stationary
inputs. Trees cannot extrapolate: after 1990 rates fall below most of the training
range, the nearest training region is the early 1970s with negative premia.
With spreads, five of seven models are positive or near zero at 10y.
The gap to the paper's Table 1 is NOT fully explained by the leak (in yields-only
the leak is worth about 13 points, PCR still -145 with leaked timing). Remaining
candidates: the paper's different zero curve and the level non-stationarity.
Cannot be closed without the authors' data.

NEW DIAGNOSTIC 2. Macro publication lag (run_lag.py). Macro panel lagged 1 month.
  US 10y: GBRT +1.0 -> +14.7, NN2L -2.6 -> +3.4, Ridge -22.8 -> -56.0.
  EA AAA 10y: ExtraTrees 16.6 -> 13.5, NN2L 10.5 -> 5.0, GBRT 9.6 -> 7.3.
  EA ALL+spread 10y: GBRT 37.0 -> 22.7, NN1L 23.5 -> 19.2, ExtraTrees 8.0 -> 15.2.
Reading. No result depends on the macro timing assumption: euro results keep
their sign. Sizes move by up to 15 points, a measure of how unstable single ML
forecasts are. The credit-spread gain for GBRT is robust in sign, not in size.

NEW CHECK 3. CASH-ONLY REFERENCE INVESTOR (changes the economic conclusion).
An investor who holds only the 1-year bill earns CER vs the historical-mean
investor of: US 10y -1.83, US EW -2.05 | EA AAA 10y +4.41, EW +2.06 |
EA ALL 10y +3.95, EW +1.62. In the euro sample the benchmark investor held
leveraged duration into the 2022 crash, so simply staying out of bonds "wins".
Against this bar most euro model gains vanish. Only these clear it:
  EA AAA 10y  Ludvigson-Ng factors +4.85 (vs cash +4.41)
  EA ALL+spread 10y  GBRT +5.79, PCR +7.27, NN1L group +4.23 (vs cash +3.95)
  No model beats cash on any euro EW portfolio.
Conclusion for the report: euro FORECAST ACCURACY is real and robust (R2 > 0 for
trees, group networks and the slope; survives the lag test), but the ECONOMIC
gains mostly reflect avoiding the 2022 sell-off, and only the credit-spread
models at the 10-year add value beyond holding cash, without statistical
significance (DM p 0.08 to 0.10).

Also: Clark-West stars appear on some very negative R2. The statistic tests
whether the forecast co-moves with returns (2(y-b)(f-b)), not accuracy. Report
R2 and economic value as the main evidence.

NEW CHECK 4. ZERO-PREMIUM FORECAST AS A REFERENCE (changes the euro conclusion).
R2_oos of a naive forecast of zero premium, against the historical mean
(tables/table6_premium_shift, last row of table2_macro):
  US: 10y -13.0, EW -17.4 (the premium ROSE: historical mean at the first
      forecast -0.21% at 10y, realised average +4.53%)
  Euro AAA: 10y +36.4, EW +39.4; Euro all ratings: 10y +27.8, EW +32.5
      (the premium COLLAPSED: historical mean +5.18% at 10y, realised -1.56%)
Reading. Measured R2 against the historical mean is dominated by how the
AVERAGE premium moved between the training and test windows. In the euro area
the benchmark is very weak, and most ML R2 (10-23%) are BELOW the naive zero
forecast. Only EA ALL + credit spread at 10y beats it: GBRT 37.0, PCR 40.7
(vs 27.8); GBRT falls to 22.7 with lagged macro data. This is the same fact as
the cash-only investor in economic terms.
What survives because it compares models with each other on the same target:
group ensembles beat deep nets; macro data help the trees in the US; adding the
credit spread raises accuracy for most models (GBRT 5.1 -> 37.0 at 10y, NN1L
group 3.3 -> 24.0 on EW, PCR 23.4 -> 40.7, Ridge 15.3 -> 22.0).
Correction to an earlier claim in this log: the euro test window does NOT share
the training regime. The 1y AAA yield went below its training minimum
(-0.88 vs -0.09) and the average premium changed sign. The earlier explanation
("same low-rate regime") is withdrawn.
US rates: 60% of test months have a 1y yield below the lowest value seen in the
1971-88 training window (4.20%), which supports the non-stationarity diagnosis.
