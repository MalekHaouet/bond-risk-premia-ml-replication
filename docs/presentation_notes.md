# Defence notes (3-minute slot, 2-minute talk)

## Talk, about 260 words, 2 minutes

**What and why (20 s).** I replicated Bianchi, Büchner and Tamoni (2021). They claim machine
learning can forecast what long-term government bonds earn over the next year, the bond risk
premium. That matters for any investor deciding how much interest-rate risk to hold.

**What I did (30 s).** I rebuilt their models from the paper, sixteen of them, from
regressions to neural networks that give each group of macro data its own small network.
I applied one strict rule. A forecast may only learn from returns already known on the forecast
date. Then I extended the study to euro-area government bonds and tested whether credit risk
adds information.

**What I found (55 s).** First, the paper's ranking of models replicates, its accuracy does not.
Its original timing let models peek at returns up to eleven months ahead, and that inflated the
most flexible networks by up to 224 points of R². Second, in the euro area the models look
strong, but the euro premium collapsed after 2016, so even a naive forecast of zero beats the
paper's benchmark. The common lesson is that measured accuracy mostly reflects how the average
premium moved between the training years and the test years. Third, the one robust result is that
euro credit spreads carry real information about future bond returns.

**So what (15 s).** For a fund manager, use simple stationary signals like the slope and the
credit spread, always compare against naive benchmarks such as cash, and never trust a backtest
without checking its timing.

## Likely questions

**Why do your numbers differ from the paper?** Three reasons, each measured. The timing rule
(Figures 1 and 2), the shift in the average premium after the 1970s (Figure 3, Table 5), and rate
levels that drift outside the training range. Switching to stationary forward spreads lifts ridge
from −61 to +10 percent at ten years (Table 3). The rest is likely their own yield data and their
larger ensembles.

**Is the timing rule too strict?** No. The return earned from t to t+12 only exists at t+12.
Training on it at t is information nobody had. The unit test in `src/tests.py` checks the rule.

**Why is the euro result not a success?** The historical mean was +5.2 percent at the first
forecast, realised returns averaged −1.6 percent. A forecast of zero scores 36 percent R²,
higher than any ML model on the AAA curve. Economically, holding cash beat the benchmark investor
by 4.4 percent a year. Only credit-spread models at ten years beat both naive bars.

**How do you know the credit-spread result is real?** It compares each model with and without
the spread on the same target, so the benchmark does not matter. Gradient boosting goes from 5.1
to 37.0 percent, the group network from 3.3 to 24.0. It keeps its sign with lagged macro data,
but the size falls (37.0 to 22.7), so I report it as robust in sign and not in size.

**Transaction costs?** Turnover is low. Break-even costs are hundreds of basis points per unit
traded, against a few basis points in practice. Costs do not change any conclusion.

**What would you do with more time?** Real-time macro vintages, the authors' yield data, monthly
re-estimation with 100 network starts, and euro member-country curves where credit premia are larger.

**Did you write the code yourself?** Yes, an independent re-implementation from the paper's
description, with numpy networks, validated by known-answer tests. Claude assisted with coding,
debugging and drafting, as acknowledged on the cover.

## On the day (3-minute slot)

1. Open the manuscript PDF or your slides on the classroom computer.
2. Keep the Colab link ready (it is on the manuscript cover). If there is time for a demo, open it,
   click Runtime > Run all, then "Run anyway" on Colab's GitHub warning. Quick mode finishes in
   about one minute and prints ALL TESTS PASSED, then shows every table and figure.
3. The figure to point at is Figure 3: the euro benchmark kept forecasting +4 percent while bonds
   lost 1.6 percent a year. It carries the main message in one picture.
