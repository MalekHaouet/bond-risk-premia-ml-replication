"""Economic value of the forecasts. Section 6 of the paper, plus the metrics the
course rubric names explicitly (Sharpe, drawdown, turnover, transaction costs).

Conventions follow the paper. Risk aversion gamma = 5. The conditional variance
is the exponentially weighted estimator of Thornton and Valente (2012) with
decay 0.05, built only from forecast errors that are REALISED at decision time.
Because the target is a 12-month return, the error of the forecast made at
month j is only known at month j + 12. Weights are clipped to [-1, 2].

Timing fix (logged in FINDINGS.md): a first version used errors up to j = t-1,
which leaks 11 months of future returns into the risk estimate. This version
uses errors up to j = t-12 only.
"""
import numpy as np
from math import erf, sqrt

GAMMA = 5.0
DECAY = 0.05
WLO, WHI = -1.0, 2.0
COST_BPS = 5.0          # cost per unit of notional traded, in basis points
H = 12                  # holding period in months


def expanding_mean_bench(y):
    """Historical-mean forecast at every month t using returns realised by t
    (observations i <= t - 12). Same rule as the backtest benchmark."""
    out = np.full(len(y), np.nan)
    for t in range(len(y)):
        past = y[:max(t - H + 1, 0)]
        past = past[np.isfinite(past)]
        if len(past) >= 24:
            out[t] = past.mean()
    return out


def ew_variance_realised(err, decay=DECAY, h=H):
    """err[j] is the forecast error for the forecast made at month j.
    Variance at month t uses err[0 .. t-h] only (realised errors)."""
    n = len(err); out = np.full(n, np.nan)
    for t in range(n):
        e = err[:max(t - h + 1, 0)]
        e = e[np.isfinite(e)][::-1]                 # most recent first
        if len(e) >= 12:
            w = decay * np.exp(-decay * np.arange(len(e)))
            out[t] = float(np.sum(w * e ** 2) / np.sum(w))
    return out


def mv_weights(f, var, gamma=GAMMA):
    return np.clip(f / (gamma * var), WLO, WHI)


def power_weights(f, var, gamma=GAMMA):
    """Campbell and Viceira (2004) log-normal approximation."""
    return np.clip((f + var / 2.0) / (gamma * var), WLO, WHI)


def _sharpe(r):
    r = r[np.isfinite(r)]
    return float(r.mean() / r.std()) if len(r) > 2 and r.std() > 0 else np.nan


def dm_test(d, lags=18):
    """Diebold-Mariano with Newey-West variance on a loss/utility differential.
    Returns t-stat and one-sided p-value for mean(d) > 0."""
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    n = len(d); mu = d.mean(); e = d - mu
    s = (e @ e) / n
    for L in range(1, min(lags, n - 1) + 1):
        s += 2 * (1 - L / (lags + 1)) * ((e[L:] @ e[:-L]) / n)
    t = mu / np.sqrt(max(s, 1e-18) / n)
    return float(t), float(0.5 * (1 - erf(t / sqrt(2))))


def evaluate(y, fcst, bench, mask, kind='mv', gamma=GAMMA, cost_bps=COST_BPS):
    """y, fcst, bench are full-length arrays in PERCENT (log excess returns).
    mask marks the out-of-sample decision months.

    Before the OOS window the model has no forecasts, so its error history is
    seeded with the historical-mean errors, which are known in real time.
    """
    y = np.asarray(y, float) / 100.0
    hist = expanding_mean_bench(y)
    f = np.where(mask, np.asarray(fcst, float) / 100.0, hist)
    b = np.where(mask, np.asarray(bench, float) / 100.0, hist)

    var_f = ew_variance_realised(y - f)
    var_b = ew_variance_realised(y - b)
    wf = power_weights if kind == 'power' else mv_weights

    v = mask & np.isfinite(var_f) & np.isfinite(var_b) & np.isfinite(y) \
        & np.isfinite(f) & np.isfinite(b)
    idx = np.where(v)[0]
    w_f = wf(f[idx], var_f[idx], gamma)
    w_b = wf(b[idx], var_b[idx], gamma)
    yy = y[idx]
    r_f, r_b = w_f * yy, w_b * yy
    u_f = r_f - 0.5 * gamma * w_f ** 2 * var_f[idx]
    u_b = r_b - 0.5 * gamma * w_b ** 2 * var_b[idx]

    dw_f = np.concatenate([[0.0], np.abs(np.diff(w_f))])
    dw_b = np.concatenate([[0.0], np.abs(np.diff(w_b))])
    c = cost_bps / 1e4
    rn_f, rn_b = r_f - c * dw_f, r_b - c * dw_b

    cer = (u_f.mean() - u_b.mean()) * 100
    cer_net = ((u_f - c * dw_f).mean() - (u_b - c * dw_b).mean()) * 100
    t, p = dm_test(u_f - u_b)

    # Break-even cost: bps per unit traded that wipes out the CER gain
    extra_turn = dw_f.mean() - dw_b.mean()
    be = (cer / 100) / extra_turn * 1e4 if (cer > 0 and extra_turn > 0) else (
        np.inf if cer > 0 else np.nan)

    # Max drawdown on the non-overlapping annual sequence (one position a year)
    ann = r_f[::H]; cum = np.cumsum(ann)
    dd = float(np.min(cum - np.maximum.accumulate(np.concatenate([[0], cum]))[1:])) \
        if len(cum) > 1 else np.nan
    annb = r_b[::H]; cumb = np.cumsum(annb)
    ddb = float(np.min(cumb - np.maximum.accumulate(np.concatenate([[0], cumb]))[1:])) \
        if len(cumb) > 1 else np.nan

    return dict(cer=float(cer), cer_net=float(cer_net), dm_t=t, dm_p=p,
                sharpe=_sharpe(r_f), sharpe_net=_sharpe(rn_f),
                sharpe_bench=_sharpe(r_b), sharpe_bench_net=_sharpe(rn_b),
                maxdd=dd * 100, maxdd_bench=ddb * 100,
                turnover=float(dw_f.mean()), turnover_bench=float(dw_b.mean()),
                breakeven_bps=float(be), mean_w=float(w_f.mean()),
                n=int(len(idx)), idx=idx, r_f=r_f, r_b=r_b)
