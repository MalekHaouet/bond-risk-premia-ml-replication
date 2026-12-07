"""Expanding-window pseudo out-of-sample engine.

THE TIMING RULE. X[i] is observable at month i. Y[i] is the one-year excess
return earned from i to i+12, realised only at i+12. At forecast origin t the
training set is therefore {(X[i], Y[i]) : i <= t-12} and the historical-mean
benchmark is mean{Y[i] : i <= t-12}. Nothing dated after t-12 is ever touched.
This is the leak the paper's corrigendum corrected, so the engine takes a
`leak` switch that reproduces the biased version for the robustness table.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge, Lasso, ElasticNet, LinearRegression
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                              GradientBoostingRegressor)
from engine import NNEnsemble

VAL_FRAC = 0.15          # paper: 85% training, 15% validation, in time order


# --------------------------------------------------------------------------- 
# model wrappers: every one exposes fit(Xtr,ytr,Xva,yva) and predict(X)
# ---------------------------------------------------------------------------
class PCR:
    def __init__(self, k, square=False): self.k, self.square = k, square
    def fit(self, Xtr, ytr, Xva, yva):
        self.p = PCA(n_components=self.k).fit(Xtr)
        Z = self._z(Xtr); self.m = LinearRegression().fit(Z, ytr); return self
    def _z(self, X):
        Z = self.p.transform(X)
        return np.hstack([Z, Z ** 2]) if self.square else Z
    def predict(self, X): return self.m.predict(self._z(X))

class PLS:
    def __init__(self, k): self.k = k
    def fit(self, Xtr, ytr, Xva, yva):
        self.m = PLSRegression(n_components=self.k, scale=False).fit(Xtr, ytr); return self
    def predict(self, X): return self.m.predict(X).ravel()

class LNSpec:
    """Ludvigson and Ng (2009) specification, F1, F1^3, F3, F4, F8 plus extras."""
    def fit(self, Xtr, ytr, Xva, yva):
        self.p = PCA(n_components=8).fit(Xtr)
        self.m = LinearRegression().fit(self._z(Xtr), ytr); return self
    def _z(self, X):
        F = self.p.transform(X)
        return np.column_stack([F[:, 0], F[:, 0] ** 3, F[:, 2], F[:, 3], F[:, 7]])
    def predict(self, X): return self.m.predict(self._z(X))

class Grid:
    """Fit each configuration on the training block, pick by validation MSE.
    The selected model is the one trained on the training block only, so the
    validation data never enters estimation."""
    def __init__(self, maker, grid): self.maker, self.grid = maker, grid
    def fit(self, Xtr, ytr, Xva, yva):
        best, bm, bp = np.inf, None, None
        for g in self.grid:
            m = self.maker(**g).fit(Xtr, ytr)
            e = float(np.mean((m.predict(Xva) - yva) ** 2))
            if e < best: best, bm, bp = e, m, g
        self.m, self.params_, self.val_mse_ = bm, bp, best; return self
    def predict(self, X): return self.m.predict(X)


def pcr_on_macro(k):
    """Factor model on the macro block only, forwards entering in levels."""
    class _M:
        def fit(s, Xtr, ytr, Xva, yva, n_fwd=None):
            s.nf = n_fwd
            s.p = PCA(n_components=k).fit(Xtr[:, n_fwd:])
            s.m = LinearRegression().fit(s._z(Xtr), ytr); return s
        def _z(s, X):
            return np.hstack([X[:, :s.nf], s.p.transform(X[:, s.nf:])])
        def predict(s, X): return s.m.predict(s._z(X))
    return _M()


# --------------------------------------------------------------------------- 
def newey_west_t(f, lags=18):
    """t-stat of the mean of f with HAC standard error (Newey and West 1987).
    Overlapping annual returns sampled monthly need lags >= 11."""
    f = np.asarray(f, float); n = len(f); mu = f.mean(); e = f - mu
    g0 = (e @ e) / n; s = g0
    for L in range(1, lags + 1):
        gl = (e[L:] @ e[:-L]) / n
        s += 2 * (1 - L / (lags + 1)) * gl
    se = np.sqrt(max(s, 1e-18) / n)
    return mu / se


def clark_west(y, f_bench, f_model, lags=18):
    """MSPE-adjusted statistic, Clark and West (2007). One-sided p-value for
    H0: R2_oos <= 0 against H1: R2_oos > 0."""
    from math import erf, sqrt
    fhat = (y - f_bench) ** 2 - ((y - f_model) ** 2 - (f_bench - f_model) ** 2)
    t = newey_west_t(fhat, lags)
    p = 0.5 * (1 - erf(t / sqrt(2)))
    return t, p


def r2_oos(y, f_bench, f_model):
    return 1 - np.sum((y - f_model) ** 2) / np.sum((y - f_bench) ** 2)


# --------------------------------------------------------------------------- 
def run(X, Y, t_start, models, refit_every=12, groups=None, n_fwd=None,
        leak=False, verbose=False):
    """Expanding-window forecasts.

    X (T,p) features observable at each month. Y (T,) target realised 12 months
    later. t_start: first forecast origin. Returns dict name -> forecast array
    (nan outside the evaluation window), plus the benchmark and the mask.
    """
    T = len(Y)
    t_end = T - 12                      # last origin whose Y is observable
    origins = list(range(t_start, t_end))
    preds = {k: np.full(T, np.nan) for k in models}
    bench = np.full(T, np.nan)
    extras = {k: [] for k in models}

    n_imputed, n_cells = [0], [0]
    schedule = list(range(t_start, t_end, refit_every))
    for si, t in enumerate(schedule):
        t_next = schedule[si + 1] if si + 1 < len(schedule) else t_end
        cut = t if leak else t - 12            # last usable training index
        idx = np.array([i for i in range(cut + 1) if np.isfinite(Y[i])])
        if len(idx) < 60: continue
        nva = max(12, int(round(VAL_FRAC * len(idx))))
        itr, iva = idx[:-nva], idx[-nva:]
        # Standardise and impute on the TRAINING block only. A missing value
        # becomes the training-block mean of its series, which is exactly zero
        # after standardisation. Series absent for part of the history (ACOGNO
        # starts in 1992) therefore contribute no information before they exist
        # instead of deleting those months from the panel.
        mu = np.nanmean(X[itr], 0); sd = np.nanstd(X[itr], 0)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        sd = np.where(np.isfinite(sd) & (sd > 1e-12), sd, 1.0)
        def _prep(A):
            Z = (A - mu) / sd
            return np.where(np.isfinite(Z), Z, 0.0)
        Xtr, Xva = _prep(X[itr]), _prep(X[iva])
        n_imputed[0] += int(np.sum(~np.isfinite(X[itr])))
        n_cells[0] += int(X[itr].size)
        ytr, yva = Y[itr], Y[iva]
        blk = np.arange(t, t_next)
        Xb = _prep(X[blk])
        for name, maker in models.items():
            m = maker()
            try:
                if hasattr(m, 'fit') and 'n_fwd' in getattr(m.fit, '__code__', type('x',(),{'co_varnames':()})).co_varnames:
                    m.fit(Xtr, ytr, Xva, yva, n_fwd=n_fwd)
                else:
                    m.fit(Xtr, ytr, Xva, yva)
                preds[name][blk] = m.predict(Xb)
                if hasattr(m, 'gradient_importance'):
                    extras[name].append(m.gradient_importance(Xtr))
            except Exception as e:
                if verbose: print('  !', name, 'failed at', t, type(e).__name__, e)
        if verbose: print(f'  origin {t:4d} train={len(itr)} val={len(iva)} block={len(blk)}')

    for t in origins:
        cut = t if leak else t - 12
        hist = Y[:cut + 1][np.isfinite(Y[:cut + 1])]
        if len(hist): bench[t] = hist.mean()

    mask = np.zeros(T, bool); mask[origins] = True
    for k in preds: mask &= np.isfinite(preds[k])
    mask &= np.isfinite(bench) & np.isfinite(Y)
    return dict(preds=preds, bench=bench, mask=mask,
                n_origins=len(schedule),
                imputed_share=(n_imputed[0] / max(n_cells[0], 1)),
                importance={k: (np.mean(v, 0) if v else None) for k, v in extras.items()})


class Shrink:
    """Prevailing-mean shrinkage wrapper.

    Real-time return forecasts are notoriously over-dispersed, and Campbell and
    Thompson (2008) show that disciplining them towards the historical mean
    raises out-of-sample accuracy. We forecast

        f = w * model(x) + (1 - w) * mean(y_train)

    choosing w on the VALIDATION block only, from a fixed grid, so the weight is
    never selected on test data. w = 1 recovers the unrestricted model, so the
    wrapper can only help if the validation block says it helps.
    """
    GRID = (0.0, 0.25, 0.5, 0.75, 1.0)

    def __init__(self, maker, grid=None):
        self.maker, self.grid = maker, grid or self.GRID

    def fit(self, Xtr, ytr, Xva, yva):
        self.m = self.maker().fit(Xtr, ytr, Xva, yva)
        self.mu = float(np.mean(ytr))
        pv = self.m.predict(Xva)
        errs = [(np.mean((w * pv + (1 - w) * self.mu - yva) ** 2), w) for w in self.grid]
        self.w = min(errs)[1]
        self.val_mse_ = min(errs)[0]
        return self

    def predict(self, X):
        return self.w * self.m.predict(X) + (1 - self.w) * self.mu

    def __getattr__(self, k):
        if k in ('gradient_importance', 'gradient_at_mean'):
            return getattr(self.__dict__['m'], k)
        raise AttributeError(k)
