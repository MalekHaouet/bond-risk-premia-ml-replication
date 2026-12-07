"""Model ladders. Mirrors Table 1 and Table 2 of the paper."""
import numpy as np
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                              GradientBoostingRegressor)
from backtest import PCR, PLS, Grid, LNSpec
from engine import NNEnsemble

import os
RS = 0
SEEDS, KEEP = 10, 5
# SMOKE=1 runs a tiny version of every ladder to check the pipeline end to end
SMOKE = os.environ.get('SMOKE') == '1'
if SMOKE:
    SEEDS, KEEP = 2, 1

def _smoke(d, keep):
    return {k: v for k, v in d.items() if k in keep} if SMOKE else d

def _ridge():  return Grid(lambda a: Ridge(alpha=a),
                           [dict(a=a) for a in (0.1, 1, 10, 100, 1000)])
def _lasso():  return Grid(lambda a: Lasso(alpha=a, max_iter=50000, tol=1e-3),
                           [dict(a=a) for a in (0.001, 0.01, 0.05, 0.1, 0.5)])
def _enet():   return Grid(lambda a, l1: ElasticNet(alpha=a, l1_ratio=l1, max_iter=50000, tol=1e-3),
                           [dict(a=a, l1=l1) for a in (0.001, 0.01, 0.1)
                            for l1 in (0.25, 0.5, 0.75)])
def _rf():     return Grid(lambda d, f: RandomForestRegressor(
                               n_estimators=200, max_depth=d, max_features=f,
                               random_state=RS, n_jobs=-1),
                           [dict(d=d, f=f) for d in (3, None) for f in (0.33, 1.0)])
def _xt():     return Grid(lambda d, f: ExtraTreesRegressor(
                               n_estimators=200, max_depth=d, max_features=f,
                               random_state=RS, n_jobs=-1),
                           [dict(d=d, f=f) for d in (3, None) for f in (0.33, 1.0)])
def _gbrt():   return Grid(lambda d, lr: GradientBoostingRegressor(
                               n_estimators=200, max_depth=d, learning_rate=lr,
                               subsample=0.8, random_state=RS),
                           [dict(d=d, lr=lr) for d in (1, 2) for lr in (0.01, 0.05)])

def _nn(blocks, direct=(), l2=1e-3):
    return lambda: NNEnsemble(n_seeds=SEEDS, keep=KEEP, blocks=blocks,
                              direct=direct, l2=l2, max_epochs=800, patience=40)


def ladder_yields(p):
    """Table 1. Predictors are the short rate and nine forward rates."""
    allc = list(range(p))
    return _smoke({
        'PCR (10 PC)':        lambda: PCR(10),
        'PCR (5 PC)':         lambda: PCR(5),
        'PCR (3 PC)':         lambda: PCR(3),
        'PCR-squared (3 PC)': lambda: PCR(3, square=True),
        'PLS (3 comp)':       lambda: PLS(3),
        'Ridge':              _ridge,
        'Lasso':              _lasso,
        'Elastic Net':        _enet,
        'Gradient Boosted Tree': _gbrt,
        'Random Forest':      _rf,
        'Extreme Tree':       _xt,
        'NN 1 Layer (3 nodes)':   _nn([(allc, [3])]),
        'NN 1 Layer (5 nodes)':   _nn([(allc, [5])]),
        'NN 2 Layer (3 nodes)':   _nn([(allc, [3, 3])]),
        'NN 3 Layer (3 nodes)':   _nn([(allc, [3, 3, 3])]),
    }, ('PCR (3 PC)', 'Ridge', 'NN 1 Layer (3 nodes)'))


def ladder_macro(n_fwd, groups):
    """Table 2. Predictors are the forward rates followed by the macro panel.
    Columns 0..n_fwd-1 are the curve, the rest are macro series with `groups`."""
    gs = sorted(set(str(g) for g in groups if str(g) not in ('0', '')))
    fwd = list(range(n_fwd))
    mac = list(range(n_fwd, n_fwd + len(groups)))
    gblocks = [([n_fwd + j for j in range(len(groups)) if str(groups[j]) == g], [1])
               for g in gs]
    gblocks = [(c, h) for c, h in gblocks if len(c) > 0]
    allm = mac
    return _smoke({
        'PCR (8 PC) + fwd':   lambda: PCR(8),
        'PCA as in Ludvigson-Ng': lambda: LNSpec(),
        'PLS (8 comp)':       lambda: PLS(8),
        'Ridge':              _ridge,
        'Lasso':              _lasso,
        'Elastic Net':        _enet,
        'Gradient Boosted Tree': _gbrt,
        'Random Forest':      _rf,
        'Extreme Tree':       _xt,
        'NN 1 Layer (32), fwd direct':      _nn([(allm, [32])], direct=fwd),
        'NN 2 Layer (32,16), fwd direct':   _nn([(allm, [32, 16])], direct=fwd),
        'NN 3 Layer (32,16,8), fwd direct': _nn([(allm, [32, 16, 8])], direct=fwd),
        'NN 1 Layer (32), fwd net':         _nn([(allm, [32]), (fwd, [3])]),
        'NN 2 Layer (32,16), fwd net':      _nn([(allm, [32, 16]), (fwd, [3])]),
        'NN 1L Group Ensem, fwd net':       _nn(gblocks + [(fwd, [3])]),
        'NN 2L Group Ensem, fwd net':       _nn([(c, [2, 1]) for c, _ in gblocks]
                                               + [(fwd, [3, 3])]),
    }, ('Ridge', 'Gradient Boosted Tree', 'NN 1L Group Ensem, fwd net'))
