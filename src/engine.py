"""
Core engine for the replication of Bianchi, Buchner and Tamoni (2021),
"Bond Risk Premia with Machine Learning", RFS 34(2), 1046-1089.

Design principles, all driven by the paper and by leakage control.

1. TIMING. Features X[i] are observable at month i. The target Y[i] is the one-year
   holding period excess return earned from month i to month i+12, so it is only
   REALISED at i+12. At a forecast origin t we may therefore train only on pairs
   (X[i], Y[i]) with i + 12 <= t, that is i <= t-12. The same cut applies to the
   historical mean benchmark. Using pairs with i > t-12 is the look-ahead error the
   paper's own corrigendum (RFS 34(2), 1090-1103) was issued to correct.

2. SCALING AND FACTORS are fit on the training block only, never on the full sample.

3. VALIDATION is the last 15 percent of the training pairs, kept in time order and
   never shuffled, exactly as in section 3.3 of the paper.
"""
import numpy as np
from dataclasses import dataclass, field

# ----------------------------------------------------------------------------- 
# Numpy MLP with grouped inputs. One class covers every network in the paper.
# -----------------------------------------------------------------------------
class GroupedMLP:
    """Feed-forward net whose input is partitioned into blocks.

    Each block g gets its own stack of hidden layers producing a small
    representation h_g. The h_g are concatenated, together with any `direct`
    columns that bypass the hidden layers, and fed to a linear output layer.

    This reproduces all three architectures of the paper with one object.
      standard MLP            -> one block holding every column
      "fwd rates direct"      -> block(macro,[32]) + direct(forward rates)
      "fwd rates net"         -> block(macro,[32]) + block(forwards,[3])
      "group ensembling"      -> block per macro category + block(forwards,[3])
    """

    def __init__(self, blocks, direct=(), l2=1e-3, lr=1e-2, max_epochs=800,
                 patience=40, seed=0):
        # blocks: list of (column_index_array, [hidden sizes])
        self.blocks = [(np.asarray(c, dtype=int), list(h)) for c, h in blocks]
        self.direct = np.asarray(direct, dtype=int)
        self.l2, self.lr = l2, lr
        self.max_epochs, self.patience = max_epochs, patience
        self.seed = seed

    # -- parameter init (He normal, as in the paper's appendix E.4) ------------
    def _init(self, rng):
        self.W, self.b = [], []
        rep = 0
        for cols, hid in self.blocks:
            dims = [len(cols)] + hid
            Ws, bs = [], []
            for a, bdim in zip(dims[:-1], dims[1:]):
                Ws.append(rng.normal(0, np.sqrt(2.0 / a), size=(a, bdim)))
                bs.append(np.zeros(bdim))
            self.W.append(Ws); self.b.append(bs)
            rep += dims[-1]
        rep += len(self.direct)
        self.Wo = rng.normal(0, np.sqrt(2.0 / max(rep, 1)), size=(rep, 1))
        self.bo = np.zeros(1)

    def _forward(self, X, cache=False):
        reps, caches = [], []
        for gi, (cols, hid) in enumerate(self.blocks):
            a = X[:, cols]
            acts = [a]
            for Wi, bi in zip(self.W[gi], self.b[gi]):
                z = a @ Wi + bi
                a = np.maximum(z, 0.0)
                acts.append(a)
            reps.append(a)
            if cache: caches.append(acts)
        if len(self.direct): reps.append(X[:, self.direct])
        R = np.concatenate(reps, axis=1) if reps else np.zeros((X.shape[0], 0))
        yhat = R @ self.Wo + self.bo
        return (yhat, R, caches) if cache else yhat

    def fit(self, X, y, Xv, yv):
        rng = np.random.default_rng(self.seed)
        self._init(rng)
        y = y.reshape(-1, 1); yv = yv.reshape(-1, 1)
        n = X.shape[0]
        params = [self.Wo, self.bo] + [w for Ws in self.W for w in Ws] + \
                 [bb for bs in self.b for bb in bs]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1, b2, eps = 0.9, 0.999, 1e-8
        best, best_state, bad = np.inf, None, 0
        for ep in range(1, self.max_epochs + 1):
            yhat, R, caches = self._forward(X, cache=True)
            err = (yhat - y) / n                              # dL/dyhat
            gWo = R.T @ err + 2 * self.l2 * self.Wo
            gbo = err.sum(axis=0)
            dR = err @ self.Wo.T
            gW = [[None] * len(Ws) for Ws in self.W]
            gb = [[None] * len(bs) for bs in self.b]
            off = 0
            for gi, (cols, hid) in enumerate(self.blocks):
                width = hid[-1] if hid else len(cols)
                d = dR[:, off:off + width]; off += width
                acts = caches[gi]
                for li in range(len(self.W[gi]) - 1, -1, -1):
                    d = d * (acts[li + 1] > 0)
                    gW[gi][li] = acts[li].T @ d + 2 * self.l2 * self.W[gi][li]
                    gb[gi][li] = d.sum(axis=0)
                    d = d @ self.W[gi][li].T
            grads = [gWo, gbo] + [g for gs in gW for g in gs] + \
                    [g for gs in gb for g in gs]
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = b1 * m[i] + (1 - b1) * g
                v[i] = b2 * v[i] + (1 - b2) * g * g
                p -= self.lr * (m[i] / (1 - b1 ** ep)) / (np.sqrt(v[i] / (1 - b2 ** ep)) + eps)
            if ep % 5 == 0 or ep == 1:
                mse = float(np.mean((self._forward(Xv) - yv) ** 2))
                if mse < best - 1e-12:
                    best, bad = mse, 0
                    best_state = ([[w.copy() for w in Ws] for Ws in self.W],
                                  [[bb.copy() for bb in bs] for bs in self.b],
                                  self.Wo.copy(), self.bo.copy())
                else:
                    bad += 5
                    if bad >= self.patience: break
        if best_state is not None:
            self.W, self.b, self.Wo, self.bo = best_state
        self.val_mse_ = best
        return self

    def predict(self, X):
        return self._forward(X).ravel()

    def gradient_at_mean(self, Xtrain):
        """Equation (7) of the paper: |d yhat / d x_i| evaluated at the in-sample
        mean of the inputs. Computed analytically, not by finite differences."""
        xm = Xtrain.mean(axis=0, keepdims=True)
        g = np.zeros(Xtrain.shape[1])
        _, _, caches = self._forward(xm, cache=True)
        off = 0
        for gi, (cols, hid) in enumerate(self.blocks):
            width = hid[-1] if hid else len(cols)
            d = self.Wo[off:off + width, :].T            # (1, width)
            off += width
            acts = caches[gi]
            for li in range(len(self.W[gi]) - 1, -1, -1):
                d = d * (acts[li + 1] > 0)
                d = d @ self.W[gi][li].T
            g[cols] += np.abs(d).ravel()
        for j, c in enumerate(self.direct):
            g[c] += abs(float(self.Wo[off + j, 0]))
        return g


    def gradient_importance(self, X):
        """Mean absolute sensitivity |d yhat / d x_j| averaged over the rows of X.

        The paper evaluates the gradient at the in-sample mean of the inputs
        (its equation 7). With one ReLU node per group that single point can sit
        in the inactive region, where the derivative is exactly zero and the
        measure is degenerate. We therefore average the absolute gradient over
        every training observation, which is the same sensitivity concept
        evaluated over the support of the data instead of at one point. The
        point-wise version is kept as `gradient_at_mean` for comparison.
        """
        n, p = X.shape
        g = np.zeros(p)
        _, _, caches = self._forward(X, cache=True)
        off = 0
        for gi, (cols, hid) in enumerate(self.blocks):
            width = hid[-1] if hid else len(cols)
            d = np.tile(self.Wo[off:off + width, :].T, (n, 1))   # (n, width)
            off += width
            acts = caches[gi]
            for li in range(len(self.W[gi]) - 1, -1, -1):
                d = d * (acts[li + 1] > 0)
                d = d @ self.W[gi][li].T
            g[cols] += np.abs(d).mean(axis=0)
        for j, c in enumerate(self.direct):
            g[c] += abs(float(self.Wo[off + j, 0]))
        return g


class NNEnsemble:
    """Average of several GroupedMLPs trained from different seeds.

    The paper trains 100 networks per origin and averages the 10 with the lowest
    validation loss (appendix E.4). We train `n_seeds` and average the best
    `keep`, a documented reduction forced by single-machine compute.
    """
    def __init__(self, n_seeds=10, keep=5, **kw):
        self.n_seeds, self.keep, self.kw = n_seeds, keep, kw

    def fit(self, X, y, Xv, yv):
        nets = []
        for s in range(self.n_seeds):
            nets.append(GroupedMLP(seed=s, **self.kw).fit(X, y, Xv, yv))
        nets.sort(key=lambda m: m.val_mse_)
        self.nets_ = nets[:self.keep]
        self.val_mse_ = float(np.mean([m.val_mse_ for m in self.nets_]))
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.nets_], axis=0)

    def gradient_at_mean(self, Xtr):
        return np.mean([m.gradient_at_mean(Xtr) for m in self.nets_], axis=0)

    def gradient_importance(self, Xtr):
        return np.mean([m.gradient_importance(Xtr) for m in self.nets_], axis=0)
