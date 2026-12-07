"""Self-checks for the core machinery. Run: python src/tests.py
Each test builds data where the right answer is known and checks the code finds it."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from engine import GroupedMLP, NNEnsemble
import backtest as B
import portfolio as P


def test_network_learns_linear_and_nonlinear():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1500, 6))
    for name, y in [('linear', X[:, 0] + 0.5 * X[:, 1]),
                    ('nonlinear', np.maximum(X[:, 0], 0) + 0.5 * X[:, 1] ** 2)]:
        net = NNEnsemble(n_seeds=4, keep=2, blocks=[(range(6), [16, 8])], l2=1e-4, lr=1e-2,
                         max_epochs=600, patience=60)
        net.fit(X[:1000], y[:1000], X[1000:1200], y[1000:1200])
        r2 = 1 - np.mean((net.predict(X[1200:]) - y[1200:]) ** 2) / np.var(y[1200:])
        assert r2 > 0.8, (name, r2)
        print(f'  network fits {name} target, test R2 = {r2:.3f}')


def test_importance_ranks_inputs():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(1500, 6))
    y = 0.5 * X[:, 0] + 1.0 * X[:, 1] + 0.25 * X[:, 2]
    net = GroupedMLP(blocks=[([0, 1, 2], [4]), ([3, 4, 5], [4])], l2=1e-4, seed=0)
    net.fit(X[:1200], y[:1200], X[1200:], y[1200:])
    g = net.gradient_importance(X[:1200])
    assert np.argmax(g) == 1 and g[1] > g[0] > g[2] > max(g[3:]), g
    print('  gradient importance recovers the true ranking', np.round(g / g.max(), 2))


def test_backtest_never_looks_ahead():
    """A model that records the last training index it was given. With clean
    timing it must never see a pair whose return ends after the forecast date."""
    seen = []
    class Spy:
        def fit(self, Xtr, ytr, Xva, yva):
            self.n = len(ytr) + len(yva); return self
        def predict(self, X):
            seen.append(self.n); return np.zeros(len(X))
    T = 300
    X = np.arange(T, dtype=float).reshape(-1, 1); Y = np.ones(T)
    out = B.run(X, Y, 120, {'spy': Spy}, refit_every=12)
    starts = list(range(120, T - 12, 12))
    for t, n in zip(starts, seen):
        assert n == t - 12 + 1, (t, n)      # pairs i = 0 .. t-12
    seen.clear()
    B.run(X, Y, 120, {'spy': Spy}, refit_every=12, leak=True)
    for t, n in zip(starts, seen):
        assert n == t + 1
    print('  clean timing trains on i <= t-12; leaked timing on i <= t (as intended)')


def test_portfolio_ranks_forecasts():
    rng = np.random.default_rng(0); T = 400
    x = np.convolve(rng.normal(size=T), np.ones(6) / 6, 'same')
    y = 2 + 3 * x + rng.normal(scale=2, size=T)
    mask = np.zeros(T, bool); mask[150:388] = True
    hb = P.expanding_mean_bench(y / 100) * 100
    bench = np.where(mask, hb, np.nan)
    good = P.evaluate(y, np.where(mask, 2 + 3 * x, np.nan), bench, mask)['cer']
    same = P.evaluate(y, bench, bench, mask)['cer']
    noise = P.evaluate(y, np.where(mask, 2 + 3 * rng.normal(size=T), np.nan), bench, mask)['cer']
    assert good > same == 0 > noise, (good, same, noise)
    print(f'  CER informative {good:+.2f} > benchmark {same:+.2f} > noise {noise:+.2f}')


def test_r2_and_clark_west():
    rng = np.random.default_rng(2); n = 400
    s = rng.normal(size=n); y = s + rng.normal(size=n)
    b = np.zeros(n)
    assert B.r2_oos(y, b, s) > 0.3 and B.clark_west(y, b, s)[1] < 0.01
    assert abs(B.r2_oos(y, b, b)) < 1e-12
    print('  R2_oos and Clark-West behave as expected')


if __name__ == '__main__':
    for f in [test_network_learns_linear_and_nonlinear, test_importance_ranks_inputs,
              test_backtest_never_looks_ahead, test_portfolio_ranks_forecasts,
              test_r2_and_clark_west]:
        print(f.__name__); f()
    print('ALL TESTS PASSED')
