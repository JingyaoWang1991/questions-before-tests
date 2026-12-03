"""48_two_item_row.py -- paired contribution of the two-item strategy T vs background R.

Added for the Age and Ageing submission revision so that Table 2a can carry the
comparison the manuscript actually leads with (R -> T) on the same footing as the
prespecified tier contrasts: paired dAUC *and* paired dBrier with 1,000-resample
percentile intervals from the same participant-level bootstrap that refits both
models inside every resample.

T = R plus self-rated health (shlt) and stair-climbing difficulty (climb); R =
age, sex, education, hypertension, diabetes, heart disease, stroke. Deaths remain
non-cases for ADL discrimination; the Brier score is the three-state sum of
squared probability errors, not divided by three.

Estimation matches scripts/40_item_level_exploratory.py: unpenalised multinomial
logistic regression (sklearn LogisticRegression(C=1e6, solver='lbfgs')) fitted to
the same design matrix (indicator education, binary predictors with missing coded
0, continuous predictors standardised on the fitting rows only). Here the same
maximum-likelihood problem is solved with scipy's L-BFGS-B, because the archived
environment's scikit-learn binary no longer loads on this machine. The apparent
dAUC is therefore checked against results/item_level_exploratory.csv (model
R+SRH+climb) with a 5e-4 tolerance rather than bit-exact equality; the bootstrap
seed (20261103) and the resampling scheme are unchanged.

Output: results/two_item_row.csv
"""
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

warnings.filterwarnings('ignore')

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA = 'data'
RES = 'results'
SRCS = ['CHARLS', 'ELSA', 'HRS']
BIN = ('male', 'htn', 'dia', 'hrt', 'str', 'climb')

R = ['age', 'male', 'educ', 'htn', 'dia', 'hrt', 'str']
T = R + ['shlt', 'climb']
# The paired sample must be the questionnaire-complete one, so that the R -> T row
# sits on exactly the same participants as the R -> Q row in Table 2a.
SAMPLE = T + ['cesd_z']
NBOOT = 1000
SEED = 20261103
PENALTY = 1e6          # sklearn LogisticRegression(C=1e6)
TOL = 5e-4             # agreement gate against the published item-level run


def design(df, cols, stats=None):
    """Same design matrix construction as 40_item_level_exploratory.py."""
    X = pd.DataFrame(index=df.index)
    stats = {} if stats is None else stats
    for c in cols:
        v = pd.to_numeric(df[c], errors='coerce').astype(float)
        if c in BIN:
            X[c] = v.fillna(0.0)
        elif c == 'educ':
            X['educ_mid'] = (v == 2).astype(float)
            X['educ_high'] = (v == 3).astype(float)
        else:
            if stats is None or c not in stats:
                m, s = v.mean(), v.std(ddof=0)
                s = s if (s and s > 1e-9) else 1.0
                stats[c] = (m, s)
            m, s = stats[c]
            X[c] = (v - m) / s
    return X, stats


def _objective(theta, X, Y):
    W = theta.reshape(X.shape[1], 3)          # scipy passes one flat vector
    n_cls = W.shape[1]
    z = X @ W
    lse = logsumexp(z, axis=1)
    nll = float(np.sum(lse) - np.sum(z[np.arange(len(X)), Y]))
    P = np.exp(z - lse[:, None])
    grad = np.zeros_like(W)
    for c in range(n_cls):
        grad[:, c] = X.T @ (P[:, c] - (Y == c))
    nll += float(np.sum(W ** 2)) / (2 * PENALTY)
    grad += W / PENALTY
    return nll, grad.ravel()


def fit(X, y):
    Xd = np.column_stack([X.values, np.ones(len(X))])     # intercept last
    Y = y.astype(int)
    theta0 = np.zeros((Xd.shape[1], 3))
    res = minimize(_objective, theta0.ravel(), args=(Xd, Y), jac=True,
                   method='L-BFGS-B',
                   options=dict(maxiter=5000, ftol=1e-12, gtol=1e-8))
    return res.x.reshape(Xd.shape[1], 3), Xd


def proba(theta, Xd):
    z = Xd @ theta
    P = np.exp(z - logsumexp(z, axis=1)[:, None])
    return P


def brier(P, y):
    return float(np.mean(np.sum((P - np.eye(3)[y]) ** 2, axis=1)))


def auc(ybin, score):
    order = np.argsort(score, kind='mergesort')
    s, yy = score[order], ybin[order]
    n1 = yy.sum()
    n0 = len(yy) - n1
    ranks = np.empty(len(s), dtype=float)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[yy == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def block(df, label, nboot=NBOOT):
    sub = df.dropna(subset=SAMPLE).copy()
    y = sub.status.astype(int).values
    ybin = (y == 1).astype(int)
    Xr, _ = design(sub, R)
    Xt, _ = design(sub, T)
    thr, Xrd = fit(Xr, y)
    tht, Xtd = fit(Xt, y)
    Pr, Pt = proba(thr, Xrd), proba(tht, Xtd)
    auc_r, auc_t = auc(ybin, Pr[:, 1]), auc(ybin, Pt[:, 1])
    br_r, br_t = brier(Pr, y), brier(Pt, y)

    rng = np.random.default_rng(SEED)
    dauc, dbrier = [], []
    t0 = time.time()
    for _ in range(nboot):
        idx = rng.integers(0, len(sub), len(sub))
        ys = y[idx]
        yy = (ys == 1).astype(int)
        if yy.sum() < 20:
            continue
        b = sub.iloc[idx]
        Xbr, _ = design(b, R)
        Xbt, _ = design(b, T)
        th_r, Xbrd = fit(Xbr, ys)
        th_t, Xbtd = fit(Xbt, ys)
        Pbr, Pbt = proba(th_r, Xbrd), proba(th_t, Xbtd)
        dauc.append(auc(yy, Pbt[:, 1]) - auc(yy, Pbr[:, 1]))
        dbrier.append(brier(Pbt, ys) - brier(Pbr, ys))
    print(f'{label}: {nboot} resamples in {time.time() - t0:.0f}s', flush=True)

    a = np.asarray(dauc)
    b = np.asarray(dbrier)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    return dict(block=label, n=len(sub), events_dis=int((y == 1).sum()),
                events_dead=int((y == 2).sum()), auc_r=auc_r, auc_t=auc_t,
                dauc=auc_t - auc_r,
                dauc_lo=np.percentile(a, 2.5) if len(a) > 50 else np.nan,
                dauc_hi=np.percentile(a, 97.5) if len(a) > 50 else np.nan,
                dbrier=br_t - br_r,
                dbrier_lo=np.percentile(b, 2.5) if len(b) > 50 else np.nan,
                dbrier_hi=np.percentile(b, 97.5) if len(b) > 50 else np.nan,
                nboot_ok=len(a), seed=SEED)


def main():
    coh = {s: pd.read_parquet(f'{DATA}/cohort_{s}.parquet') for s in SRCS}
    for s in SRCS:
        coh[s]['src'] = s
    pooled = pd.concat(coh.values(), ignore_index=True)

    rows = [block(coh[s], s) for s in SRCS] + [block(pooled, 'POOLED')]
    out = pd.DataFrame(rows)
    out.to_csv(f'{RES}/two_item_row.csv', index=False)
    print(out.round(4).to_string(index=False))

    # Agreement gate against the published item-level decomposition.
    ref = pd.read_csv('results/item_level_exploratory.csv')
    ref = ref[ref.model == 'R+SRH+climb'].set_index('block')
    worst = 0.0
    for _, r in out.iterrows():
        e = ref.loc[r.block]
        for mine, theirs in [('dauc', 'dauc_vs_R'), ('dauc_lo', 'dauc_lo'),
                             ('dauc_hi', 'dauc_hi')]:
            gap = abs(float(r[mine]) - float(e[theirs]))
            worst = max(worst, gap)
            if gap > TOL:
                raise SystemExit(f'{r.block} {mine}: {r[mine]} vs {e[theirs]}')
    print(f'max |dAUC gap| vs item_level_exploratory.csv = {worst:.2e} '
          f'(tolerance {TOL})')


if __name__ == '__main__':
    main()
