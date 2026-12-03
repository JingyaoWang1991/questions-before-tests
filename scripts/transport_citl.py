"""transport_citl.py — corrected calibration-in-the-large for external transport.

Replaces the previous metric `logit(mean(y)) - mean(logit(p))` with the standard
fixed-slope-1 intercept: solve for a in  mean(expit(a + logit(p))) = mean(y).

Models are trained leave-one-source-out (two cohorts) and applied unchanged to
the third. Bootstrap resamples the receiving cohort only, with the trained model
held fixed, so the interval describes transport uncertainty at that sample size.

Writes results/transport_v2.csv and results/transport_ci_v2.csv.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
RES = ROOT / 'results'
RES.mkdir(exist_ok=True)

RNG = np.random.default_rng(20261103)
SRCS = ['CHARLS', 'ELSA', 'HRS']
BIN = ('male', 'htn', 'dia', 'hrt', 'str', 'climb', 'cesd_z')
STRAT = {
    'R': ['age', 'male', 'educ', 'htn', 'dia', 'hrt', 'str'],
    'Q': ['age', 'male', 'educ', 'htn', 'dia', 'hrt', 'str', 'shlt', 'cesd_z', 'climb'],
    'E3': ['age', 'male', 'educ', 'htn', 'dia', 'hrt', 'str', 'shlt', 'cesd_z',
           'climb', 'grip', 'memory'],
}
EPS = 1e-6


def design(df, cols, stats=None):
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
            if c not in stats:
                m, s = v.mean(), v.std(ddof=0)
                stats[c] = (m, s if s > 1e-9 else 1.0)
            m, s = stats[c]
            X[c] = (v - m) / s
    return X, stats


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def citl(p, ybin):
    """Standard calibration-in-the-large: slope fixed at 1, intercept solved."""
    lp = logit(p)
    target = float(ybin.mean())

    def gap(a):
        return float(np.mean(1 / (1 + np.exp(-(lp + a))))) - target

    lo, hi = -8.0, 8.0
    if gap(lo) > 0 or gap(hi) < 0:      # cannot bracket: metric undefined here
        return np.nan
    return float(brentq(gap, lo, hi, xtol=1e-10, rtol=1e-12))


def slope_only(p, ybin):
    m = LogisticRegression(C=1e6, max_iter=5000, solver='lbfgs')
    m.fit(logit(p).reshape(-1, 1), ybin)
    return float(m.coef_[0][0])


def metrics(p, ybin):
    return dict(auc=float(roc_auc_score(ybin, p)),
                cal_slope=slope_only(p, ybin),
                citl=citl(p, ybin),
                p_dis_pred=float(p.mean()),
                p_dis_obs=float(ybin.mean()))


def main(nboot=500):
    coh = {s: pd.read_parquet(DATA / f'cohort_{s}.parquet') for s in SRCS}
    point, boots = [], []
    for test in SRCS:
        tr = pd.concat([coh[s] for s in SRCS if s != test], ignore_index=True)
        te = coh[test].copy()
        for strat, cols in STRAT.items():
            trc = tr.dropna(subset=cols)
            tec = te.dropna(subset=cols).reset_index(drop=True)
            Xtr, st = design(trc, cols)
            Xte, _ = design(tec, cols, st)
            m = LogisticRegression(C=1e6, max_iter=5000, solver='lbfgs').fit(
                Xtr.values, trc['status'].astype(int).values)
            p = m.predict_proba(Xte.values)[:, 1]
            y = (tec['status'].astype(int) == 1).astype(int).values
            mt = metrics(p, y)
            point.append(dict(test=test, strategy=strat, n=len(tec),
                              events=int(y.sum()), **mt))

            n = len(p)
            draws = {k: [] for k in mt}
            for _ in range(nboot):
                idx = RNG.integers(0, n, n)
                yb = y[idx]
                if yb.sum() == 0 or yb.sum() == n:
                    continue
                pb = p[idx]
                b = metrics(pb, yb)
                for k in draws:
                    draws[k].append(b[k])
            row = dict(test=test, strategy=strat, n=n, events=int(y.sum()))
            for k, v in draws.items():
                a = np.asarray(v, float)
                a = a[np.isfinite(a)]
                row[k] = mt[k]
                row[f'{k}_lo'] = float(np.percentile(a, 2.5))
                row[f'{k}_hi'] = float(np.percentile(a, 97.5))
                row[f'{k}_n_valid'] = int(len(a))
            boots.append(row)
            print(f'{test} {strat}: n={len(tec)} CITL={mt["citl"]:+.3f} '
                  f'slope={mt["cal_slope"]:.3f} pred={mt["p_dis_pred"]:.3f} '
                  f'obs={mt["p_dis_obs"]:.3f}', flush=True)

    pd.DataFrame(point).to_csv(RES / 'transport_v2.csv', index=False)
    pd.DataFrame(boots).to_csv(RES / 'transport_ci_v2.csv', index=False)

    # Builder-facing schema: full receiving cohort, unchanged model only.
    t = pd.DataFrame(boots)
    out = pd.DataFrame({
        'test': t['test'], 'strategy': t['strategy'], 'update': 'none',
        'n': t['n'], 'events': t['events'],
        'auc': t['auc'], 'auc_lo': t['auc_lo'], 'auc_hi': t['auc_hi'],
        'cal_slope': t['cal_slope'], 'slope_lo': t['cal_slope_lo'],
        'slope_hi': t['cal_slope_hi'],
        'cal_in_large': t['citl'], 'citl_lo': t['citl_lo'], 'citl_hi': t['citl_hi'],
        'p_dis_pred': t['p_dis_pred'], 'p_dis_obs': t['p_dis_obs'],
        'protocol': 'full_receiving_external', 'n_boot': nboot,
        'metric': 'fixed-slope-1 offset intercept',
    })
    out.to_csv(RES / 'transport_ci.csv', index=False)
    print('wrote', RES / 'transport_ci.csv')
    print('wrote', RES / 'transport_v2.csv', RES / 'transport_ci_v2.csv')


if __name__ == '__main__':
    main()
