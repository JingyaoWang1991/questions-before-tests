"""Final clinical LOSO, same-fold OOF and capacity-based assessment analysis.

Definitions were fixed in ../CLINICAL_ANALYSIS_METHODS.md before execution.
Run from any directory; all paths resolve relative to this source file.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata as md
import json
import platform
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit, softmax
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
MOD = ROOT
DATA = ROOT / 'data'
OUT = ROOT / 'results'
SOURCES = ['CHARLS', 'ELSA', 'HRS']
R = ['age', 'male', 'educ', 'htn', 'dia', 'hrt', 'str']
Q = R + ['shlt', 'cesd_z', 'climb']
MODELS = {'R': R, 'T': R + ['shlt', 'climb'], 'Q': Q,
          'E1': Q + ['grip'], 'E2': Q + ['memory'], 'E3': Q + ['grip', 'memory']}
POPULATIONS = {'Q_complete': ['R', 'T', 'Q'],
               'E3_complete': ['R', 'T', 'Q', 'E1', 'E2', 'E3']}
UNSCALED = {'male', 'htn', 'dia', 'hrt', 'str', 'climb', 'cesd_z'}
CAPACITIES = [.10, .20]
B = 500
EPS = 1e-12
METRICS = ['auc', 'brier', 'brier_adl', 'citl', 'cal_slope', 'mean_predicted', 'mean_observed']
YIELDS = ['n_selected', 'cases_covered', 'cases_missed', 'share_cases',
          'cases_per100selected', 'covered_cases_per1000population',
          'missed_cases_per1000population', 'selected_per1000population']


def design(df, columns, scaling=None):
    training = scaling is None
    scaling = {} if training else scaling
    x = pd.DataFrame(index=df.index)
    for c in columns:
        v = pd.to_numeric(df[c], errors='raise').astype(float)
        assert v.notna().all(), c
        if c == 'educ':
            x['educ_mid'] = (v == 2).astype(float)
            x['educ_high'] = (v == 3).astype(float)
        elif c in UNSCALED:
            x[c] = v
        else:
            if training:
                sd = float(v.std(ddof=0))
                scaling[c] = {'mean': float(v.mean()), 'sd': sd if sd > 1e-9 else 1.0}
            x[c] = (v - scaling[c]['mean']) / scaling[c]['sd']
    return x, scaling


def fit_predict(train, test, name, metadata):
    xtr, scaling = design(train, MODELS[name])
    xte, _ = design(test, MODELS[name], scaling)
    y = train.status.to_numpy(int)
    assert set(y) == {0, 1, 2}
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model = LogisticRegression(C=1e6, max_iter=5000, solver='lbfgs').fit(xtr.values, y)
    assert list(model.classes_) == [0, 1, 2]
    p = model.predict_proba(xte.values)
    params = dict(**metadata, model=name, n_train=len(train), n_test=len(test),
                  raw_predictors=MODELS[name], feature_order=xtr.columns.tolist(),
                  classes=model.classes_.tolist(), intercepts=model.intercept_.tolist(),
                  coefficients=model.coef_.tolist(), scaling=scaling,
                  unscaled_predictors=sorted(set(MODELS[name]) & UNSCALED),
                  education_coding={'reference': 1, 'educ_mid': 2, 'educ_high': 3},
                  iterations=model.n_iter_.tolist())
    reconstructed = softmax(xte.values @ np.array(params['coefficients']).T
                            + np.array(params['intercepts']), axis=1)
    params['parameter_replay_max_error'] = float(np.max(np.abs(reconstructed-p)))
    assert params['parameter_replay_max_error'] < 1e-12
    assert np.allclose(p.sum(axis=1), 1.0) and np.isfinite(p).all()
    return p, params


def calibration(p, y):
    z = logit(np.clip(p, EPS, 1-EPS))
    target = float(y.mean())
    citl = brentq(lambda a: expit(z+a).mean()-target, -50, 50, xtol=1e-12)
    # Exact unpenalised two-parameter fit. Newton's method avoids repeated
    # general-purpose optimiser overhead in the conditional bootstrap.
    theta = np.array([0., 1.])
    x = np.column_stack([np.ones(len(z)), z])
    converged = False
    for _ in range(40):
        pfit = expit(x @ theta)
        grad = x.T @ (pfit-y) / len(y)
        if np.max(np.abs(grad)) < 1e-10:
            converged = True
            break
        hessian = (x.T * (pfit*(1-pfit))) @ x / len(y)
        step = np.linalg.solve(hessian, grad)
        old_loss = np.mean(np.logaddexp(0, x@theta)-y*(x@theta))
        fraction = 1.
        while fraction > 1/1024:
            candidate = theta-fraction*step
            loss = np.mean(np.logaddexp(0, x@candidate)-y*(x@candidate))
            if loss <= old_loss + 1e-14:
                theta = candidate
                break
            fraction /= 2
        else:
            break
    if not converged:
        def objective(t):
            eta = x @ t
            return (np.mean(np.logaddexp(0, eta)-y*eta),
                    x.T @ (expit(eta)-y)/len(y))
        optimum = minimize(objective, theta, jac=True, method='BFGS', options={'gtol': 1e-10})
        assert np.max(np.abs(optimum.jac)) < 1e-6
        theta = optimum.x
    return float(citl), float(theta[1])


def performance(p, y):
    binary = (y == 1).astype(int)
    citl, slope = calibration(p[:, 1], binary)
    return np.array([roc_auc_score(binary, p[:, 1]),
                     np.mean(np.sum((p-np.eye(3)[y])**2, axis=1)),
                     np.mean((p[:, 1]-binary)**2), citl, slope,
                     p[:, 1].mean(), binary.mean()])


def capacity_yield(p, y, capacity, tie_order):
    n = len(y)
    count = int(np.ceil(capacity*n))
    rank = np.lexsort((tie_order, -p[:, 1]))
    cases = int((y == 1).sum())
    covered = int((y[rank[:count]] == 1).sum())
    missed = cases-covered
    assert covered+missed == cases and 0 <= covered <= count
    return np.array([count, covered, missed, covered/cases, 100*covered/count,
                     1000*covered/n, 1000*missed/n, 1000*count/n], dtype=float)


def pairs(names, for_capacity=False):
    result = [('R', 'T'), ('R', 'Q'), ('T', 'Q')]
    if 'E3' in names:
        result += [('Q', 'E1'), ('Q', 'E2'), ('Q', 'E3')]
        if for_capacity:
            result += [('R', 'E1'), ('R', 'E2'), ('R', 'E3')]
    return result


def interval_row(point, draws, labels):
    low, high = np.quantile(draws, [.025, .975], axis=0)
    row = {}
    for j, label in enumerate(labels):
        row[label], row[label+'_lo'], row[label+'_hi'] = float(point[j]), float(low[j]), float(high[j])
    return row


def evaluate(predictions, df, metadata, seed):
    names = list(predictions)
    y = df.status.to_numpy(int)
    n = len(y)
    original_order = np.arange(n)
    points = {m: performance(predictions[m], y) for m in names}
    capacities = {(m, c): capacity_yield(predictions[m], y, c, original_order)
                  for m in names for c in CAPACITIES}
    print(json.dumps({'point_estimates': metadata,
                      'auc': {m:round(points[m][0],6) for m in names},
                      'top20_case_share': {m:round(capacities[m,.2][3],6) for m in names}},
                     ensure_ascii=False), flush=True)
    boot = {m: np.zeros((B, len(METRICS))) for m in names}
    boot_cap = {(m,c): np.zeros((B,len(YIELDS))) for m in names for c in CAPACITIES}
    rng = np.random.default_rng(seed)
    for b in range(B):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        assert 0 < (yy == 1).sum() < n
        for m in names:
            pp = predictions[m][idx]
            boot[m][b] = performance(pp, yy)
            for c in CAPACITIES:
                boot_cap[m,c][b] = capacity_yield(pp, yy, c, idx)
    common = dict(**metadata, n=n, events=int((y==1).sum()), deaths=int((y==2).sum()),
                  bootstrap_repetitions=B, bootstrap_seed=seed,
                  interval_type='conditional_fixed_prediction_participant_bootstrap')
    perf = [dict(**common, model=m, **interval_row(points[m],boot[m],METRICS)) for m in names]
    delta = [dict(**common, reference=a, model=b, comparison=b+'-'+a,
                  **interval_row(points[b]-points[a],boot[b]-boot[a],['d_'+k for k in METRICS]))
             for a,b in pairs(names)]
    cap = [dict(**common, model=m, capacity=c,
                **interval_row(capacities[m,c],boot_cap[m,c],YIELDS))
           for m in names for c in CAPACITIES]
    cap_delta = [dict(**common, reference=a, model=b, comparison=b+'-'+a, capacity=c,
                      **interval_row(capacities[b,c]-capacities[a,c],boot_cap[b,c]-boot_cap[a,c],
                                     ['d_'+k for k in YIELDS]))
                 for a,b in pairs(names,True) for c in CAPACITIES]
    deciles = []
    for m in names:
        order = np.lexsort((original_order, predictions[m][:,1]))
        for j, idx in enumerate(np.array_split(order,10),1):
            deciles.append(dict(**metadata, model=m, decile=j, n=len(idx),
                                mean_predicted=float(predictions[m][idx,1].mean()),
                                mean_observed=float((y[idx]==1).mean())))
    return perf, delta, cap, cap_delta, deciles


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_parameters(parameters, filename):
    content = {'formula':'eta_k = intercept_k + sum_j coefficient_kj * x_j; p_k = exp(eta_k)/sum_l exp(eta_l)',
               'outcome_classes':{'0':'alive_without_ADL_difficulty','1':'alive_with_ADL_difficulty','2':'dead'},
               'cesd_z':'Existing survey-relative score; upstream reference population not reconstructed.',
               'models':parameters}
    (OUT/filename).write_text(json.dumps(content, indent=2), encoding='utf-8')


def write_key_summary():
    """Generate a compact manuscript-facing summary from the final CSVs only."""
    perf = pd.read_csv(OUT/'clinical_performance.csv')
    paired = pd.read_csv(OUT/'clinical_paired_performance.csv')
    cap = pd.read_csv(OUT/'clinical_capacity.csv')
    cap_delta = pd.read_csv(OUT/'clinical_paired_capacity.csv')
    summary = {'interval_note':'500 paired fixed-prediction participant bootstrap resamples; conditional on trained models/folds, not training uncertainty or complex survey design.',
               'T_definition':'R plus self-rated health and stair-climbing difficulty',
               'populations':pd.read_csv(OUT/'clinical_populations.csv').to_dict('records'),
               'cohorts':{}}
    def estimate(row,metric):
        return {suffix or 'estimate':float(row[metric+suffix]) for suffix in ['', '_lo','_hi']}
    for source in SOURCES:
        summary['cohorts'][source] = {}
        for population in POPULATIONS:
            out = {}
            for protocol in ['LOSO','OOF']:
                p = perf[(perf.source==source)&(perf.population==population)&(perf.protocol==protocol)]
                d = paired[(paired.source==source)&(paired.population==population)&(paired.protocol==protocol)]
                c = cap[(cap.source==source)&(cap.population==population)&(cap.protocol==protocol)]
                cd = cap_delta[(cap_delta.source==source)&(cap_delta.population==population)&(cap_delta.protocol==protocol)]
                selected_models = ['R','T','Q'] if population=='Q_complete' else ['Q','E3']
                selected_pairs = ['T-R','Q-R','Q-T'] if population=='Q_complete' else ['E3-Q']
                block = {'performance':{},'paired_performance':{},'capacity':{},'paired_capacity':{}}
                for model in selected_models:
                    r = p[p.model==model].iloc[0]
                    block['performance'][model] = {k:estimate(r,k) for k in METRICS}
                    for capacity in CAPACITIES:
                        r = c[(c.model==model)&(c.capacity==capacity)].iloc[0]
                        block['capacity'][f'{model}_top{int(capacity*100)}'] = {k:estimate(r,k) for k in YIELDS}
                for comparison in selected_pairs:
                    r = d[d.comparison==comparison].iloc[0]
                    block['paired_performance'][comparison] = {k:estimate(r,'d_'+k) for k in ['auc','brier','brier_adl']}
                    for capacity in CAPACITIES:
                        r = cd[(cd.comparison==comparison)&(cd.capacity==capacity)].iloc[0]
                        block['paired_capacity'][f'{comparison}_top{int(capacity*100)}'] = {
                            k:estimate(r,'d_'+k) for k in ['cases_covered','share_cases','covered_cases_per1000population']}
                out[protocol] = block
            summary['cohorts'][source][population] = out
    (OUT/'clinical_key_results.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary


def main():
    global DATA, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATA)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--methods-path', type=Path, default=MOD/'CLINICAL_ANALYSIS_METHODS.md')
    args = parser.parse_args()
    DATA, OUT = args.data_dir.resolve(), args.output_dir.resolve()
    OUT.mkdir(exist_ok=True)
    datasets = {s:pd.read_parquet(DATA/f'cohort_{s}.parquet') for s in SOURCES}
    inputs = [{'path':f'data/cohort_{s}.parquet',
               'sha256':sha(DATA/f'cohort_{s}.parquet'), 'bytes':(DATA/f'cohort_{s}.parquet').stat().st_size}
              for s in SOURCES]
    results = {name:[] for name in ['performance','paired_performance','capacity','paired_capacity','deciles']}
    counts, loso_parameters, oof_parameters, fold_checks = [], [], [], []
    for gi,(population,names) in enumerate(POPULATIONS.items()):
        required = Q if population == 'Q_complete' else MODELS['E3']
        complete = {s:d.dropna(subset=required).reset_index(drop=True) for s,d in datasets.items()}
        for si,source in enumerate(SOURCES):
            test = complete[source]
            y = test.status.to_numpy(int)
            counts.append(dict(source=source,population=population,n=len(test),
                               events=int((y==1).sum()),deaths=int((y==2).sum()),
                               full_cohort_n=len(datasets[source]),required_predictors=';'.join(required)))
            train_sources = [s for s in SOURCES if s != source]
            train = pd.concat([complete[s] for s in train_sources],ignore_index=True)
            loso = {}
            for m in names:
                loso[m],par = fit_predict(train,test,m,dict(protocol='LOSO',source=source,
                                                           population=population,training_sources=train_sources))
                loso_parameters.append(par)
            oof = {m:np.full((len(test),3),np.nan) for m in names}
            fold_seed = 20261108+100*si+10*gi
            skf = StratifiedKFold(n_splits=5,shuffle=True,random_state=fold_seed)
            assignment = np.zeros(len(test),dtype=int)
            for fold,(a,b) in enumerate(skf.split(np.zeros(len(y)),y),1):
                assert np.intersect1d(a,b).size == 0
                assignment[b] += 1
                fold_checks.append(dict(source=source,population=population,fold=fold,seed=fold_seed,
                                        n_train=len(a),n_test=len(b),overlap=0,
                                        training_row_sha256=hashlib.sha256(a.tobytes()).hexdigest(),
                                        test_row_sha256=hashlib.sha256(b.tobytes()).hexdigest()))
                for m in names:
                    oof[m][b],par = fit_predict(test.iloc[a],test.iloc[b],m,
                                              dict(protocol='OOF',source=source,population=population,
                                                   fold=fold,fold_seed=fold_seed))
                    oof_parameters.append(par)
            assert np.all(assignment == 1) and all(np.isfinite(p).all() for p in oof.values())
            for pi,(protocol,predictions) in enumerate([('LOSO',loso),('OOF',oof)]):
                output = evaluate(predictions,test,dict(source=source,population=population,protocol=protocol),
                                  2026110800+100*si+10*gi+pi)
                for key,rows in zip(results,output):
                    results[key].extend(rows)
                # Update final aggregate files after each completed cohort/protocol
                # so writing colleagues can inspect results while calculation proceeds.
                for key,rows in results.items():
                    pd.DataFrame(rows).to_csv(OUT/f'clinical_{key}.csv',index=False)
                print(f'Completed {population} {source} {protocol}; bootstrap={B}',flush=True)
    pd.DataFrame(counts).to_csv(OUT/'clinical_populations.csv',index=False)
    pd.DataFrame(fold_checks).to_csv(OUT/'clinical_folds.csv',index=False)
    export_parameters(loso_parameters,'clinical_loso_parameters.json')
    export_parameters(oof_parameters,'clinical_oof_parameters.json')
    parameter_rows = []
    scaling_rows = []
    for par in loso_parameters:
        key = {k:par[k] for k in ['protocol','source','population','model','n_train','n_test']}
        for k,intercept,coefs in zip(par['classes'],par['intercepts'],par['coefficients']):
            parameter_rows.append(dict(**key,outcome_class=k,term='intercept',coefficient=intercept))
            parameter_rows.extend(dict(**key,outcome_class=k,term=t,coefficient=v)
                                  for t,v in zip(par['feature_order'],coefs))
        scaling_rows.extend(dict(**key,variable=v,**values) for v,values in par['scaling'].items())
    pd.DataFrame(parameter_rows).to_csv(OUT/'clinical_loso_coefficients.csv',index=False)
    pd.DataFrame(scaling_rows).to_csv(OUT/'clinical_loso_scaling.csv',index=False)
    write_key_summary()
    validation = {'complete':True,'n_performance_rows':len(results['performance']),
                  'n_capacity_rows':len(results['capacity']),'n_loso_models':len(loso_parameters),
                  'n_oof_models':len(oof_parameters),'n_folds':len(fold_checks),
                  'folds_disjoint_and_exhaustive':True,
                  'max_parameter_replay_error':max(p['parameter_replay_max_error']
                                                   for p in loso_parameters+oof_parameters),
                  'bootstrap_repetitions':B,'capacity_fraction_rounding':'ceil',
                  'all_capacity_accounting_checks_passed':True,
                  'participant_level_predictions_exported':False}
    versions = {'python':platform.python_version(),**{p:md.version(p) for p in
                 ['numpy','pandas','scipy','scikit-learn','pyarrow']}}
    (OUT/'clinical_validation.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
    manifest = {'definitions_sha256':sha(args.methods_path),
                'script_sha256':sha(Path(__file__)),'inputs':inputs,'versions':versions,
                'outputs':[{'file':p.name,'sha256':sha(p),'bytes':p.stat().st_size}
                           for p in sorted(OUT.glob('clinical_*')) if p.name != 'clinical_manifest.json']}
    (OUT/'clinical_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(validation,indent=2),flush=True)


if __name__ == '__main__':
    main()
