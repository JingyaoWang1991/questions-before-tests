"""Later-wave paired apparent increments; ELSA is explicitly survivor-only.

Does not reconstruct or alter source cohorts. Requires documented analytic parquet
files. Bootstrap resamples participants and refits both models on the same rows.
"""
import argparse
from pathlib import Path
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor

for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(var, '1')
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

R = ['age','male','educ','htn','dia','hrt','str']
Q = R + ['shlt','cesd_z','climb']
STRAT = {'R':R,'Q':Q,'E1':Q+['grip'],'E2':Q+['memory'],
         'E3':Q+['grip','memory'],'L':Q+['grip','memory','p_grip','p_memory']}
PAIRS = [('R','Q'),('Q','E1'),('Q','E2'),('Q','E3'),('E3','L')]
SEED = 2026110801

def design(d, cols):
    x=[]
    for c in cols:
        v=d[c].to_numpy(float)
        if c=='educ': x.extend([(v==2).astype(float),(v==3).astype(float)])
        elif c in ('male','htn','dia','hrt','str','climb','cesd_z'): x.append(v)
        else:
            sd=v.std()
            x.append((v-v.mean())/(sd if sd>1e-9 else 1.0))
    return np.column_stack(x)

def fit_scores(d, cols, y, states):
    x=design(d,cols)
    m=LogisticRegression(C=1e6,max_iter=5000,solver='lbfgs').fit(x,y)
    p=m.predict_proba(x)
    z=np.zeros((len(y),states))
    for j,c in enumerate(m.classes_): z[:,int(c)]=p[:,j]
    return roc_auc_score(y==1,z[:,1]), np.mean(np.sum((z-np.eye(states)[y])**2,axis=1))

def task(args):
    data_dir, block, sources, a, b, nboot, index=args
    df=pd.concat([pd.read_parquet(Path(data_dir)/f'cohort2_{s}.parquet') for s in sources],ignore_index=True)
    states=2 if block=='ELSA_2nd_survivors' else 3
    if states==2:
        assert set(df.status.unique())<={0,1}
    else:
        assert all((pd.read_parquet(Path(data_dir)/f'cohort2_{s}.parquet').status==2).any() for s in sources)
    df=df.dropna(subset=STRAT[b]).reset_index(drop=True)
    y=df.status.to_numpy(int)
    row=dict(block=block,set=f'{a}_vs_{b}',comparison=f'{a}->{b}',n=len(df),
             events_dis=int((y==1).sum()),events_dead=int((y==2).sum()) if states==3 else np.nan,
             outcome='three_state' if states==3 else 'survivor_only_binary',
             sources='+'.join(sorted(df.src.unique())) if len(df) else '+'.join(sources),
             eligible_sources='+'.join(sources),brier_definition=f'sum_squared_{states}_state_probabilities',
             estimate_type='apparent_paired_refit',seed=SEED+index)
    if len(y)<200 or (y==1).sum()<20 or (states==3 and (y==2).sum()<10):
        return dict(**row,nboot_ok=0,note='insufficient events')
    aa,ba=fit_scores(df,STRAT[a],y,states)
    ab,bb=fit_scores(df,STRAT[b],y,states)
    rng=np.random.default_rng(SEED+index)
    draw=[]
    for _ in range(nboot):
        ix=rng.integers(0,len(y),len(y)); yy=y[ix]
        da,db=fit_scores(df.iloc[ix],STRAT[a],yy,states)
        ea,eb=fit_scores(df.iloc[ix],STRAT[b],yy,states)
        draw.append((ea-da,eb-db))
    low,high=np.quantile(draw,[.025,.975],axis=0)
    row.update(auc_a=aa,auc_b=ab,dauc=ab-aa,dauc_lo=low[0],dauc_hi=high[0],
               brier_a=ba,brier_b=bb,dbrier=bb-ba,dbrier_lo=low[1],dbrier_hi=high[1],
               nboot_ok=len(draw),note='Overlapping participants; not independent replication')
    print(f'{block} {a}->{b}: {ab-aa:.6f} ({low[0]:.6f}, {high[0]:.6f}); n={len(y)}',flush=True)
    return row

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--bootstrap',type=int,default=1000)
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args(); a.output_dir.mkdir(parents=True,exist_ok=True)
    blocks=[('CHARLS_2nd',['CHARLS']),('HRS_2nd',['HRS']),
            ('POOLED_2nd',['CHARLS','HRS']),('ELSA_2nd_survivors',['ELSA'])]
    tasks=[(str(a.data_dir),block,src,x,y,a.bootstrap,i*5+j)
           for i,(block,src) in enumerate(blocks) for j,(x,y) in enumerate(PAIRS)]
    rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for row in ex.map(task,tasks):
            rows.append(row)
            pd.DataFrame(rows).to_csv(a.output_dir/'temporal_replication_final.csv',index=False)
    inputs=[a.data_dir/f'cohort2_{s}.parquet' for s in ['CHARLS','ELSA','HRS']]
    manifest=dict(bootstrap=a.bootstrap,seed=SEED,
                  excluded_from_three_state=['ELSA'],
                  reason='Available ELSA death ascertainment stops in 2012, before end of 2012-2014 target window',
                  inputs=[dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in inputs])
    (a.output_dir/'temporal_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')

if __name__=='__main__': main()
