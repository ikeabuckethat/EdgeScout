"""Independent formula-based scoring and season/week block bootstrap; no model fitting."""
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    p=argparse.ArgumentParser(); p.add_argument('predictions',type=Path); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    d=pd.read_csv(a.predictions); names=['elo_prob','logistic_prob','base_rate']
    if d.game_id.duplicated().any(): raise ValueError('Duplicate games')
    if not d.y.isin([0,1]).all(): raise ValueError('Nonbinary labels')
    y=d.y.to_numpy(); scores={}; losses={}
    for name in names:
        q=d[name].to_numpy(); assert np.isfinite(q).all() and ((q>=0)&(q<=1)).all()
        q=np.clip(q,1e-15,1-1e-15)
        losses[name]=np.column_stack(((q-y)**2,-(y*np.log(q)+(1-y)*np.log1p(-q))))
        scores[name]=dict(zip(['brier','log_loss'],losses[name].mean(axis=0).tolist()))
    # Resample contiguous four-week blocks within season; paired comparisons on identical events.
    groups=[g.index.to_numpy() for _,g in d.groupby(['season',(d.week-1)//4])]
    rng=np.random.default_rng(42); results={}
    for base in ['elo_prob','base_rate']:
        diff=losses['logistic_prob']-losses[base]; draws=[]
        for _ in range(5000):
            idx=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))]); draws.append(diff[idx].mean(axis=0))
        results[base]={'mean_difference_logistic_minus_benchmark':diff.mean(axis=0).tolist(),'95_percent_interval':np.quantile(draws,[.025,.975],axis=0).T.tolist()}
    a.out.write_text(json.dumps({'n':len(d),'blocks':len(groups),'metric_order':['brier','log_loss'],'scores':scores,'paired_comparison':results,'limitation':'Approximate intervals; only a few seasons and residual cross-block dependence. Independent scoring code, not independent data or external reviewer.'},indent=2)+'\n')
if __name__=='__main__': main()
