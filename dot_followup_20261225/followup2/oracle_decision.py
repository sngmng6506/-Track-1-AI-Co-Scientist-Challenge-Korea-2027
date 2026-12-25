"""Oracle-only error-localization on the previous finite held device frontier."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'frontier'))
from frontier_audit import KIT,GEO,split,process_ok,outcome,aggregate
MODELS={'cubic_recovered':('recovered/cubic_results_{}','recovered_carrier'),
        'strong_full':('recovered/strong_results_{}','full')}
ARMS=('frozen','oracle_leakage','oracle_current','oracle_both')
def main():
    cells={}
    for pol in 'np':
        d=pd.read_csv(KIT/'data'/f'device_train_{pol}.csv')
        for view in ('lowW','joint','random'):
            mask=split(d,view);tr=d[~mask];te=d[mask].sort_values('design_id')
            proc=process_ok({k:te[k].to_numpy() for k in GEO});pc=int(proc.sum())
            ti,tl=te.Ion.to_numpy(),te.Ioff.to_numpy()
            caps=np.quantile(tr.Ioff,np.arange(1,10)/10);L,H=np.log10(caps[[0,-1]])
            assert np.all(ti>0) and np.all(tl>0) and H>L and pc
            z={}
            for model,(folder,arm) in MODELS.items():
                p=pd.read_csv(HERE.parent/folder.format(pol)/'held_predictions.csv')
                p=p[(p.view==view)&(p.model==arm)].sort_values('design_id')
                assert np.array_equal(p.design_id,te.design_id) and p.valid.all()
                pi,pl=p.Ion_pred.to_numpy(),p.Ioff_pred.to_numpy()
                assert np.all(pi>0) and np.all(pl>0) and np.all(np.isfinite(pi)) and np.all(np.isfinite(pl))
                dd={}
                for name,ii,ll in zip(ARMS,(pi,pi,ti,ti),(pl,tl,pl,tl)):
                    grid=[outcome(c,ti,tl,ii,ll,proc) for c in caps]
                    b=np.unique(np.r_[L,H,np.log10(tl[proc]),np.log10(ll[proc])]); b=b[(b>=L)&(b<=H)]
                    rr=[outcome(10**t,ti,tl,ii,ll,proc) for t in (b[:-1]+b[1:])/2]
                    o=aggregate(rr,np.diff(b),pc)
                    assert name not in ('oracle_leakage','oracle_both') or (o['false_selected']==0 and o['missed_feasible']==0)
                    assert name!='oracle_both' or (o['safe_suboptimal']==0 and abs(o['safe_optimal']-o['oracle_mass'])<1e-12)
                    dd[name]={'grid':aggregate(grid,np.ones(9),pc),'continuum':o}
                z[model]=dd
            cells[f'{pol}_{view}']=z
    eq={}
    for model in MODELS:
        eq[model]={}
        for arm in ARMS:
            eq[model][arm]={}
            for scheme in ('grid','continuum'):
                a=[x[model][arm][scheme] for x in cells.values()]
                agg={k:float(np.mean([x[k] for x in a])) for k in a[0] if k!='conditional_regret'}
                agg['conditional_regret']=agg['regret_mass']/agg['safe_mass'] if agg['safe_mass'] else None
                eq[model][arm][scheme]=agg
    for model,res in eq.items():
        print(model)
        for arm,a in res.items():
            a=a['continuum']
            print(arm,{k:round(a[k]*100,5) if a[k] is not None else None for k in ('safe_optimal','safe_suboptimal','false_selected','missed_feasible','correct_abstain','conditional_regret')})
        o=res['oracle_leakage']['continuum']['safe_optimal']-res['oracle_current']['continuum']['safe_optimal']
        print('leakage_minus_current_safe_optimal_pp',100*o,'priority', 'leakage' if o>=.02 else 'current' if o<=-.02 else 'mixed')
    (HERE/'oracle_decision_aggregate.json').write_text(json.dumps({'cells':cells,'equal_cell':eq},indent=2,allow_nan=False))
if __name__=='__main__':main()
