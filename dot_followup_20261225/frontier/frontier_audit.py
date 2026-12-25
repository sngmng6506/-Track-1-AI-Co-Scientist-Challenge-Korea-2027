"""Deterministic held finite device threshold sensitivity; private aggregate outputs."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'pilot'))
from root_pilot import KIT,GEO,split,process_ok
MODELS={
 'quadratic_raw':('pilot/root_results_{}','anchor'),
 'quadratic_recovered':('recovered/recovered_results_{}','recovered_carrier'),
 'cubic_raw':('recovered/cubic_results_{}','raw_carrier'),
 'cubic_recovered':('recovered/cubic_results_{}','recovered_carrier'),
 'strong_full':('recovered/strong_results_{}','full'),
 'strong_diag':('recovered/strong_results_{}','diag')
}
STATUSES=['safe_optimal','safe_suboptimal','false_selected','missed_feasible','correct_abstain']
def outcome(cap, truth_i, truth_l, pred_i,pred_l, process):
    tf=process & (truth_l<=cap); pf=process & (pred_l<=cap)
    ans=dict(FN=int(np.sum(tf&~pf)),FP=int(np.sum(~tf&pf)),oracle_exists=bool(tf.any()))
    if not pf.any():
        ans.update(status='missed_feasible' if tf.any() else 'correct_abstain',regret=None); return ans
    ix=int(np.argmax(np.where(pf,pred_i,-np.inf)))
    if not tf[ix]:
        ans.update(status='false_selected',regret=None);return ans
    max_i=truth_i[tf].max()
    regret=float((max_i-truth_i[ix])/max_i)
    ans.update(status='safe_optimal' if regret<=0 else 'safe_suboptimal',regret=regret)
    return ans
def aggregate(rows,weights,proc_count):
    w=np.asarray(weights,float);w=w/w.sum()
    sums={k:float(sum(v for o,v in zip(rows,w) if o['status']==k)) for k in STATUSES}
    safe=sums['safe_optimal']+sums['safe_suboptimal']
    reg=float(sum(v*o['regret'] for o,v in zip(rows,w) if o['regret'] is not None))
    sums.update(safe_mass=safe,oracle_mass=float(sum(v for o,v in zip(rows,w) if o['oracle_exists'])),regret_mass=reg,conditional_regret=reg/safe if safe>0 else None,
                FN_candidate_fraction=float(sum(v*o['FN'] for o,v in zip(rows,w))/proc_count),
                FP_candidate_fraction=float(sum(v*o['FP'] for o,v in zip(rows,w))/proc_count))
    assert abs(sum(sums[k] for k in STATUSES)-1)<1e-12
    return sums
def main():
    res={};grid=[]
    for typ in 'np':
        d=pd.read_csv(KIT/'data'/f'device_train_{typ}.csv')
        for view in ('lowW','joint','random'):
            label=f'{typ}_{view}';m=split(d,view);tr=d[~m];te=d[m].sort_values('design_id');proc=process_ok({k:te[k].to_numpy() for k in GEO});pc=int(proc.sum())
            qs=np.arange(1,10)/10;thr=np.quantile(tr.Ioff,qs)
            trueI=te.Ion.to_numpy();trueL=te.Ioff.to_numpy();L,H=np.log10(thr[[0,-1]])
            assert 0<thr[0]<thr[-1] and pc>0
            cell={}
            for name,(folder,arm) in MODELS.items():
                csv=here.parent/folder.format(typ)/'held_predictions.csv'; a=pd.read_csv(csv);a=a[(a.view==view)&(a.model==arm)].sort_values('design_id')
                assert np.array_equal(a.design_id,te.design_id) and len(a)==len(te) and a.valid.all()
                pi=a.Ion_pred.to_numpy();pl=a.Ioff_pred.to_numpy();assert np.all(pi>0) and np.all(pl>0) and np.all(np.isfinite(pi)) and np.all(np.isfinite(pl))
                gout=[outcome(cap,trueI,trueL,pi,pl,proc) for cap in thr]
                for q,cap,o in zip(qs,thr,gout):grid.append({'polarity':typ,'view':view,'model':name,'quantile':round(float(q),1),'cap_nA':float(cap*1e9),**o})
                breaks=np.unique(np.r_[L,H,np.log10(trueL[proc]),np.log10(pl[proc])]);breaks=breaks[(breaks>=L)&(breaks<=H)]
                caps=10**((breaks[:-1]+breaks[1:])/2);w=np.diff(breaks)
                cres=[outcome(cap,trueI,trueL,pi,pl,proc) for cap in caps]
                cell[name]=dict(grid=aggregate(gout,np.ones(9),pc),continuum=aggregate(cres,w,pc),breakpoints=len(breaks))
            res[label]=dict(process_eligible=pc,truth_held=len(te),models=cell)
    eq={}
    for name in MODELS:
        eq[name]={}
        for k in ('grid','continuum'):
            xx=[v['models'][name][k] for v in res.values()]
            zz={key:float(np.mean([x[key] for x in xx])) for key in xx[0] if key!='conditional_regret'}
            zz['conditional_regret']=zz['regret_mass']/zz['safe_mass'] if zz['safe_mass']>0 else None
            eq[name][k]=zz
    (here/'frontier_results.json').write_text(json.dumps(dict(cells=res,equal_cell=eq),indent=2,allow_nan=False))
    pd.DataFrame(grid).to_csv(here/'grid_aggregate.csv',index=False)
    for name,vals in eq.items():
        print(name)
        for k,v in vals.items():print(k,{i:round(x*100,4) if x is not None else None for i,x in v.items()})
if __name__=='__main__':main()
