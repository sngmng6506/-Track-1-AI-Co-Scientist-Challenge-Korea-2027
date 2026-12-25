"""No-fit agreement policy plus selected-tail attribution."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from frontier_audit import KIT,GEO,split,process_ok,outcome,aggregate,STATUSES,MODELS
here=Path(__file__).resolve().parent
def calc(caps,w,truth_i,truth_l,pred_i,pred_l,proc,tail):
    rows=[outcome(cap,truth_i,truth_l,pred_i,pred_l,proc) for cap in caps]
    ww=w/w.sum()
    winners=set();tail_winners=set();fm=0.;tfm=0.;tail_select=0.
    for cap,v,o in zip(caps,ww,rows):
        elig=proc&(pred_l<=cap)
        if not elig.any(): continue
        ix=int(np.argmax(np.where(elig,pred_i,-np.inf)));winners.add(ix)
        if tail[ix]:tail_winners.add(ix);tail_select+=v
        if o['status']=='false_selected':
            fm+=v
            if tail[ix]:tfm+=v
    out=aggregate(rows,w,int(proc.sum()))
    out.update(winners=len(winners),tail_rows=int(tail.sum()),tail_winners=len(tail_winners),tail_select_mass=tail_select,false_selection_mass_from_tail=tfm,false_share_from_tail=tfm/fm if fm else None)
    return out
def main():
 result={}
 for typ in 'np':
    d=pd.read_csv(KIT/'data'/f'device_train_{typ}.csv')
    for view in ['lowW','joint','random']:
        m=split(d,view); tr=d[~m];te=d[m].sort_values('design_id')
        proc=process_ok({k:te[k].to_numpy() for k in GEO}); ti=te.Ion.to_numpy();tl=te.Ioff.to_numpy()
        thr=np.quantile(tr.Ioff,np.arange(1,10)/10);L,H=np.log10(thr[[0,-1]])
        predictions={}
        for name in ['cubic_recovered','strong_full','strong_diag','quadratic_raw','quadratic_recovered','cubic_raw']:
            folder,arm=MODELS[name];df=pd.read_csv(here.parent/folder.format(typ)/'held_predictions.csv')
            df=df[(df.view==view)&(df.model==arm)].sort_values('design_id')
            assert np.array_equal(df.design_id,te.design_id)
            predictions[name]=(df.Ion_pred.to_numpy(),df.Ioff_pred.to_numpy())
        ai,al=predictions['cubic_recovered'];fi,fl=predictions['strong_full']
        predictions['agreement_full']=(fi,np.maximum(al,fl));predictions['agreement_anchor']=(ai,np.maximum(al,fl))
        cell={}
        for name,(pi,pl) in predictions.items():
            err=np.abs(np.log10(pl)-np.log10(tl));tail=np.zeros(len(te),bool);tail[np.argsort(-err,kind='stable')[:int(np.ceil(.05*len(te)))]]=True
            bp=np.unique(np.r_[L,H,np.log10(tl[proc]),np.log10(pl[proc])])
            bp=bp[(bp>=L)&(bp<=H)];w=np.diff(bp);mid=10**((bp[1:]+bp[:-1])/2)
            cell[name]={'grid':calc(thr,np.ones(9),ti,tl,pi,pl,proc,tail),'continuum':calc(mid,w,ti,tl,pi,pl,proc,tail)}
        result[f'{typ}_{view}']=cell
 eq={}
 for name in predictions:
    eq[name]={}
    for k in ['grid','continuum']:
        xx=[v[name][k] for v in result.values()]
        keys=[key for key in xx[0] if key not in ('conditional_regret','false_share_from_tail')]
        r={key:float(np.mean([x[key] for x in xx])) for key in keys}
        r['conditional_regret']=r['regret_mass']/r['safe_mass'] if r['safe_mass'] else None
        r['false_share_from_tail']=r['false_selection_mass_from_tail']/r['false_selected'] if r['false_selected'] else None
        eq[name][k]=r
 (here/'agreement_results.json').write_text(json.dumps(dict(cells=result,equal_cell=eq),indent=2,allow_nan=False))
 for a in ['cubic_recovered','strong_full','agreement_full','agreement_anchor']:
    print(a)
    for k in ['grid','continuum']:
        r=eq[a][k];print(k,{key:round(r[key]*100,5) if r[key] is not None else None for key in ['safe_optimal','safe_suboptimal','false_selected','missed_feasible','conditional_regret','tail_select_mass','false_selection_mass_from_tail']})
    for k in result:
        rr=result[k][a]['continuum'];print(k,'false',round(100*rr['false_selected'],5),'winners',rr['winners'],'tail_winners',rr['tail_winners'],'tail false share',rr['false_share_from_tail'])
if __name__=='__main__':main()
