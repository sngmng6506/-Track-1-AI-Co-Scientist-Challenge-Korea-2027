"""Top-5 candidate shortlist diagnostic under fixed observed TRAIN-derived caps."""
import sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'fallback_gate'))
from no_pick_fallback import old_preds,rebuild_preds,r,process_ok
import numpy as np,pandas as pd

def top(n,mask,x):
    return np.flatnonzero(mask)[np.argsort(-x[mask],kind='stable')[:n]]

def one(te,tr,pred):
    legal=process_ok({k:te[k].to_numpy() for k in r.GEO});ti=te.Ion.to_numpy();tl=te.Ioff.to_numpy()
    assert np.all(legal==legal.astype(bool))
    caps=np.quantile(tr.Ioff,np.arange(1,10)/10)
    rows={(mode,arm):[] for mode in ('anchor','B') for arm in ('observed_cap','predicted_cap')}
    for cap in caps:
        F=legal&(tl<=cap);N=int(F.sum());K=min(5,N);D=int(np.ceil(N/10))
        truth5=top(K,F,ti);truthDecile=top(D,F,ti)
        for mode,(pi,pl) in pred.items():
            assert np.all(np.isfinite(pi)) and np.all(pi>0) and np.all(np.isfinite(pl)) and np.all(pl>0)
            for arm in ('observed_cap','predicted_cap'):
                pf=F if arm=='observed_cap' else legal&(pl<=cap);selected=top(5,pf,pi)
                M=len(selected);unsafe=int((~F[selected]).sum())
                r5=len(np.intersect1d(selected,truth5));rd=len(np.intersect1d(selected,truthDecile))
                assert 0<=r5<=K and 0<=rd<=min(5,D)
                rows[(mode,arm)].append(dict(N=N,selected=M,unsafe=unsafe,recall5=r5/K if K else None,
                                             recallDecile=rd/min(5,D) if D else None,hit=int(rd>0) if D else None,
                                             fewer5_when_truth5=int(N>=5 and M<5),
                                             abstain_on_empty=int(N==0 and M==0)))
    return rows

def summarize(rr):
    nonempty=[x for x in rr if x['N']>0];count=sum(x['selected'] for x in rr)
    return dict(caps=len(rr),nonempty_caps=len(nonempty),truth_atleast5_caps=sum(x['N']>=5 for x in rr),
                selected=count,unsafe=sum(x['unsafe'] for x in rr),
                unsafe_fraction=sum(x['unsafe'] for x in rr)/count if count else None,
                empty_caps=len(rr)-len(nonempty),abstain_on_empty=sum(x['abstain_on_empty'] for x in rr),
                fewer5_when_truth5=sum(x['fewer5_when_truth5'] for x in rr),
                recall5=float(np.mean([x['recall5'] for x in nonempty])) if nonempty else None,
                recallDecile=float(np.mean([x['recallDecile'] for x in nonempty])) if nonempty else None,
                hitDecile=float(np.mean([x['hit'] for x in nonempty])) if nonempty else None)
def main():
    cells={};pool={}
    for p in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        assert len(d)==1200 and len(cols)==58 and cols[14]=='logId_vd0.65_vg0.00'
        for v in ('lowW','joint','random','lowVth','highVth'):
            old=v in ('lowW','joint','random')
            h=r.split(d,v) if old else (d.Vth0<=d.Vth0.quantile(.2) if v=='lowVth' else d.Vth0>=d.Vth0.quantile(.8))
            tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy()
            assert set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,te[r.GEO].to_numpy())))
            pred=old_preds(p,v,te) if old else rebuild_preds(tr,te,cols)
            rows=one(te,tr,pred)
            key=f'{p}_{v}';pool[key]=rows;cells[key]={mode:{arm:summarize(rows[(mode,arm)]) for arm in ('observed_cap','predicted_cap')} for mode in ('anchor','B')}
            print(key,json.dumps(cells[key],allow_nan=False),flush=True)
    fam={}
    for family in ('original','Vth','all'):
        keys=[k for k in cells if family=='all' or ((k.endswith('Vth'))==(family=='Vth'))]
        z={}
        for mode in ('anchor','B'):
            z[mode]={}
            for arm in ('observed_cap','predicted_cap'):
                poolstat=summarize([r for k in keys for r in pool[k][(mode,arm)]])
                avg={key:float(np.mean([cells[k][mode][arm][key] for k in keys if cells[k][mode][arm][key] is not None])) for key in ('recall5','recallDecile','hitDecile')}
                z[mode][arm]={'pooled':poolstat,'equal_cell':avg,'eligible_cells':sum(cells[k][mode][arm]['nonempty_caps']>0 for k in keys)}
        fam[family]=z
    out={'cells':cells,'families':fam}
    print(json.dumps(out,indent=2,allow_nan=False))
    (HERE/'top5_aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
