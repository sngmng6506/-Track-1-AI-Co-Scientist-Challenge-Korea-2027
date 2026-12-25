"""Fixed query-budget replay on existing held observations, not a live simulator."""
import sys,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'fallback_gate'))
from no_pick_fallback import old_preds,rebuild_preds,r,process_ok
import numpy as np,pandas as pd
SALT='ASK2027-query-budget-v1:'
BUDGETS=(1,3,5)
MODES=('anchor','B')
ORDERS=('predicted','fixed_random')

def one(te,tr,pred):
    legal=process_ok({k:te[k].to_numpy() for k in r.GEO});ti=te.Ion.to_numpy();tl=te.Ioff.to_numpy()
    assert np.isfinite(ti).all() and np.isfinite(tl).all() and (ti>0).all() and (tl>0).all()
    caps=np.quantile(tr.Ioff,np.arange(1,10)/10)
    ranks=np.argsort([hashlib.sha256((SALT+str(x)).encode()).hexdigest() for x in te.design_id],kind='stable')
    hash_position=np.empty(len(te),int);hash_position[ranks]=np.arange(len(te))
    rows={(m,o,k):[] for m in MODES for o in ORDERS for k in BUDGETS}
    for cap in caps:
        F=legal&(tl<=cap);N=int(F.sum());fi=np.flatnonzero(F)
        truth_rank=fi[np.argsort(-ti[fi],kind='stable')]
        decile=truth_rank[:int(np.ceil(N/10))]
        best=ti[truth_rank[0]] if N else None
        for mode,(pi,pl) in pred.items():
            assert np.all(np.isfinite(pi)) and np.all(pi>0) and np.all(np.isfinite(pl)) and np.all(pl>0)
            P=np.flatnonzero(legal&(pl<=cap))
            for order in ORDERS:
                ranked=P[np.argsort(-pi[P] if order=='predicted' else hash_position[P],kind='stable')]
                for k in BUDGETS:
                    q=ranked[:k];eligible=q[F[q]]
                    # Restore ID order for true-Ion ties, regardless of query ordering.
                    eligible=np.sort(eligible)
                    pick=eligible[np.argmax(ti[eligible])] if len(eligible) else None
                    chosen=pick is not None
                    opt=chosen and ti[pick]==best
                    dec=chosen and pick in decile
                    reg=float((best-ti[pick])/best) if chosen else None
                    assert not chosen or (N>0 and F[pick] and 0<=reg<=1)
                    rows[(mode,order,k)].append(dict(N=N,queried=len(q),query_bad=len(q)-len(eligible),chosen=chosen,optimal=bool(opt),upperdecile=bool(dec),regret=reg,
                        missed_feasible=bool(N>0 and not chosen),correct_abstain=bool(N==0 and not chosen),empty_with_queries=bool(N==0 and len(q)>0)))
    # Nested prefixes imply query cost and success, top-decile & optimum are nondecreasing per cap.
    for m in MODES:
        for o in ORDERS:
            for a,b,c in zip(*(rows[(m,o,k)] for k in BUDGETS)):
                for key in ('queried','chosen','optimal','upperdecile'):
                    assert a[key]<=b[key]<=c[key],(m,o,key,a[key],b[key],c[key])
                safe=[x['regret'] for x in (a,b,c) if x['chosen']]
                assert all(v>=w for v,w in zip(safe,safe[1:]))
    return rows

def summarize(rr):
    N=len(rr);n=sum(x['N']>0 for x in rr);Q=sum(x['queried'] for x in rr);chosen=sum(x['chosen'] for x in rr)
    regret=[x['regret'] for x in rr if x['chosen']]
    return dict(caps=N,true_nonempty=n,queries=Q,query_infeasible=sum(x['query_bad'] for x in rr),selected=chosen,
                optimum=sum(x['optimal'] for x in rr),upperdecile=sum(x['upperdecile'] for x in rr),
                missed_feasible=sum(x['missed_feasible'] for x in rr),correct_abstain=sum(x['correct_abstain'] for x in rr),empty_with_queries=sum(x['empty_with_queries'] for x in rr),
                query_per_cap=Q/N,cost_per_selection=Q/chosen if chosen else None,
                selection_on_nonempty=chosen/n if n else None,optimum_on_nonempty=sum(x['optimal'] for x in rr)/n if n else None,
                upperdecile_on_nonempty=sum(x['upperdecile'] for x in rr)/n if n else None,
                optimum_all_caps=sum(x['optimal'] for x in rr)/N,upperdecile_all_caps=sum(x['upperdecile'] for x in rr)/N,
                conditional_regret=float(np.mean(regret)) if regret else None,
                regret_mass=float(sum(regret))/N,query_infeasible_fraction=sum(x['query_bad'] for x in rr)/Q if Q else None)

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
            key=f'{p}_{v}';pool[key]=rows;cells[key]={m:{o:{str(k):summarize(rows[(m,o,k)]) for k in BUDGETS} for o in ORDERS} for m in MODES}
            print(key,json.dumps(cells[key],allow_nan=False),flush=True)
    fam={}
    RATIOS=('query_per_cap','selection_on_nonempty','optimum_on_nonempty','upperdecile_on_nonempty','optimum_all_caps','upperdecile_all_caps')
    for family in ('original','Vth','all'):
        keys=[k for k in cells if family=='all' or ((k.endswith('Vth'))==(family=='Vth'))]
        z={}
        for m in MODES:
            z[m]={}
            for o in ORDERS:
                z[m][o]={}
                for k in BUDGETS:
                    poolstat=summarize([x for key in keys for x in pool[key][(m,o,k)]])
                    q=[cells[key][m][o][str(k)] for key in keys]
                    avg={key:float(np.mean([x[key] for x in q if x[key] is not None])) for key in RATIOS}
                    safe_mass=float(np.mean([x['selected']/x['caps'] for x in q]))
                    avg['conditional_regret']=float(np.mean([x['regret_mass'] for x in q]))/safe_mass if safe_mass else None
                    avg['cost_per_selection']=avg['query_per_cap']/safe_mass if safe_mass else None
                    z[m][o][str(k)]={'pooled':poolstat,'equal_cell':avg}
        fam[family]=z
    out={'cells':cells,'families':fam}
    print(json.dumps(out,indent=2,allow_nan=False))
    (HERE/'query_budget_aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
