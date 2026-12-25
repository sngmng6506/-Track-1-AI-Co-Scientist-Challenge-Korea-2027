"""Exact log threshold continuum, same 10 TRAIN-held views and fixed query budgets."""
import sys,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'query_budget'))
from query_budget_held import old_preds,rebuild_preds,r,process_ok,SALT,BUDGETS,MODES,ORDERS
import numpy as np,pandas as pd

def one(te,tr,pred):
    legal=process_ok({k:te[k].to_numpy() for k in r.GEO})
    ti=te.Ion.to_numpy();tl=te.Ioff.to_numpy()
    assert legal.any() and np.isfinite(ti).all() and np.isfinite(tl).all() and (ti>0).all() and (tl>0).all()
    lo,hi=np.log10(np.quantile(tr.Ioff,[.1,.9]))
    assert lo<hi
    # Log-coordinate masks avoid exponent roundtrip at narrow interval boundaries.
    tlog=np.log10(tl);plogs={}
    for mode,(pi,pl) in pred.items():
        assert np.isfinite(pi).all() and np.isfinite(pl).all() and (pi>0).all() and (pl>0).all()
        plogs[mode]=np.log10(pl)
    breaks=np.unique(np.r_[lo,hi,tlog[legal],plogs['anchor'][legal],plogs['B'][legal]])
    breaks=breaks[(breaks>=lo)&(breaks<=hi)]
    # Use half-open right neighborhoods at left endpoint; this exactly equals
    # any interior threshold since all breakpoints are included. It avoids
    # midpoint rounding issues on neighboring representable floats.
    left=breaks[:-1];w=np.diff(breaks)/(hi-lo)
    assert np.all(w>0) and abs(w.sum()-1)<1e-12
    ranks=np.argsort([hashlib.sha256((SALT+str(x)).encode()).hexdigest() for x in te.design_id],kind='stable')
    hp=np.empty(len(te),int);hp[ranks]=np.arange(len(te))
    rows={(m,o,k):[] for m in MODES for o in ORDERS for k in BUDGETS}
    for t,wt in zip(left,w):
        F=legal&(tlog<=t);N=int(F.sum());fi=np.flatnonzero(F)
        truth_rank=fi[np.argsort(-ti[fi],kind='stable')]
        decile=truth_rank[:int(np.ceil(N/10))];best=ti[truth_rank[0]] if N else None
        for mode,(pi,pl) in pred.items():
            P=np.flatnonzero(legal&(plogs[mode]<=t))
            for order in ORDERS:
                ranked=P[np.argsort(-pi[P] if order=='predicted' else hp[P],kind='stable')]
                for k in BUDGETS:
                    q=ranked[:k];e=np.sort(q[F[q]])
                    pick=e[np.argmax(ti[e])] if len(e) else None
                    chosen=pick is not None;opt=chosen and ti[pick]==best;dec=chosen and pick in decile
                    reg=float((best-ti[pick])/best) if chosen else None
                    assert not chosen or (N>0 and F[pick] and 0<=reg<=1)
                    rows[(mode,order,k)].append(dict(w=float(wt),N=N,queried=len(q),query_bad=len(q)-len(e),chosen=chosen,optimal=bool(opt),upperdecile=bool(dec),regret=reg,
                        missed=bool(N>0 and not chosen),correct_abstain=bool(N==0 and not chosen),empty_with_queries=bool(N==0 and len(q)>0)))
    for m in MODES:
        for o in ORDERS:
            for a,b,c in zip(*(rows[(m,o,k)] for k in BUDGETS)):
                for key in ('queried','chosen','optimal','upperdecile'):
                    assert a[key]<=b[key]<=c[key]
                safe=[x['regret'] for x in (a,b,c) if x['chosen']]
                assert all(v>=w for v,w in zip(safe,safe[1:]))
    return rows,len(left)

def summarize(rr):
    w=np.array([x['w'] for x in rr]);w=w/w.sum()
    def mass(key):return float(sum(v*x[key] for v,x in zip(w,rr)))
    true=float(sum(v for v,x in zip(w,rr) if x['N']>0))
    q=mass('queried');bad=mass('query_bad');selected=mass('chosen')
    r=float(sum(v*x['regret'] for v,x in zip(w,rr) if x['chosen']))
    opt=mass('optimal');dec=mass('upperdecile');miss=mass('missed');empty=mass('correct_abstain')
    assert abs(selected+miss+empty-1)<1e-10
    return dict(true_nonempty_mass=true,expected_queries=q,expected_infeasible_queries=bad,selected_mass=selected,optimum_mass=opt,
                upperdecile_mass=dec,missed_feasible_mass=miss,correct_abstain_mass=empty,empty_with_queries_mass=mass('empty_with_queries'),
                query_infeasible_fraction=bad/q if q else None,cost_per_selected=q/selected if selected else None,
                selected_on_nonempty=selected/true if true else None,optimum_on_nonempty=opt/true if true else None,upperdecile_on_nonempty=dec/true if true else None,
                regret_mass=r,conditional_regret=r/selected if selected else None)

def main():
    cells={};pool={}
    prior6={p:json.loads((HERE.parent/f'bounded/smooth_{p}/metrics.json').read_text()) for p in 'np'}
    prior4=json.loads((HERE.parent/'vth_stress/vth_edge_aggregate.json').read_text())['cells']
    for p in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        assert len(d)==1200 and len(cols)==58 and cols[14]=='logId_vd0.65_vg0.00'
        for v in ('lowW','joint','random','lowVth','highVth'):
            old=v in ('lowW','joint','random')
            h=r.split(d,v) if old else (d.Vth0<=d.Vth0.quantile(.2) if v=='lowVth' else d.Vth0>=d.Vth0.quantile(.8))
            tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy()
            assert set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,te[r.GEO].to_numpy())))
            pred=old_preds(p,v,te) if old else rebuild_preds(tr,te,cols)
            rows,nb=one(te,tr,pred);key=f'{p}_{v}';pool[key]=rows
            results={m:{o:{str(k):summarize(rows[(m,o,k)]) for k in BUDGETS} for o in ORDERS} for m in MODES}
            for m in MODES:
                f=(prior6[p][v]['frontier']['smooth' if m=='B' else 'anchor'] if old else prior4[key]['frontier'][m])['continuum']
                x=results[m]['predicted']['1']
                for got,want in [(x['true_nonempty_mass'],f['oracle_mass']),(x['selected_mass'],f['safe_mass']),(x['optimum_mass'],f['safe_optimal']),(x['regret_mass'],f['regret_mass']),(x['expected_infeasible_queries'],f['false_selected'])]:
                    assert abs(got-want)<1e-10,(key,m,got,want)
            cells[key]={'interval_count':nb,'results':results}
            print(key,json.dumps(cells[key],allow_nan=False),flush=True)
    fam={}
    CONDITIONAL=('selected_on_nonempty','optimum_on_nonempty','upperdecile_on_nonempty','conditional_regret','query_infeasible_fraction','cost_per_selected')
    for family in ('original','Vth','all'):
        keys=[k for k in cells if family=='all' or ((k.endswith('Vth'))==(family=='Vth'))];z={}
        for m in MODES:
            z[m]={}
            for o in ORDERS:
                z[m][o]={}
                for k in BUDGETS:
                    # Each cell has interval weights normalized to one.
                    mixed=summarize([x for key in keys for x in pool[key][(m,o,k)]])
                    cs=[cells[key]['results'][m][o][str(k)] for key in keys]
                    avg={key:float(np.mean([x[key] for x in cs if x[key] is not None])) for key in CONDITIONAL}
                    z[m][o][str(k)]={'equal_cell_mixture':mixed,'mean_cell_conditional':avg}
        fam[family]=z
    out={'cells':cells,'families':fam,'k1_prior_frontier_parity':'all 10 cells, both models within 1e-10','partition':'left-limit-included at partition start, constant on interval; endpoints measure zero'}
    print(json.dumps(out,indent=2,allow_nan=False))
    (HERE/'query_continuum_aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
