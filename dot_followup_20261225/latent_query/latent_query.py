"""Retrospective budget + shortlist evaluation of locked latent B_RBF vs locked B."""
import sys,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/x) for x in ('latent_kernel','query_continuum','query_budget','top5_audit')]
import latent_kernel as lk
import query_budget_held as qg
import query_continuum_held as qc
import top5_held as qt
import numpy as np,pandas as pd

NAMES={'B':'anchor','B_RBF':'B'}
def compare(x,y,tol=1e-10):
    for k,v in y.items():
        assert k in x
        if v is None:assert x[k] is None
        elif isinstance(v,(int,float)):assert abs(x[k]-v)<=tol,(k,x[k],v)
def main():
    prior=json.loads((HERE.parent/'latent_kernel/latent_kernel_aggregate.json').read_text())['cells']
    grid_prev=json.loads((HERE.parent/'query_budget/query_budget_aggregate.json').read_text())['cells']
    cont_prev=json.loads((HERE.parent/'query_continuum/query_continuum_aggregate.json').read_text())['cells']
    top_prev=json.loads((HERE.parent/'top5_audit/top5_aggregate.json').read_text())['cells']
    cells={};gp={};cp={};tp={}
    r=lk.r
    for p in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        assert len(d)==1200 and len(cols)==58 and cols[14]=='logId_vd0.65_vg0.00'
        for v in ('lowW','joint','random','lowVth','highVth'):
            old=v in ('lowW','joint','random')
            h=r.split(d,v) if old else (d.Vth0<=d.Vth0.quantile(.2) if v=='lowVth' else d.Vth0>=d.Vth0.quantile(.8))
            tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy()
            assert set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,te[r.GEO].to_numpy())))
            key=f'{p}_{v}';arms,diag,err=lk.fit(tr,te,cols)
            assert not err and len(arms)==2 and diag['other_six_bitwise_equal_B']
            pred={}
            for arm,alias in NAMES.items():
                f=arms[arm][1];m,_=lk.summarize(tr,te,cols,f);ref=prior[key]['models'][arm]
                compare({k:m[k] for k in ('IV','CV','composite','p95_Ioff','p95_Ioff_optimism')},{k:ref[k] for k in ('IV','CV','composite','p95_Ioff','p95_Ioff_optimism')})
                assert m['compatibility']==ref['compatibility']
                pred[alias]=(10**f[:,27],10**f[:,14])
            g=qg.one(te,tr,pred);c,nb=qc.one(te,tr,pred);t=qt.one(te,tr,pred)
            gp[key]=g;cp[key]=c;tp[key]=t
            rec={'instance_count':len(te),'interval_count':nb,'grid':{},'continuum':{},'top5':{}}
            for arm,alias in NAMES.items():
                rec['grid'][arm]={o:{str(k):qg.summarize(g[(alias,o,k)]) for k in qg.BUDGETS} for o in qg.ORDERS}
                rec['continuum'][arm]={o:{str(k):qc.summarize(c[(alias,o,k)]) for k in qg.BUDGETS} for o in qg.ORDERS}
                rec['top5'][arm]={o:qt.summarize(t[(alias,o)]) for o in ('observed_cap','predicted_cap')}
                for k in (1,3,5):
                    for o in qg.ORDERS:
                        if arm=='B':
                            compare(rec['grid'][arm][o][str(k)],grid_prev[key]['B'][o][str(k)])
                            compare(rec['continuum'][arm][o][str(k)],cont_prev[key]['results']['B'][o][str(k)])
                if arm=='B':
                    for o in ('observed_cap','predicted_cap'):
                        compare(rec['top5'][arm][o],top_prev[key]['B'][o])
                # k1 actual observed optimal/safe/false-query parity against earlier latent frontier.
                for kind in ('grid','continuum'):
                    z=rec[kind][arm]['predicted']['1'];prev=prior[key]['models'][arm]['frontier'][kind]
                    if kind=='grid':
                        assert abs(z['optimum']/9-prev['safe_optimal'])<1e-10 and abs(z['selected']/9-prev['safe_mass'])<1e-10 and abs(z['query_infeasible']/9-prev['false_selected'])<1e-10
                    else:
                        assert abs(z['optimum_mass']-prev['safe_optimal'])<1e-10 and abs(z['selected_mass']-prev['safe_mass'])<1e-10 and abs(z['expected_infeasible_queries']-prev['false_selected'])<1e-10
            cells[key]=rec
            print(key,json.dumps(rec,allow_nan=False),flush=True)
    fam={}
    for famname in ('original','Vth','all'):
        keys=[k for k in cells if famname=='all' or (k.endswith('Vth')==(famname=='Vth'))]
        z={kind:{} for kind in ('grid','continuum','top5')}
        for arm,alias in NAMES.items():
            for kind,pool,summarize in [('grid',gp,qg.summarize),('continuum',cp,qc.summarize)]:
                z[kind][arm]={o:{str(k):summarize([row for key in keys for row in pool[key][(alias,o,k)]]) for k in qg.BUDGETS} for o in qg.ORDERS}
            z['top5'][arm]={}
            for o in ('observed_cap','predicted_cap'):
                pooled=qt.summarize([row for key in keys for row in tp[key][(alias,o)]])
                equal={k:float(np.mean([cells[key]['top5'][arm][o][k] for key in keys if cells[key]['top5'][arm][o][k] is not None])) for k in ('recall5','recallDecile','hitDecile')}
                z['top5'][arm][o]={'pooled':pooled,'equal_cell':equal}
        fam[famname]=z
    files=[HERE/'LOCK.md',Path(__file__),HERE.parent/'latent_kernel/latent_kernel.py',HERE.parent/'query_budget/query_budget_held.py',HERE.parent/'query_continuum/query_continuum_held.py',HERE.parent/'top5_audit/top5_held.py']
    out={'cells':cells,'families':fam,'prior_B_all_parity':True,'latent_prior_fingerprints_all_parity':True,'source_hashes':{x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in files}}
    (HERE/'latent_query_aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('AGGREGATE',json.dumps(fam,allow_nan=False),flush=True)
if __name__=='__main__':main()
