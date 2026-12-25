"""Independent input-only WAC geometry/ID split check. No labels, fit, query or outputs."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
G=['Lg','Tsh','Tis','Tsp','ksp','logN','Vth0','W']
def keyset(x):return set(map(tuple,x[G].to_numpy(float)))
def audit(kit):
    results={}
    for p in 'np':
        n=pd.read_csv(kit/'data'/f'device_train_{p}.csv',usecols=['design_id','type']+G,dtype={'design_id':str,'type':str})
        w=pd.read_csv(kit/'data'/f'wac_train_{p}.csv',usecols=['design_id','type']+G+['wac'],dtype={'design_id':str,'type':str})
        assert len(n)==1200 and len(w)==800 and n.design_id.is_unique and w.design_id.is_unique
        assert n.type.eq(p).all() and w.type.eq(p).all()
        assert np.isfinite(n[G].to_numpy(float)).all() and np.isfinite(w[G+['wac']].to_numpy(float)).all()
        assert w.wac.between(0,1,inclusive='both').all()
        nk,wk=keyset(n),keyset(w);ni,wi=set(n.design_id),set(w.design_id)
        assert len(nk)==len(n) and len(wk)==len(w)
        assert not (nk & wk) and not (ni & wi)
        out={}
        panels={'low':(w.wac<=w.wac.quantile(.2)).to_numpy(),'high':(w.wac>=w.wac.quantile(.8)).to_numpy()}
        for label,prefix in [('random','ASK-WAC-ANCHOR-v1'),('random_new','ASK-WAC-RESTRICT-v1')]:
            idx=sorted(range(len(w)),key=lambda i:hashlib.sha256(f"{prefix}:{p}:{w.design_id.iloc[i]}".encode()).digest())
            h=np.zeros(len(w),bool);h[idx[:160]]=True;panels[label]=h
        for label,h in panels.items():
            tr,te=w.loc[~h],w.loc[h]
            assert len(tr)==640 and len(te)==160
            r={'train':len(tr),'held':len(te),'ID_overlap':len(set(tr.design_id)&set(te.design_id)),
               '8D_geometry_overlap':len(keyset(tr)&keyset(te))}
            assert r['ID_overlap']==r['8D_geometry_overlap']==0
            out[label]=r
        results[p]={'nominal_count':len(n),'WAC_count':len(w),'nominal_wac_ID_overlap':len(ni&wi),
                    'nominal_wac_8D_geometry_overlap':len(nk&wk),'WAC_unique_8D_geometries':len(wk),
                    'panels':out,'total_held_memberships_reused':sum(v['held'] for v in out.values())}
    return {'scope':'strict input columns only, no WAC responses or nominal CP labels read',
            'all_input_only_split_gates_pass':True,'by_pol':results}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--kit',type=Path,required=True)
    print(json.dumps(audit(p.parse_args().kit),indent=2))
